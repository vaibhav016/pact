"""trafl_loss.py — TraFL (Ahmadi, Parthasarathi & Cui, "Beyond Mode-Seeking RL: Trajectory-Balance Post-Training for
Diffusion Language Models", arXiv:2605.13935) as pure tensor functions. Every function names the paper equation it implements.

Target (Eq. 1):   p*(tau|x) = p_ref(tau|x) exp(beta r(x,y)) / Z(x)
Residual (Eq. 2): delta(y,x) = log p^_theta(y|x) - log p^_ref(y|x) - beta r~(x,y) + log Z_phi(x),   r~ = group-centred r (Alg. 1)
Loss (Eq. 3):     mean over completions of delta^2
Surrogate (Eq. 4): log p^(y|x) = E_l E_{y^l ~ q_l} [ (1/l) sum_{i masked} log p(y_i | y^l, x) ]  — l positions of the completion
                   masked uniformly at random, ONE forward, mean over the l masked positions (the 1/l is App. B's set-size
                   normaliser, not a length normalisation). Sec. 4.1: K antithetic replicates (complementary mask pairs),
                   masking applied only to non-EOS positions; the SAME masks score theta and ref.
"""
from typing import Optional

import torch


def last_non_eos_pos(completion_ids: torch.Tensor, eos_id: int) -> torch.Tensor:
    """[B] index of the last non-EOS token of each completion; -1 if every token is EOS."""
    C = completion_ids.size(1)
    seq = torch.arange(C, device=completion_ids.device).unsqueeze(0).expand_as(completion_ids)
    return seq.masked_fill(completion_ids == eos_id, -1).max(dim=1)[0]


def sample_antithetic_masks(last_pos: torch.Tensor, C: int, K: int, generator: Optional[torch.Generator] = None,
                            antithetic: bool = True) -> torch.Tensor:
    """[K, B, C] bool masks over completion positions (True = replace by [MASK]), restricted to the non-EOS prefix 0..last_pos
    (Sec. 4.1: "masking applied only to non-EOS positions"). Effective length L = last_pos + 1, clamped to >= 1 so an
    all-EOS completion still masks position 0.
    antithetic=True (Sec. 4.1, "complementary mask pairs"): replicates (2j, 2j+1) are complements over the L positions, with
      l ~ U{1..L-1} so both halves are non-empty (the paper's l in {1..L} minus the one value whose complement is empty);
      L = 1 -> both halves mask the single position. An odd trailing replicate is a lone draw.
    antithetic=False: K independent draws with l ~ U{1..L} (Eq. 4 literally, no variance reduction).
    CPU generator; returns a CPU tensor (move with .to(device))."""
    last_pos = last_pos.detach().cpu()
    B = last_pos.numel()
    L = (last_pos + 1).clamp(min=1)
    masks = torch.zeros(K, B, C, dtype=torch.bool)
    for b in range(B):
        Lb = int(L[b])
        if antithetic:
            for j in range(0, K, 2):
                hi = max(1, Lb - 1)
                l = int(torch.randint(1, hi + 1, (1,), generator=generator))
                perm = torch.randperm(Lb, generator=generator)
                masks[j, b, perm[:l]] = True
                if j + 1 < K:
                    comp = perm[l:] if Lb > 1 else perm[:l]
                    masks[j + 1, b, comp] = True
        else:
            for k in range(K):
                l = int(torch.randint(1, Lb + 1, (1,), generator=generator))
                perm = torch.randperm(Lb, generator=generator)
                masks[k, b, perm[:l]] = True
    return masks


def masked_mean_logprob(logits: torch.Tensor, targets: torch.Tensor, row_of: torch.Tensor, n_rows: int) -> torch.Tensor:
    """Eq. 4 inner bracket for one replicate. logits [N, V] at the N masked positions (any order), targets [N] the true
    tokens there, row_of [N] the completion index of each position. Returns [n_rows]: the per-completion MEAN of
    log p(target) over that completion's masked positions (the 1/l normalisation). Rows with no masked position get 0."""
    lp = torch.log_softmax(logits.float(), dim=-1).gather(-1, targets.unsqueeze(1)).squeeze(1)
    s = torch.zeros(n_rows, device=lp.device, dtype=lp.dtype).index_add(0, row_of, lp)
    cnt = torch.zeros(n_rows, device=lp.device, dtype=lp.dtype).index_add(0, row_of, torch.ones_like(lp))
    return s / cnt.clamp(min=1.0)


def center_rewards_by_group(r: torch.Tensor, group_id: torch.Tensor) -> torch.Tensor:
    """Alg. 1: r~(g) = r(g) - (1/G) sum_{g'} r(g') within each prompt group."""
    if r.numel() == 0:
        return r
    n = int(group_id.max().item()) + 1
    s = torch.zeros(n, device=r.device, dtype=r.dtype).index_add(0, group_id, r)
    c = torch.zeros(n, device=r.device, dtype=r.dtype).index_add(0, group_id, torch.ones_like(r))
    return r - (s / c.clamp(min=1.0))[group_id]


def trafl_residual(lp_theta: torch.Tensor, lp_ref: torch.Tensor, r_centered: torch.Tensor, beta: float,
                   log_z: torch.Tensor) -> torch.Tensor:
    """Eq. 2 with Alg. 1's centred reward: delta = lp_theta - lp_ref - beta * r~ + log Z(x). All [B]."""
    return lp_theta - lp_ref - float(beta) * r_centered + log_z
