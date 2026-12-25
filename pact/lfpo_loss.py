"""
lfpo_loss.py — the LFPO objective as pure functions (paper: Wei et al., arXiv:2603.01563; notes/METHOD.md).
Every formula cites the paper equation it implements. Everything that the paper leaves open is a flag whose default is
the decided reading in notes/METHOD.md §3 (A1–A5, A10, A11, A14, A30).

Notation (per masked-diffusion state):  x_t = the trajectory's intermediate state at denoising step t (prompt + partially
masked completion); y = the trajectory's FINAL completion tokens; M(x_t) = masked completion positions of x_t;
logits_theta / logits_old = the policy's / reference's pre-softmax logits at those positions (T = 1, no sampling masks; A14).
"""
import math
from typing import List, Optional

import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------------------------- Eq. 11
def stratified_timesteps(L: int, K: int, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Eq. (11), p.5:  t_k ~ U[ floor(k*L/K), floor((k+1)*L/K) - 1 ],  k = 0..K-1  (discrete uniform, closed range),
    for a trajectory whose valid timestep range is {0, ..., L-1} (A5: L = number of denoising steps actually taken;
    t indexes denoising steps, t = 0 is the fully-masked completion). If L < K some segments would be empty; A5 default:
    use K' = L (every step exactly once). Returns a 1-D LongTensor of K' = min(K, L) timesteps, sorted."""
    assert L >= 1 and K >= 1
    Kp = min(K, L)
    lo = [math.floor(k * L / Kp) for k in range(Kp)]
    hi = [math.floor((k + 1) * L / Kp) - 1 for k in range(Kp)]
    # segments are non-empty and disjoint by construction when Kp <= L
    ts = []
    for a, b in zip(lo, hi):
        assert a <= b
        u = torch.randint(a, b + 1, (1,), generator=generator).item()
        ts.append(u)
    return torch.tensor(ts, dtype=torch.long)


# ----------------------------------------------------------------------------------------------- state x_t (A4/A5)
def state_at_step(completion_ids: torch.Tensor, unmask_steps: torch.Tensor, t: torch.Tensor, mask_id: int) -> torch.Tensor:
    """x_t for the recorded trajectory: positions whose token was unmasked at step >= t are still masked at the input of
    step t (identical to AGRPO's reconstruction, agrpo_trainer.py l.290). completion_ids/unmask_steps: [B, C]; t: [B]."""
    return completion_ids.masked_fill(unmask_steps >= t.unsqueeze(1), mask_id)


def select_positions(x_t: torch.Tensor, unmask_steps: torch.Tensor, t: torch.Tensor, mask_id: int, mode: str = "all_masked",
                     mask_after_eos: bool = False, last_pos: Optional[torch.Tensor] = None, keep_first_eos: bool = False) -> torch.Tensor:
    """Which completion positions of each state x_t carry the CE (METHOD §3 A3 / A32). x_t, unmask_steps: [b, C]; t: [b].
    'all_masked' (decided): every position still masked in x_t (target = the trajectory's final token there, incl. the
    sampler's EOS tail — LLaDA's own SFT convention includes EOS padding in the loss); 'unmasked_at_t': only the tokens the
    sampler unmasked at step t (AGRPO's transition). mask_after_eos=True additionally drops positions after the last
    non-EOS TOKEN POSITION `last_pos` [b] (a token index, not a denoising-step index); with keep_first_eos=True the position
    right after it — the FIRST EOS, i.e. the trajectory's stop decision — is kept as well (positions <= last_pos + 1).
    Without it a mask_after_eos run has no termination target at all (2026-08-18: LFPO-v2 drifted to the length cap)."""
    if mode == "all_masked":
        pos = x_t == mask_id
    elif mode == "unmasked_at_t":
        pos = unmask_steps == t.unsqueeze(1)
    else:
        raise ValueError(mode)
    if mask_after_eos:
        assert last_pos is not None
        C = x_t.size(1)
        limit = last_pos + 1 if keep_first_eos else last_pos
        pos = pos & (torch.arange(C, device=x_t.device).unsqueeze(0) <= limit.unsqueeze(1))
    return pos


def last_non_eos(completion_ids: torch.Tensor, unmask_steps: torch.Tensor, eos_id: int):
    """(last_step, last_pos) per trajectory: last_step = max unmask_step over non-EOS tokens (AGRPO's `last_step`, a
    denoising-step index; L = last_step + 1 valid steps, A5); last_pos = last non-EOS token position (a token index)."""
    C = completion_ids.size(1)
    non_eos = completion_ids != eos_id
    last_step = unmask_steps.masked_fill(~non_eos, -1).max(dim=1)[0]
    seq_idx = torch.arange(C, device=completion_ids.device).unsqueeze(0).expand_as(completion_ids)
    last_pos = seq_idx.masked_fill(~non_eos, -1).max(dim=1)[0]
    return last_step, last_pos


# ----------------------------------------------------------------------------------------------- Eqs. 8–10
def implicit_logprobs(logp_theta: torch.Tensor, logp_old: torch.Tensor, beta: float, normalize: bool = True):
    """Eqs. (8)/(9), p.5, with Δ = log π_θ − log π_ref (text before Eq. 8):
         log π⁺ := log π_ref + β Δ = (1−β) log π_ref + β log π_θ
         log π⁻ := log π_ref − β Δ = (1+β) log π_ref − β log π_θ
    logp_theta / logp_old: [N, V] log-probabilities (log_softmax over the vocabulary). Gradient flows through logp_theta
    only (logp_old must be detached by the caller; A30). normalize=True (A2, decided): renormalize over the vocabulary
    (log_softmax) so that π± are distributions."""
    a_pos = (1.0 - beta) * logp_old + beta * logp_theta
    a_neg = (1.0 + beta) * logp_old - beta * logp_theta
    if normalize:
        a_pos = torch.log_softmax(a_pos, dim=-1)
        a_neg = torch.log_softmax(a_neg, dim=-1)
    return a_pos, a_neg


def lfpo_position_terms(logits_theta: torch.Tensor, logits_old: torch.Tensor, targets: torch.Tensor, beta: float,
                        ce_mode: str = "nft", normalize: bool = True):
    """Per-position CE⁺ and CE⁻ (the two terms of Eq. (10), p.5) for N masked positions.
    logits_theta: [N, V] (requires grad), logits_old: [N, V] (no grad), targets: [N] final tokens y_i.
    ce_mode='nft' (A1, decided): CE⁺_i = −log π⁺(y_i | x_t), CE⁻_i = −log π⁻(y_i | x_t)  — the discrete translation of
        DiffusionNFT Thm 3.2 (implicit policies regressed onto the sample); Thm 3.1: ∇_z CE(onehot(y), π) = π − onehot(y).
    ce_mode='literal' (ablation only): CE(π±, π_θ) = −Σ_v π±(v) log π_θ(v) exactly as printed in Eq. (10), with π±
        treated as (detached) targets — zero gradient at initialization (METHOD §3 A1(b)).
    Returns (ce_pos [N], ce_neg [N])."""
    logp_theta = torch.log_softmax(logits_theta.float(), dim=-1)
    with torch.no_grad():
        logp_old = torch.log_softmax(logits_old.float(), dim=-1)
    lp_pos, lp_neg = implicit_logprobs(logp_theta, logp_old, beta, normalize=normalize)
    if ce_mode == "nft":
        ce_pos = -lp_pos.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        ce_neg = -lp_neg.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    elif ce_mode == "literal":
        p_pos = lp_pos.detach().exp()
        p_neg = lp_neg.detach().exp()
        ce_pos = -(p_pos * logp_theta).sum(-1)
        ce_neg = -(p_neg * logp_theta).sum(-1)
    else:
        raise ValueError(ce_mode)
    return ce_pos, ce_neg


def lfpo_state_loss(ce_pos: torch.Tensor, ce_neg: torch.Tensor, r: float, loss_terms: str = "all",
                    position_reduction: str = "mean") -> torch.Tensor:
    """Eq. (10) for ONE state (y, t):  r · CE⁺ + (1 − r) · CE⁻ ,  r ∈ [0,1] the trajectory reward.
    Aggregation over the state's masked positions: 'mean' (A3, decided; each sampled timestep weighs equally, as E_t in
    Eq. 10 and LLaDA's 1/t-weighted losses) or 'sum' (literal factorized-policy CE). loss_terms: 'all' (Table-2 target),
    'pos' (Pos. Only ablation), 'neg' (Neg. Only ablation)."""
    red = torch.mean if position_reduction == "mean" else torch.sum
    if loss_terms == "all":
        return r * red(ce_pos) + (1.0 - r) * red(ce_neg)
    if loss_terms == "pos":
        return r * red(ce_pos)
    if loss_terms == "neg":
        return (1.0 - r) * red(ce_neg)
    raise ValueError(loss_terms)


def lfpo_block_loss(state_losses: List[torch.Tensor], block_reduction: str = "mean") -> torch.Tensor:
    """Alg. 1 line 11:  L_B = Σ_{(y,r)∈B_m} Σ_{t∈T_y} [ r·CE⁺ + (1−r)·CE⁻ ]  (a plain sum over the block's states).
    block_reduction='mean' divides by the number of states in the block (constant per block; AdamW is invariant to it,
    only the grad-clip threshold interacts — METHOD §3 A3); 'sum' is the literal form."""
    s = torch.stack(state_losses).sum()
    return s / len(state_losses) if block_reduction == "mean" else s


def rewards_to_unit_interval(rewards: torch.Tensor, scale: float) -> torch.Tensor:
    """r(τ) ∈ [0,1] (p.5): the AGRPO-repo reward components (format + accuracy, max = `scale`) rescaled to [0,1] (A19)."""
    return (rewards / scale).clamp(0.0, 1.0)


def ema_update_(old_params: dict, new_params: dict, alpha: float) -> None:
    """Eq. (12), p.6 / Alg. 1 line 16:  θ_old ← α θ_old + (1 − α) θ   (in place, once per iteration)."""
    with torch.no_grad():
        for k, p_old in old_params.items():
            p_old.mul_(alpha).add_(new_params[k].detach().to(p_old.dtype), alpha=1.0 - alpha)


# =====================================================================================================================
# Research extensions (notes/RESEARCH_GAPS.md, 2026-08-18) — pure tensor math; the trainer only orchestrates forwards.
# Both are OPT-IN (LFPOConfig: lfpo_target_mode='gcvt', lfpo_doca_mode='cheap'|'full'); with the defaults the functions
# below are never called and the paper objective above is unchanged.
# =====================================================================================================================

# ---------------------------------------------------------------------------- D2: Group-Contrastive Velocity Targets
def group_reward_weights(r_group: torch.Tensor, beta_g: float):
    """RESEARCH_GAPS §4.2: self-normalized weights of the N siblings of one prompt,
         w_j ∝ exp(r_j / β_g)   (q⁺, tilted toward high reward),   w̄_j ∝ exp(−r_j / β_g)   (q⁻, toward low reward).
    r_group: [N] rewards in [0,1]. Returns (w_pos [N], w_neg [N]), each summing to 1."""
    r = r_group.float()
    return torch.softmax(r / beta_g, dim=0), torch.softmax(-r / beta_g, dim=0)


def gcvt_alive_weights(w: torch.Tensor, alive: torch.Tensor) -> torch.Tensor:
    """Per-position sibling weights: w [N] (sums to 1) restricted to the siblings that are still generating at each
    position (alive [N, C] bool = position ≤ the sibling's last non-EOS token) and renormalized; positions where no sibling
    is alive get all-zero weights (no target there). Returns [N, C]. (Audit finding 3: without this, q± at later positions
    is dominated by the EOS padding of shorter siblings.)"""
    wa = w.float().unsqueeze(1) * alive.float()
    z = wa.sum(0, keepdim=True)
    return torch.where(z > 0, wa / z.clamp(min=1e-12), torch.zeros_like(wa))


def gcvt_position_terms(logits_theta: torch.Tensor, sib_tokens: torch.Tensor, w_pos: torch.Tensor, w_neg: torch.Tensor,
                        attract_mode: str = "excess", neg_mode: str = "excess", eps: float = 1e-6):
    """RESEARCH_GAPS §4.3 per masked position (n positions of possibly different states, each with its group's N
    sibling tokens at that position and the group's (per-position) weights; rows of w_pos / w_neg sum to 1, or to 0 when
    no sibling is alive at that position):
        q⁺_i(x) = Σ_k w⁺_k 1[y^(k)_i = x],   q⁻_i(x) = Σ_k w⁻_k 1[y^(k)_i = x]
        attract_i = −Σ_x q̃⁺_i(x) log π_θ,i(x),      repel_i = −Σ_x q̃⁻_i(x) log(1 − π_θ,i(x))    (bounded unlikelihood)
    with ('raw') q̃± = q± exactly as written in §4.3, or (default 'excess') the CONTRAST masses
        q̃⁺ = max(0, q⁺ − q⁻),  q̃⁻ = max(0, q⁻ − q⁺):
    only tokens more associated with good than with bad completions are attracted (and vice versa); both vanish exactly
    when the group has no reward spread (audit findings 2/8: the raw attract term is plain SFT on the group's own tokens
    when all siblings fail, and the raw repel term drives tokens all siblings share to π = 1/(1+λ)).
    logits_theta: [n, V] (grad); sib_tokens: [n, N] long; w_pos / w_neg: [n, N].
    Returns (attract [n], repel [n], sharp [n] = max_x q⁺_i(x))."""
    logp = torch.log_softmax(logits_theta.float(), dim=-1)                       # [n, V]
    lp_sib = logp.gather(-1, sib_tokens)                                          # [n, N] log π_θ(y^(k)_i)
    same = (sib_tokens.unsqueeze(-1) == sib_tokens.unsqueeze(-2)).float()         # [n, N, N] 1[y^(k)_i == y^(k')_i]
    q_pos_slot = (same * w_pos.unsqueeze(-2)).sum(-1)                             # q⁺(y^(k)_i) per slot k
    q_neg_slot = (same * w_neg.unsqueeze(-2)).sum(-1)                             # q⁻(y^(k)_i) per slot k
    mult = same.sum(-1)                                                           # multiplicity of that token among siblings
    if attract_mode == "raw":
        w_att = w_pos
    elif attract_mode == "excess":
        w_att = torch.clamp(q_pos_slot - q_neg_slot, min=0.0) / mult             # contrast mass, counted once per token
    else:
        raise ValueError(attract_mode)
    if neg_mode == "raw":
        w_rep = w_neg
    elif neg_mode == "excess":
        w_rep = torch.clamp(q_neg_slot - q_pos_slot, min=0.0) / mult
    else:
        raise ValueError(neg_mode)
    attract = -(w_att * lp_sib).sum(-1)
    p_sib = lp_sib.exp()
    repel = -(w_rep * torch.log1p(-p_sib.clamp(max=1.0 - eps))).sum(-1)
    sharp = q_pos_slot.max(dim=-1).values                                         # mass of the most likely q⁺ token
    return attract, repel, sharp


# ---------------------------------------------------------------------------- D1: Denoising-Order Credit Assignment
def doca_interval_credit(commit_steps: torch.Tensor, conf: torch.Tensor, eval_steps: torch.Tensor, values: torch.Tensor,
                         r_final: float, eps: float = 1e-6) -> torch.Tensor:
    """RESEARCH_GAPS §3.3 discretized to the states where the value V(x_t) = r(greedy-fill(x_t)) is known.
    For ONE trajectory: commit_steps [C] (the denoising step at which each position was committed, = unmask_steps),
    conf [C] (the sampler's confidence in the committed token; 0 for positions the sampler never chose, e.g. EOS fill),
    eval_steps [m] SORTED steps with values [m] (V at the state x_{eval_steps[k]}, i.e. BEFORE step eval_steps[k]); the
    final state x_L = y has value r_final. A position committed at step τ ∈ [eval_steps[k], eval_steps[k+1]) shares the
    value jump ΔV_k = values[k+1] − values[k] (values[m] := r_final: the last interval runs from eval_steps[-1] to the end
    of the trajectory) with the other positions committed in that interval, split by confidence:
        a_i = ΔV_k · c_i / Σ_{j in interval k} c_j.
    Commits before eval_steps[0] fall into interval 0; commits at/after the trajectory's last real step (EOS fill) into the
    last interval (with c_i = 0 they receive no credit). Sum over all positions of an interval = ΔV_k, so Σ_i a_i telescopes
    to r_final − values[0]. Note (audit 8): §3.3 splits among positions committed at the SAME step; with K stratified states
    an interval pools the ~L/K steps between two evaluated states. Returns a [C]."""
    v = torch.cat([values.float(), torch.tensor([float(r_final)], device=values.device)])       # [m+1]
    dv = v[1:] - v[:-1]                                                                          # [m]
    idx = torch.searchsorted(eval_steps, commit_steps.clamp(min=0), right=True) - 1               # interval index per position
    idx = idx.clamp(min=0, max=eval_steps.numel() - 1)
    conf_sum = torch.zeros(eval_steps.numel(), device=conf.device, dtype=torch.float).scatter_add(0, idx, conf.float())
    return dv[idx] * conf.float() / (conf_sum[idx] + eps)


def conf_from_sampler_logps(token_logps: torch.Tensor, unmask_steps: torch.Tensor, last_step: torch.Tensor) -> torch.Tensor:
    """c_i = exp(sampler log-prob of the committed token), and 0 for the positions the sampler never chose: the EOS fill
    written when a row terminated early (its token_logps stay at the initial 0 → exp = 1, audit finding 1), identified by
    unmask_steps > last_step (last_step = last denoising step that placed a non-EOS token). [B, C] each."""
    conf = token_logps.detach().float().exp().clamp(0.0, 1.0)
    return conf.masked_fill(unmask_steps > last_step.unsqueeze(1), 0.0)


def doca_cheap_credit(commit_steps: torch.Tensor, conf: torch.Tensor, r: float, L: int) -> torch.Tensor:
    """RESEARCH_GAPS §3.4 'DOCA-cheap': g_i = (2r − 1) · φ(τ_i, c_i) with φ = c_i · (1 − τ_i / L) (earlier and more
    confident commits carry more of the trajectory's sign). No extra forwards or verifier calls. Returns g [C]."""
    phi = conf.float() * (1.0 - commit_steps.float().clamp(min=0) / max(float(L), 1.0)).clamp(min=0.0)
    return (2.0 * float(r) - 1.0) * phi


def doca_group_normalize(a: torch.Tensor, eps: float = 1e-6, tol: float = 1e-8):
    """ρ = sigmoid((a − μ) / (σ + ε)) with μ, σ over ALL entries of the group tensor a [N, C] (GRPO-style; §3.3).
    Returns (rho, degenerate): degenerate=True when σ < tol (no value spread in the group — e.g. every greedy fill scored
    the same); the caller then falls back to the trajectory reward instead of the uninformative ρ ≡ 0.5 (audit finding 4)."""
    a = a.float()
    sd = a.std(unbiased=False)
    if float(sd) < tol:
        return torch.full_like(a, 0.5), True
    return torch.sigmoid((a - a.mean()) / (sd + eps)), False


def doca_apply_fallbacks(rho: torch.Tensor, commit_steps: torch.Tensor, r_traj: torch.Tensor, last_step: torch.Tensor,
                         min_frac: float = 0.0, mix: float = 0.0) -> torch.Tensor:
    """§3.6 mitigations + the EOS-fill rule. rho, commit_steps: [N, C]; r_traj, last_step: [N].
    * positions the sampler never chose (commit step > last_step: EOS fill of an early-terminated row) were not decisions
      and keep the trajectory reward r (audit finding 1);
    * min_frac: positions committed before a fraction min_frac of the trajectory's denoising steps (τ_i / L, L = last_step+1)
      keep r (the greedy-fill value is unreliable early; measured on denoising progress, not on the padded width — audit 6);
    * mix ∈ [0,1]: ρ ← (1−mix)·ρ + mix·r (0 = pure per-position credit)."""
    rho = rho.float()
    r = r_traj.float().unsqueeze(1).expand_as(rho)
    cs = commit_steps.clamp(min=0)
    fill = cs > last_step.unsqueeze(1)
    rho = torch.where(fill, r, rho)
    if min_frac > 0:
        L = (last_step + 1).clamp(min=1).float().unsqueeze(1)
        rho = torch.where(cs.float() / L < min_frac, r, rho)
    if mix > 0:
        rho = (1.0 - mix) * rho + mix * r
    return rho


def weighted_state_loss(ce_pos: torch.Tensor, ce_neg: torch.Tensor, w_pos: torch.Tensor, w_neg: torch.Tensor,
                        loss_terms: str = "all", position_reduction: str = "mean") -> torch.Tensor:
    """Per-position weighted form of lfpo_state_loss: mean|sum_i [ w⁺_i · CE⁺_i + w⁻_i · CE⁻_i ].
    With scalar w⁺ = r, w⁻ = 1 − r this equals lfpo_state_loss(ce_pos, ce_neg, r) exactly."""
    red = torch.mean if position_reduction == "mean" else torch.sum
    if loss_terms == "all":
        return red(w_pos * ce_pos + w_neg * ce_neg)
    if loss_terms == "pos":
        return red(w_pos * ce_pos)
    if loss_terms == "neg":
        return red(w_neg * ce_neg)
    raise ValueError(loss_terms)


# ---------------------------------------------------------------------------------------------------------------------
# C3 — informative-prompt sampling (notes/BEYOND_LFPO.md): choose which prompt groups of an over-generated pool to train on.
def dyn_select_groups(group_rewards: torch.Tensor, n_keep: int, min_std: float = 0.0, reward_scale: float = 1.0):
    """group_rewards [G, N] raw rewards of G candidate groups (N siblings each). Returns (chosen [n_keep] group indices in
    their ORIGINAL order, informative [G] bool). Ranking: informative (std > min_std) first, then larger std, then mean
    reward closest to reward_scale/2, then original index (stable) — the DAPO 'dynamic sampling' rule adapted to LFPO,
    where zero-spread groups still carry some signal (CE+ on all-correct / CE- on all-wrong) and are used only as filler."""
    G, N = group_rewards.shape
    assert 0 < n_keep <= G, (n_keep, G)
    std = group_rewards.float().std(dim=1) if N > 1 else torch.zeros(G)
    mean = group_rewards.float().mean(dim=1)
    informative = std > min_std
    keys = [(0 if informative[i] else 1, -float(std[i]), abs(float(mean[i]) - 0.5 * reward_scale), i) for i in range(G)]
    order = sorted(range(G), key=lambda i: keys[i])
    chosen = sorted(order[:n_keep])
    return chosen, informative


def dyn_group_rows(chosen, N: int, device=None) -> torch.Tensor:
    """Row indices [len(chosen)*N] of the chosen groups (groups are N consecutive rows)."""
    rows = torch.cat([torch.arange(c * N, (c + 1) * N) for c in chosen]) if chosen else torch.zeros(0, dtype=torch.long)
    return rows.to(device) if device is not None else rows


# ---------------------------------------------------------------------------------------------------------------------
# C4 — context-aligned group contrast (ACT; notes/BEYOND_LFPO.md). Absolute-position sibling targets (D2/GCVT) collapse a
# masked dLLM to per-position marginals (v2/v2.1 post-mortem); here a sibling's token counts as a target for trajectory j at
# position p ONLY where the sibling wrote it after the same preceding n-gram of the FINAL sequences — "what did better/worse
# siblings write in this local context?" — so the targets are alternatives for the same context and cannot produce filler.
def align_key(y, p, n):
    """Alignment key of position p of final sequence y (list of ints): the preceding n tokens; positions p < n use the
    start-anchored prefix ('^', y[0..p-1]) so that short keys never collide with interior n-grams."""
    return ("^",) + tuple(y[:p]) if p < n else tuple(y[p - n:p])


def build_aligned_targets(comp: torch.Tensor, limit: torch.Tensor, w_pos: torch.Tensor, w_neg: torch.Tensor, n: int = 3,
                          max_cands: int = 16, include_self: bool = True):
    """One prompt group. comp [N, C] final tokens; limit [N] = number of decision positions of each sibling (positions
    p < limit are decisions: the content tokens AND the first EOS = the stop decision; the EOS fill beyond it is neither a
    context nor a candidate); w_pos / w_neg [N] the group's reward weights (softmax(+-r/beta), sum to 1).
    For each (j, p) with p < limit_j: siblings k that contain key(j,p) among their decision positions contribute their
    next tokens (mass split over their matches), weights renormalized over the matched siblings; contrast masses
    a(x) = max(0, q+(x) - q-(x)), b(x) = max(0, q-(x) - q+(x)); the top-max_cands tokens by a+b are kept.
    Returns (cand_tok [N, C, M] long (-1 = pad), cand_a [N, C, M], cand_b [N, C, M], stats) with
    stats = dict(n_dec, n_match (>= 1 OTHER sibling shares the context), n_contrast (some non-zero contrast mass))."""
    from collections import defaultdict
    N, C = comp.shape
    toks = comp.tolist(); lim = [min(int(l), C) for l in limit.tolist()]
    wp = [float(v) for v in w_pos.tolist()]; wn = [float(v) for v in w_neg.tolist()]
    index = defaultdict(list)                                # key -> [(sibling, next token), ...]
    for k in range(N):
        y = toks[k]
        for p in range(lim[k]):
            index[align_key(y, p, n)].append((k, y[p]))
    M = max(1, int(max_cands))
    cand_tok = torch.full((N, C, M), -1, dtype=torch.long)
    cand_a = torch.zeros(N, C, M); cand_b = torch.zeros(N, C, M)
    n_dec = n_match = n_contrast = 0
    for j in range(N):
        y = toks[j]
        for p in range(lim[j]):
            n_dec += 1
            entries = index.get(align_key(y, p, n), ())
            per = {}                                         # sibling -> {token: count}
            for k, tok in entries:
                if k == j and not include_self:
                    continue
                d = per.setdefault(k, {}); d[tok] = d.get(tok, 0) + 1
            if not any(k != j for k in per):
                continue                                     # only the trajectory itself -> no contrast possible
            n_match += 1
            zp = sum(wp[k] for k in per); zn = sum(wn[k] for k in per)
            qp = defaultdict(float); qn = defaultdict(float)
            for k, d in per.items():
                tot = float(sum(d.values()))
                for tok, c in d.items():
                    qp[tok] += (wp[k] / zp) * (c / tot) if zp > 0 else 0.0
                    qn[tok] += (wn[k] / zn) * (c / tot) if zn > 0 else 0.0
            cands = []
            for tok in set(qp) | set(qn):
                a = max(0.0, qp[tok] - qn[tok]); b = max(0.0, qn[tok] - qp[tok])
                if a > 0.0 or b > 0.0:
                    cands.append((tok, a, b))
            if not cands:
                continue
            n_contrast += 1
            cands.sort(key=lambda t: -(t[1] + t[2]))
            for m, (tok, a, b) in enumerate(cands[:M]):
                cand_tok[j, p, m] = tok; cand_a[j, p, m] = a; cand_b[j, p, m] = b
    return cand_tok, cand_a, cand_b, {"n_dec": n_dec, "n_match": n_match, "n_contrast": n_contrast}


def aligned_position_terms(logits_theta: torch.Tensor, cand_tok: torch.Tensor, cand_a: torch.Tensor, cand_b: torch.Tensor,
                           eps: float = 1e-6):
    """Per position (n rows): attract = -sum_m a_m log pi_theta(tok_m), repel = -sum_m b_m log(1 - pi_theta(tok_m)); pad
    entries (tok = -1) contribute nothing. logits_theta [n, V] (grad); cand_* [n, M]. Returns (attract [n], repel [n])."""
    logp = torch.log_softmax(logits_theta.float(), dim=-1)
    valid = (cand_tok >= 0).float()
    lp = logp.gather(-1, cand_tok.clamp(min=0))
    attract = -(cand_a * lp * valid).sum(-1)
    p = lp.exp()
    repel = -(cand_b * torch.log1p(-p.clamp(max=1.0 - eps)) * valid).sum(-1)
    return attract, repel
