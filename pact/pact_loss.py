"""pact_loss.py — pure functions for PACT (Denoising-Order Flow Balance; notes/NOVEL_METHOD.md §4).
Kernel of one transition x_t -> x_{t+1} that commits the ordered positions S_t = (i_1..i_k) with tokens a:
    log P_F(x_{t+1}|x_t) = log PL(S_t | c(x_t,.)/tau) + sum_j log pi(a_{i_j} | x_t, i_j),   c(x,i) = max_a log pi(a|x,i)
Local balance residual (Doob h-transform of the reference chain):
    delta_t = [log P_F^theta - log P_F^ref](x_{t+1}|x_t) - [log h(x_{t+1}) - log h(x_t)],   log h(terminal) = r/beta.
"""
import torch
import torch.nn.functional as F


def plackett_luce_logprob(scores: torch.Tensor, order: torch.Tensor, tau: float) -> torch.Tensor:
    """log-probability of picking, sequentially without replacement, the positions order[:, 0], order[:, 1], ... from
    softmax(scores/tau) over the still-available candidates. scores [n, m] (-inf = not a candidate); order [n, k] long
    (column indices into m; -1 = pad, ignored). Returns [n] (float32)."""
    n, m = scores.shape
    s = (scores.float() / float(tau)).clone()
    out = torch.zeros(n, device=scores.device, dtype=torch.float32)
    ar = torch.arange(n, device=scores.device)
    for r in range(order.size(1)):
        pick = order[:, r]
        valid = pick >= 0
        pk = pick.clamp(min=0)
        lse = torch.logsumexp(s, dim=-1)
        out = out + torch.where(valid, s[ar, pk] - lse, torch.zeros_like(out))
        s = s.masked_fill(F.one_hot(pk, m).bool() & valid.unsqueeze(1), float("-inf"))
    return out


def order_entropy(scores: torch.Tensor, tau: float) -> torch.Tensor:
    """Entropy (nats) of the first-pick distribution softmax(scores/tau) per row; rows without candidates -> 0."""
    lp = torch.log_softmax(scores.float() / float(tau), dim=-1)
    p = lp.exp()
    h = -(torch.where(torch.isfinite(lp), p * lp, torch.zeros_like(p))).sum(-1)
    return torch.nan_to_num(h, nan=0.0)


def balance_residual(tok_lr: torch.Tensor, ord_lr: torch.Tensor, logh_t: torch.Tensor, logh_next: torch.Tensor,
                     use_tok: bool = True, use_ord: bool = True) -> torch.Tensor:
    """delta = (tok_lr + ord_lr) - (logh_next - logh_t), all [n]."""
    lr = (tok_lr if use_tok else torch.zeros_like(tok_lr)) + (ord_lr if use_ord else torch.zeros_like(ord_lr))
    return lr - (logh_next - logh_t)


def value_regression(logh: torch.Tensor, r: torch.Tensor, beta: float, log_scale: bool = True) -> torch.Tensor:
    """Monte-Carlo regression of the log-flow toward the trajectory's terminal value: log-scale (log h - r/beta)^2 (default;
    bounded targets, well-conditioned) or exp-scale (h - e^{r/beta})^2 (unbiased for E[e^{r/beta}|x] but large gradients)."""
    if log_scale:
        return (logh - r.float() / float(beta)) ** 2
    return (logh.exp() - (r.float() / float(beta)).exp()) ** 2


def transition_sets(unmask_steps: torch.Tensor, unmask_rank: torch.Tensor, ts: torch.Tensor, block_length: int):
    """For rows [b] and steps ts [b]: committed mask S [b, C] (unmask_steps == t), the block index of the step [b] (all
    committed positions of a step lie in one block), and the ordered local column indices order [b, k_max] (positions
    sorted by within-step rank, expressed relative to the block start; -1 pad)."""
    b, C = unmask_steps.shape
    S = unmask_steps == ts.unsqueeze(1)
    if not bool(S.any(dim=1).all()):
        raise RuntimeError("PACT: a sampled step committed no position")
    pos = torch.arange(C, device=unmask_steps.device).unsqueeze(0).expand(b, -1)
    first = torch.where(S, pos, torch.full_like(pos, C)).min(dim=1).values
    block = first // block_length
    kmax = int(S.sum(dim=1).max().item())
    order = torch.full((b, kmax), -1, dtype=torch.long, device=unmask_steps.device)
    for i in range(b):
        p = S[i].nonzero(as_tuple=True)[0]
        rk = unmask_rank[i][p]
        p = p[torch.argsort(rk)]
        order[i, : p.numel()] = p - block[i] * block_length
    return S, block, order
