"""Closed-form toy tests of every DAM equation used by repro/diffu-grpo/dam_trainer.py (SPEC.md §6, tests 1-7).
CPU, float64, venv_d1:   python test_dam_equations.py      (exit 1 on any failure)

Toy: masked CTMC on N = 2 positions, vocabulary {1, 2, 3}, mask m; any-order base Q^base(y|x) = pi_base(v | x, n) / |M(x)|
(position chosen uniformly, token from a random table), reward table r(x1); g = -r.
  T1  App. A.4 (Eqs. 54-67): MC of the (12) and (13) denominators vs closed forms (exact value, bias (63), relative bias and
      relative variance of (13) from (66)/(67))
  T2  Prop. 2.5 / Eqs. 6, 42, 84, 85: V by enumeration, Q* = Q^base e^{-V(y)+V(x)} is normalised and its path law equals
      p^base(X1) e^{r(X1)} / Z exactly (Eq. 2)
  T3  Prop. 2.4 / Eq. 13 with Eq. 41 path ratios: the denominator's IS mean equals e^{-V(x)} (marginal ratio and path ratio
      alike); E[a_hat(y)] -> e^{-V(y)+V(x)} as K grows; dam_coefficients == the direct Eq. 13 product, to 1e-12
  T4  Eq. 11 + 14 with Q = pi / |M|: dam_gkl_loss == (1/Q^ubar) D_gKL(Q^theta, Q^base a_hat) (value and autograd);
      position factor cancels; grad at theta = ubar is (1 - c) grad log pi; the expected loss over y ~ Q^ubar with exact
      a = e^{-V(y)+V(x)} is minimised at Q^theta = Q* (Eq. 10)
  T5  Eq. 41: log p^u(X)/p^base(X) over a path = sum of per-jump log Q^u/Q^base = sum of token log-ratios (positions shared)
  T6  end-to-end DAM (Alg. 1, on-policy, K = 32, Adam 1e-2) on the toy: KL(p* || p^theta) at X1 falls by > 10x
  T7  reciprocal projection keeps each token w.p. t; block_schedule writes exactly the masked count, first step one token
  T8  the implemented continuation kernel (blocks left to right, uniformly random positions inside a block, 1 then <=2
      tokens per step) enumerated in closed form: path ratio == token-only ratio, the Eq. 13 IS identity holds exactly,
      E_u[w | z] = p_base(z)/p_u(z); contrast: confidence-ordered positions make the token-only ratio biased
"""
import itertools
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "repro", "diffu-grpo"))
from dam_trainer import block_schedule, dam_coefficients, dam_gkl_loss, reciprocal_projection  # noqa: E402

torch.set_default_dtype(torch.float64)
OK = True
M = 0           # mask symbol in the toy
V = (1, 2, 3)   # vocabulary
N = 2


def check(cond, msg):
    global OK
    OK &= bool(cond)
    print(("PASS " if cond else "FAIL ") + msg, flush=True)


# ---------------------------------------------------------------- T1: App. A.4
def t1():
    th, ph, Nn, R = 0.3, 0.4, 200, 20000
    g = torch.Generator().manual_seed(0)
    true = 1.0 / (th * math.exp(50) + 1 - th)                                   # (59)
    corr = torch.rand(R, Nn, generator=g) < ph                                 # model samples, 1 = z_correct
    eg = torch.where(corr, torch.tensor(math.exp(-50)), torch.tensor(1.0))     # e^{g(X1)}, g = -50 1[correct]
    est12 = eg.mean(1)
    check(abs(est12.mean().item() - (ph * math.exp(-50) + 1 - ph)) < 0.01, f"T1 (62) mean = phi e^-50 + 1 - phi ({est12.mean():.4f})")
    check(abs((est12.mean().item() - true) - (1 - ph)) < 0.01, "T1 (63) bias of (12) ~ 1 - phi")
    w = torch.where(corr, torch.tensor(th / ph * math.exp(50)), torch.tensor((1 - th) / (1 - ph)))  # (65)
    inv = 1.0 / w.mean(1)
    rel_bias = inv.mean().item() / true - 1
    pred = (1 - ph) / (Nn * ph)                                                 # (66) / true
    check(abs(rel_bias - pred) < 0.003, f"T1 (66) relative bias of (13) {rel_bias:.4f} vs (1-phi)/(N phi) = {pred:.4f}")
    rel_var = (inv.var().item()) / true ** 2
    check(abs(rel_var / pred - 1) < 0.15, f"T1 (67) relative variance of (13) {rel_var:.4f} vs {pred:.4f}")
    check(abs(est12.mean().item() - true) / true > 1e20 and abs(rel_bias) < 0.01, "T1 (13) bias is e^-50 smaller than (12)'s")


# ---------------------------------------------------------------- toy CTMC
def states():
    return list(itertools.product((M,) + V, repeat=N))


def masked(x):
    return [i for i in range(N) if x[i] == M]


def make_table(seed):
    g = torch.Generator().manual_seed(seed)
    return {(x, n): torch.softmax(torch.randn(3, generator=g) * 1.5, 0) for x in states() for n in masked(x)}


def jumps(x, pi):
    """y -> Q(y|x) for every single-token unmask of x (any-order: position uniform)."""
    out = {}
    Mx = masked(x)
    for n in Mx:
        for j, v in enumerate(V):
            y = list(x); y[n] = v
            out[tuple(y)] = out.get(tuple(y), 0.0) + pi[(x, n)][j] / len(Mx)
    return out


def terminal_law(x, pi):
    if not masked(x):
        return {x: 1.0}
    out = {}
    for y, q in jumps(x, pi).items():
        for z, p in terminal_law(y, pi).items():
            out[z] = out.get(z, 0.0) + q * p
    return out


def reward_table(seed):
    g = torch.Generator().manual_seed(seed)
    return {z: float(torch.randn((), generator=g) * 1.5) for z in itertools.product(V, repeat=N)}


def value(x, pi_b, r):
    return -math.log(sum(p * math.exp(r[z]) for z, p in terminal_law(x, pi_b).items()))      # (42), g = -r


def t2():
    pib, r = make_table(1), reward_table(2)
    x0 = (M, M)
    ok = True
    Qstar = {}
    for x in states():
        if not masked(x):
            continue
        J = jumps(x, pib)
        Qs = {y: q * math.exp(-value(y, pib, r) + value(x, pib, r)) for y, q in J.items()}
        ok &= abs(sum(Qs.values()) - 1) < 1e-12
        Qstar[x] = Qs
    check(ok, "T2 Q* = Q^base e^{-V(y)+V(x)} is normalised at every masked state (Eq. 85)")

    def law_star(x):
        if not masked(x):
            return {x: 1.0}
        out = {}
        for y, q in Qstar[x].items():
            for z, p in law_star(y).items():
                out[z] = out.get(z, 0.0) + q * p
        return out
    ps, pb = law_star(x0), terminal_law(x0, pib)
    Z = sum(pb[z] * math.exp(r[z]) for z in pb)
    err = max(abs(ps[z] - pb[z] * math.exp(r[z]) / Z) for z in pb)
    check(err < 1e-12, f"T2 path law of Q* == p^base(X1) e^r / Z (Eq. 2), max err {err:.1e}")
    return pib, r


def sample_path(x, pi, g):
    """Any-order path from x under pi: list of (state_before, position, token, Q(y|x) token prob, n_masked)."""
    path = []
    while masked(x):
        Mx = masked(x)
        n = Mx[int(torch.randint(len(Mx), (1,), generator=g))]
        j = int(torch.multinomial(pi[(x, n)], 1, generator=g))
        path.append((x, n, j))
        y = list(x); y[n] = V[j]; x = tuple(y)
    return x, path


def path_logratio(path, pi_num, pi_den):
    return sum(math.log(pi_num[(x, n)][j]) - math.log(pi_den[(x, n)][j]) for x, n, j in path)


def t3(pib, r):
    piu = make_table(7)
    x = (M, M)
    g = torch.Generator().manual_seed(3)
    # denominator of (13): (1/K) sum p^base/p^u e^{-g}  ->  E_base[e^{r}] = e^{-V(x)}
    target = math.exp(-value(x, pib, r))
    S = 40000
    marg_b, marg_u = terminal_law(x, pib), terminal_law(x, piu)
    vals_path, vals_marg = [], []
    for _ in range(S):
        z, path = sample_path(x, piu, g)
        vals_path.append(math.exp(path_logratio(path, pib, piu) + r[z]))
        vals_marg.append(marg_b[z] / marg_u[z] * math.exp(r[z]))
    for name, vals in (("path ratio (Eq. 41)", vals_path), ("marginal ratio", vals_marg)):
        m = sum(vals) / S
        se = (sum((v - m) ** 2 for v in vals) / (S - 1) / S) ** 0.5
        check(abs(m - target) < 4 * se, f"T3 IS denominator with {name}: {m:.5f} vs e^-V(x) {target:.5f} (4 SE = {4 * se:.5f})")
    # E[a_hat(y)] -> e^{-V(y)+V(x)} as K grows, at a fixed first jump y. The numerator (Z from y) and the denominator
    # (K end points from x) are independent, so E[a_hat] = E[num] * E[1/den_K]; each factor is tested with its own SE.
    y = (1, M)
    nums = []
    for _ in range(S):
        z, path = sample_path(y, piu, g)
        nums.append(math.exp(path_logratio(path, pib, piu) + r[z]))
    mn = sum(nums) / S
    se_n = (sum((v - mn) ** 2 for v in nums) / (S - 1) / S) ** 0.5
    tn = math.exp(-value(y, pib, r))
    check(abs(mn - tn) < 4 * se_n, f"T3 numerator of (13) is unbiased for e^-V(y): {mn:.5f} vs {tn:.5f} (4 SE {4 * se_n:.5f})")
    tinv = math.exp(value(x, pib, r))
    pool = vals_path                                     # i.i.d. draws of p^base/p^u e^{r} from x (above)
    res = {}
    for K in (4, 64, 1024):
        reps = len(pool) // K
        inv = [1.0 / (sum(pool[i * K:(i + 1) * K]) / K) for i in range(reps)]
        m = sum(inv) / reps
        se = (sum((v - m) ** 2 for v in inv) / max(reps - 1, 1) / reps) ** 0.5
        res[K] = (m / tinv - 1, se / tinv)
    b4, b1024 = abs(res[4][0]), abs(res[1024][0])
    check(b1024 < b4 and b1024 < 4 * res[1024][1] + 0.01,
          "T3 1/denominator -> e^V(x) as K grows (self-normalised IS bias): rel bias K=4 "
          f"{res[4][0]:+.4f}, 64 {res[64][0]:+.4f}, 1024 {res[1024][0]:+.4f} (SE {res[1024][1]:.4f})")
    truth = math.exp(-value(y, pib, r) + value(x, pib, r))
    prod = mn * (1 + res[1024][0]) * tinv
    check(abs(prod / truth - 1) < 4 * (se_n / mn + res[1024][1]) + 0.01, f"T3 E[a_hat] at K=1024 = {prod:.4f} vs e^(-V(y)+V(x)) = {truth:.4f}")
    # dam_coefficients == direct Eq. 13 product for trajectory k (Y_k, Z_k = first jump / end of trajectory k)
    K = 12
    trajs = [sample_path(x, piu, g) for _ in range(K)]
    logw = torch.tensor([path_logratio(p, pib, piu) for _, p in trajs])
    rr = torch.tensor([r[z] for z, _ in trajs])
    c = dam_coefficients(logw, rr)
    den = sum(math.exp(lw + rv) for lw, rv in zip(logw.tolist(), rr.tolist())) / K
    direct = []
    for (z, p) in trajs:
        (x_, n_, j_) = p[0]
        first = math.log(pib[(x_, n_)][j_]) - math.log(piu[(x_, n_)][j_])
        rest = path_logratio(p[1:], pib, piu)
        a_hat = math.exp(rest + r[z]) / den                         # Eq. 13 at y = Y_k with Z = Z_k
        direct.append(math.exp(first) * a_hat)                      # pi_base(Y_k) / pi_ubar(Y_k) * a_hat
    err = (c - torch.tensor(direct)).abs().max().item()
    check(err < 1e-12, f"T3 dam_coefficients == (pi_base/pi_ubar)(Y_k) a_hat_k (Eq. 13), max |diff| {err:.1e}")
    check(abs(c.sum().item() - K) < 1e-12, "T3 sum_k c_k = K")


def t4():
    g = torch.Generator().manual_seed(4)
    nM = 3                                    # |M(x)|
    logits = torch.randn(5, generator=g, requires_grad=True)
    lbar = (logits.detach() + 0.3 * torch.randn(5, generator=g))
    pib = torch.softmax(torch.randn(5, generator=g), 0)
    vy, a_hat, lam = 2, 0.7, 1.9
    pt, pu = torch.softmax(logits, 0), torch.softmax(lbar, 0)
    Qt, Qu, Qb = pt[vy] / nM, pu[vy] / nM, pib[vy] / nM
    w = Qb * a_hat
    full = lam * (1 / Qu) * (Qt - w + w * torch.log(w / Qt))        # Eq. 11 with Eq. 14 at the sampled y, times lambda^base
    c = torch.tensor(pib[vy].item() * a_hat / pu[vy].item())
    ours = dam_gkl_loss(torch.log_softmax(logits, 0)[vy], torch.log(pu[vy]), c, lam)
    check(abs(full.item() - ours.item()) < 1e-12, "T4 dam_gkl_loss == (1/Q^ubar) D_gKL(Q^theta, Q^base a_hat) (position factor cancels)")
    g1 = torch.autograd.grad(full, logits)[0]
    g2 = torch.autograd.grad(dam_gkl_loss(torch.log_softmax(logits, 0)[vy], torch.log(pu[vy]), c, lam), logits)[0]
    check(torch.allclose(g1, g2, atol=1e-12), "T4 autograd identical")
    lg = logits.detach().clone().requires_grad_(True)
    l0 = dam_gkl_loss(torch.log_softmax(lg, 0)[vy], torch.log_softmax(lg.detach(), 0)[vy], c, lam)
    g0 = torch.autograd.grad(l0, lg)[0]
    glog = torch.autograd.grad(torch.log_softmax(lg, 0)[vy], lg)[0]
    check(torch.allclose(g0, lam * (1 - c) * glog, atol=1e-12), "T4 at theta = ubar: grad = lambda (1 - c) grad log pi_theta(Y)")
    # Eq. 10: E_{y ~ Q^ubar}[(1/Q^ubar) D_gKL] = sum_y D_gKL is minimised at Q^theta = Q^base a with exact a (toy T2)
    pib_t, r = make_table(1), reward_table(2)
    x = (M, M)
    J = jumps(x, pib_t)
    ys = sorted(J)
    qb = torch.tensor([J[y] for y in ys])
    a = torch.tensor([math.exp(-value(y, pib_t, r) + value(x, pib_t, r)) for y in ys])
    target = qb * a
    z = torch.zeros(len(ys), requires_grad=True)
    opt = torch.optim.Adam([z], lr=0.05)
    for _ in range(3000):
        opt.zero_grad()
        q = torch.softmax(z, 0)
        loss = (q - target + target * torch.log(target / q)).sum()
        loss.backward()
        opt.step()
    err = (torch.softmax(z, 0) - target).abs().max().item()
    check(err < 1e-6, f"T4 Eq. 10: the gKL matching minimiser over a normalised Q is Q* = Q^base a (max err {err:.1e})")


def t5(pib):
    piu = make_table(9)
    g = torch.Generator().manual_seed(5)
    ok = True
    for _ in range(50):
        z, path = sample_path((M, M), piu, g)
        lq = 0.0
        for x, n, j in path:                               # per-jump log Q^u/Q^base with the position factor 1/|M|
            y = list(x); y[n] = V[j]; y = tuple(y)
            lq += math.log(jumps(x, piu)[y]) - math.log(jumps(x, pib)[y])
        ok &= abs(lq - (-path_logratio(path, pib, piu))) < 1e-12
    check(ok, "T5 Eq. 41: sum log Q^u/Q^base over jumps == sum of token log-ratios (position factor cancels)")


def t6():
    pib, r = make_table(11), reward_table(12)
    x0 = (M, M)
    keys = sorted(pib)
    logits = {k: torch.log(pib[k]).clone().requires_grad_(True) for k in keys}   # theta starts at the base
    opt = torch.optim.Adam(list(logits.values()), lr=1e-2)
    pb = terminal_law(x0, pib)
    Z = sum(pb[z] * math.exp(r[z]) for z in pb)
    pstar = {z: pb[z] * math.exp(r[z]) / Z for z in pb}

    def kl():
        pu = terminal_law(x0, {k: torch.softmax(v.detach(), 0) for k, v in logits.items()})
        return sum(p * math.log(p / pu[z]) for z, p in pstar.items())
    kl0 = kl()
    g = torch.Generator().manual_seed(6)
    K = 32
    for it in range(1500):
        piu = {k: torch.softmax(v.detach(), 0) for k, v in logits.items()}
        x1, _ = sample_path(x0, piu, g)                                   # line 2 (on-policy, no buffer, as App. C.1)
        for _ in range(100):                                               # line 5
            t = torch.rand((), generator=g).item()
            msk = reciprocal_projection(N, t, g)
            if msk.any():
                break
        xt = tuple(M if msk[i] else x1[i] for i in range(N))
        trajs = [sample_path(xt, piu, g) for _ in range(K)]                # line 6
        logw = torch.tensor([path_logratio(p, pib, piu) for _, p in trajs])
        rr = torch.tensor([r[z] for z, _ in trajs])
        c = dam_coefficients(logw, rr)                                     # line 8
        k = int(torch.randint(K, (1,), generator=g))                       # line 7
        xs, n, j = trajs[k][1][0]
        lp_theta = torch.log_softmax(logits[(xs, n)], 0)[j]
        loss = dam_gkl_loss(lp_theta, torch.log(piu[(xs, n)][j]), c[k])    # line 9
        opt.zero_grad()
        loss.backward()
        opt.step()
    kl1 = kl()
    check(kl1 < kl0 / 10, f"T6 end-to-end DAM on the toy: KL(p*||p_theta) {kl0:.4f} -> {kl1:.5f}")


def t7():
    g = torch.Generator().manual_seed(8)
    fr = torch.stack([(~reciprocal_projection(256, 0.3, g)).double().mean() for _ in range(400)]).mean().item()
    check(abs(fr - 0.3) < 0.01, f"T7 reciprocal projection keeps a token w.p. t (t = 0.3: {fr:.3f})")
    check(bool(reciprocal_projection(50, 0.0, g).all()) and not bool(reciprocal_projection(50, 1.0, g).any()),
          "T7 t = 0 fully masked, t = 1 clean")
    ok = True
    for n in range(0, 33):
        for first in (True, False):
            s = block_schedule(n, 2, first)
            ok &= sum(s) == n and all(1 <= v <= 2 for v in s)
            if n and first:
                ok &= s[0] == 1
            if n and not first:
                ok &= len(s) == math.ceil(n / 2)
    check(ok, "T7 block_schedule: writes exactly the masked count, <= 2 per step, first step 1 token, N/2 steps otherwise")
    check(block_schedule(32, 2, False) == [2] * 16, "T7 a full block without the first jump = d1's 16 steps of 2")


def t8():
    """USER 2026-10-09 kernel, enumerated in closed form: blocks filled left to right, inside the earliest masked block a
    uniformly random subset of masked positions is written (first step 1 token, later steps <= 2, block_schedule), tokens
    drawn independently per written position. N = 4 positions in 2 blocks of 2, vocabulary {1,2,3}."""
    from itertools import combinations
    NB, BL = 4, 2
    g = torch.Generator().manual_seed(21)
    tabs = {}

    def pi(tab, x, n):
        key = (tab, x, n)
        if key not in tabs:
            tabs[key] = torch.softmax(torch.randn(3, generator=g) * 1.2, 0)
        return tabs[key]

    def paths(x, first, rule):
        """all (prob_u, prob_b, sum token log-ratio, end) from x; rule 'random' or 'conf' (model-dependent positions)."""
        Mx = [i for i in range(NB) if x[i] == M]
        if not Mx:
            return [(1.0, 1.0, 0.0, x)]
        b = Mx[0] // BL
        blk = [i for i in Mx if i // BL == b]
        n = block_schedule(len(blk), 2, first)[0]
        out = []
        if rule == "random":
            subsets = [(c, 1.0 / math.comb(len(blk), n)) for c in combinations(blk, n)]
        else:  # positions with the largest max-prob under u (deterministic, depends on the model)
            order = sorted(blk, key=lambda i: -float(pi("u", x, i).max()))
            subsets = [(tuple(sorted(order[:n])), 1.0)]
        for pos, ppos in subsets:
            for toks in itertools.product(range(3), repeat=n):
                y = list(x)
                pu, pb, lr = ppos, (1.0 / math.comb(len(blk), n) if rule == "random" else 1.0), 0.0
                for i, j in zip(pos, toks):
                    y[i] = V[j]
                    pu *= float(pi("u", x, i)[j]); pb *= float(pi("b", x, i)[j])
                    lr += math.log(float(pi("b", x, i)[j])) - math.log(float(pi("u", x, i)[j]))
                if rule != "random":
                    pb *= 1.0  # the base would choose positions by ITS own confidence; token-only ratio ignores that
                for qu, qb, l2, z in paths(tuple(y), False, rule):
                    out.append((pu * qu, pb * qb, lr + l2, z))
        return out

    x = (M, M, M, M)
    P_ = paths(x, True, "random")
    su, sb = sum(p[0] for p in P_), sum(p[1] for p in P_)
    check(abs(su - 1) < 1e-12 and abs(sb - 1) < 1e-12, f"T8 block-random kernel: {len(P_)} paths, probabilities sum to 1 under u and base")
    err = max(abs(math.log(pb / pu) - lr) for pu, pb, lr, _ in P_)
    check(err < 1e-12, f"T8 path ratio p_base/p_u == exp(sum of token log-ratios) on every path (position factor cancels), max err {err:.1e}")
    rr = {z: float(torch.randn((), generator=g)) for z in itertools.product(V, repeat=NB)}
    lhs = sum(pu * math.exp(lr + rr[z]) for pu, pb, lr, z in P_)       # E_u[w e^r] with the token-only ratio (the code's)
    pbz = {}
    for pu, pb, lr, z in P_:
        pbz[z] = pbz.get(z, 0.0) + pb
    rhs = sum(p * math.exp(rr[z]) for z, p in pbz.items())              # E_base[e^r], enumerated
    check(abs(lhs / rhs - 1) < 1e-12, f"T8 IS identity exact: E_u[w e^r] = E_base[e^r] = {rhs:.6f} (Eq. 13 denominator target)")
    puz = {}
    wz = {}
    for pu, pb, lr, z in P_:
        puz[z] = puz.get(z, 0.0) + pu
        wz[z] = wz.get(z, 0.0) + pu * math.exp(lr)
    err = max(abs(wz[z] / puz[z] - pbz[z] / puz[z]) for z in puz)
    check(err < 1e-12, f"T8 E_u[path ratio | X1 = z] = p_base(z|x)/p_u(z|x) for all {len(puz)} end points (max err {err:.1e})")
    C = paths(x, True, "conf")
    lhs_c = sum(pu * math.exp(lr + rr[z]) for pu, pb, lr, z in C)
    check(abs(lhs_c / rhs - 1) > 1e-3, f"T8 contrast: with model-dependent (confidence) positions the token-only ratio is biased "
          f"(E_u[w e^r] = {lhs_c:.4f} vs {rhs:.4f})")


if __name__ == "__main__":
    t1()
    pib, r = t2()
    t3(pib, r)
    t4()
    t5(pib)
    t6()
    t7()
    t8()
    print("DAM EQUATION TESTS", "PASS" if OK else "FAIL")
    sys.exit(0 if OK else 1)
