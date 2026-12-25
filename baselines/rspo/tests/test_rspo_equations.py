"""Closed-form toy tests of every RSPO equation used by repro/diffu-grpo/rspo_trainer.py (SPEC.md §6, tests 1, 3-8).
CPU, float64, venv_d1:   python test_rspo_equations.py      (exit 1 on any failure)

  T1  B.1 estimator: rspo_delta == hand-computed mean_k mean_{masked completion} (lp_theta - lp_ref) and == SPG's
      _get_per_seq_logps('elbo') arithmetic ((lp*completion*perturb).sum / (completion*perturb).sum, mean over num_t), per model
  T3  Lemma 1: sum delta_hat = 0, sum w = sum A; detached centering keeps grad delta_hat_i = grad delta_i
  T4  Prop. 4.1 / Thm. 1: autograd(Eq. 3.3) == -1/N J^T (A - lambda delta_hat) == autograd(Eq. 4.3); D.1 forward values;
      negative test: without the detach the lambda-term gradient doubles
  T5  Cor. 4.1: delta = 0 => grad RSPO == grad AW; lambda = 0 => RSPO == AW for any delta
  T6  Prop. 4.2: gradient descent on a full-row-rank linear toy converges to delta_hat = A / lambda; there w = 0
  T7  Remark 3.1: raising lp_theta of the best completion lowers the loss while delta_hat < A / lambda
  T8  advantages: d1's _generate_and_score_completions arithmetic (rewards - group mean) is zero-sum, s_q = 1;
      a zero-std group gives A = 0 (kept)
  M   mask sampler (B.1, SPEC R2-R4): completion-only, post-EOS always masked, never an empty scored set, deterministic
      given the generator, t-marginal ~ U (mean masked fraction ~ 1/2)
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "repro", "diffu-grpo"))
from rspo_trainer import rspo_delta, rspo_loss, sample_rspo_masks  # noqa: E402

torch.set_default_dtype(torch.float64)
OK = True


def check(cond, msg):
    global OK
    OK &= bool(cond)
    print(("PASS " if cond else "FAIL ") + msg, flush=True)


def t1():
    g = torch.Generator().manual_seed(1)
    K, B, L = 2, 3, 5
    lt, lr = -torch.rand(K, B, L, generator=g) * 3, -torch.rand(K, B, L, generator=g) * 3
    scored = torch.rand(K, B, L, generator=g) < 0.5
    scored[:, :, 0] = True
    hand = torch.zeros(B)
    for i in range(B):
        acc = 0.0
        for k in range(K):
            idx = scored[k, i].nonzero().flatten().tolist()
            acc += sum(lt[k, i, j] - lr[k, i, j] for j in idx) / len(idx)
        hand[i] = acc / K
    got = rspo_delta(lt, lr, scored)
    check(torch.allclose(got, hand, atol=1e-12, rtol=0), f"T1 B.1 delta == hand mean over masked completion tokens (max |diff| {(got - hand).abs().max():.1e})")
    # SPG's per-seq ELBO arithmetic for one model (spg_trainer.py:520-532, logp_estimation='elbo'): mean over masked tokens,
    # then mean over num_t; delta = SPG(theta) - SPG(ref) on the same masks
    def spg(lp):
        s = scored.to(lp.dtype)
        return ((lp * s).sum(-1) / s.sum(-1)).mean(0)
    check(torch.allclose(got, spg(lt) - spg(lr), atol=1e-12, rtol=0), "T1 delta == SPG per-seq ELBO(theta) - ELBO(ref) with shared masks")
    # L_c / |M ∩ o| scaling of Eq. B.1 then / L_c (Eq. 3.2) is the same number
    Lc = L
    E = lambda lp: torch.stack([(Lc / scored[k].sum(-1)) * (lp[k] * scored[k]).sum(-1) for k in range(K)]).mean(0)
    check(torch.allclose(got, (E(lt) - E(lr)) / Lc, atol=1e-12, rtol=0), "T1 (E_theta - E_ref)/L_c with Eq. B.1's L_c/|M∩o| weights == delta")


def linear_toy(N=6, d=9, seed=0):
    g = torch.Generator().manual_seed(seed)
    J = torch.randn(N, d, generator=g)
    b = torch.randn(N, generator=g) * 0.1
    A = torch.randn(N, generator=g)
    A = A - A.mean()  # zero-sum (one complete group)
    th = torch.randn(d, generator=g, requires_grad=True)
    return J, b, A, th


def t3_t4_t5():
    J, b, A, th = linear_toy()
    lam = 0.3
    delta = J @ th + b
    loss, dh, w = rspo_loss(delta, A, lam)
    check(abs(dh.sum().item()) < 1e-12, f"T3 sum delta_hat = {dh.sum().item():.1e}")
    check(abs(w.sum().item() - A.sum().item()) < 1e-12, "T3 sum w = sum A (Lemma 1)")
    gdh = torch.autograd.grad(dh[2], th, retain_graph=True)[0]
    check(torch.allclose(gdh, J[2], atol=1e-12), "T3 grad delta_hat_i = grad delta_i (center detached)")
    g_rspo = torch.autograd.grad(loss, th)[0]
    dhv = (delta - delta.mean()).detach()
    g_hand = -(J.T @ (A - lam * dhv)) / len(A)
    check(torch.allclose(g_rspo, g_hand, atol=1e-12), "T4 Prop. 4.1: grad = -1/N J^T (A - lambda delta_hat)")
    delta = J @ th + b
    dhq = delta - delta.mean().detach()
    lquad = -(A * dhq).mean() + lam / 2 * (dhq ** 2).mean()
    g_quad = torch.autograd.grad(lquad, th)[0]
    check(torch.allclose(g_rspo, g_quad, atol=1e-12), "T4 Thm. 1: grad RSPO == grad of the matched quadratic Eq. 4.3")
    l1 = loss.item()
    check(abs(l1 - (-(A * dhv).mean() + lam * (dhv ** 2).mean()).item()) < 1e-12, "T4 D.1: forward value = -<A,dh> + lambda ||dh||^2")
    check(abs(l1 - lquad.item() - lam / 2 * (dhv ** 2).mean().item()) < 1e-12, "T4 D.1: RSPO forward - quad forward = lambda/2 ||dh||^2")
    # negative test: no detach on w -> lambda-term gradient doubles
    delta = J @ th + b
    dhn = delta - delta.mean().detach()
    lneg = -((A - lam * dhn) * dhn).mean()
    g_neg = torch.autograd.grad(lneg, th)[0]
    pen = g_rspo - (-(J.T @ A) / len(A))
    check(torch.allclose(g_neg - (-(J.T @ A) / len(A)), 2 * pen, atol=1e-12), "T4 negative: without sg the lambda-term gradient is exactly doubled")
    # Cor. 4.1
    th0 = torch.linalg.lstsq(J, -b.unsqueeze(1)).solution.squeeze(1).detach().requires_grad_(True)  # delta(th0) ~ 0 needs N<=d
    d0 = J @ th0 + b
    check(d0.abs().max().item() < 1e-10, "T5 toy reaches delta = 0")
    lr_, _, _ = rspo_loss(d0, A, lam)
    gr = torch.autograd.grad(lr_, th0)[0]
    d0 = J @ th0 + b
    law = -(A * (d0 - d0.mean().detach())).mean()
    ga = torch.autograd.grad(law, th0)[0]
    check(torch.allclose(gr, ga, atol=1e-10), "T5 Cor. 4.1: at delta = 0 grad RSPO == grad AW")
    delta = J @ th + b
    l0, _, _ = rspo_loss(delta, A, 0.0)
    check(abs(l0.item() - (-(A * (delta - delta.mean())).mean()).item()) < 1e-12, "T5 lambda = 0: RSPO == AW (value)")


def t6():
    J, b, A, th = linear_toy(N=6, d=12, seed=3)
    lam = 0.5
    opt = torch.optim.SGD([th], lr=0.5)
    for _ in range(4000):
        opt.zero_grad()
        loss, dh, w = rspo_loss(J @ th + b, A, lam)
        loss.backward()
        opt.step()
    _, dh, w = rspo_loss(J @ th + b, A, lam)
    err = (dh.detach() - A / lam).abs().max().item()
    check(err < 1e-8, f"T6 Prop. 4.2: descent converges to delta_hat = A/lambda (max err {err:.1e})")
    check(w.abs().max().item() < 1e-8 * max(1, A.abs().max().item() / lam), f"T6 at the fixed point every w = 0 (max |w| {w.abs().max().item():.1e})")


def t7():
    A = torch.tensor([1.0, -0.5, -0.5])
    lam = 0.01
    base = torch.tensor([0.0, 0.0, 0.0])
    lp = torch.zeros(3, requires_grad=True)
    loss, _, _ = rspo_loss(base + lp, A, lam)
    g = torch.autograd.grad(loss, lp)[0]
    check(g[0].item() < 0, "T7 Remark 3.1: d loss / d lp_theta(best) < 0 (raising its likelihood lowers the loss)")
    big = torch.tensor([300.0, -150.0, -150.0])  # delta_hat beyond A / lambda = (100, -50, -50)
    lp = torch.zeros(3, requires_grad=True)
    loss, _, w = rspo_loss(big + lp, A, lam)
    g = torch.autograd.grad(loss, lp)[0]
    check(g[0].item() > 0 and w[0].item() < 0, "T7 past the target the coefficient reverses (w < 0, pushes the score back)")


def t8():
    # d1 diffu_grpo_trainer.py:540-546 (advantages = rewards - group mean, no std division = RSPO s_q = 1)
    r = torch.tensor([4.0, 1.0, 1.0, 0.0, 2.0, 1.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0])
    G = 6
    mean = r.view(-1, G).mean(1).repeat_interleave(G)
    adv = r - mean
    check(torch.allclose(adv.view(-1, G).sum(1), torch.zeros(2), atol=1e-12), "T8 d1 advantages are zero-sum per group")
    check(torch.allclose(adv[:6], torch.tensor([2.5, -0.5, -0.5, -1.5, 0.5, -0.5])), "T8 hand values (s_q = 1)")
    check(torch.all(adv[6:] == 0), "T8 zero-std group -> A = 0 (kept, App. F)")


def tm():
    g = torch.Generator().manual_seed(0)
    cm = torch.zeros(4, 40, dtype=torch.long)
    for i, n in enumerate([40, 13, 1, 27]):
        cm[i, :n] = 1
    m = sample_rspo_masks(cm, 2, 1e-3, g)
    check(m.shape == (2, 4, 40), "M shape [K, B, L]")
    check(bool((m | cm.bool()).all()), "M post-EOS positions always masked")
    sc = m & cm.bool()
    check(bool((sc.sum(-1) >= 1).all()), "M every (k, i) scores >= 1 completion token (B.1 resampling)")
    m2 = sample_rspo_masks(cm, 2, 1e-3, torch.Generator().manual_seed(0))
    check(torch.equal(m, m2), "M deterministic given the generator")
    big = torch.ones(400, 256, dtype=torch.long)
    fr = sample_rspo_masks(big, 1, 1e-3, torch.Generator().manual_seed(5))[0].double().mean(-1)
    check(abs(fr.mean().item() - 0.5) < 0.04 and fr.min() < 0.05 and fr.max() > 0.95, f"M masked fraction ~ U(0,1): mean {fr.mean():.3f}")


if __name__ == "__main__":
    t1(); t3_t4_t5(); t6(); t7(); t8(); tm()
    print("RSPO EQUATION TESTS", "PASS" if OK else "FAIL")
    sys.exit(0 if OK else 1)
