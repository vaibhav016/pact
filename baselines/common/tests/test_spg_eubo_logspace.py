"""CPU test (venv_d1): SPG D10-EUBO-LOGSPACE. Runs the real `SPGTrainer._get_per_seq_logps` of upstream and of repro on the
same bf16 logits (model forward and masking replaced by fixed tensors) and checks:
  1. normal inputs: per_seq_logps equal to fp32 rounding, gradients w.r.t. the logits equal to bf16 rounding;
  2. window tokens (p^1.5/(t num_t) subnormal in fp32; eubo_beta 1.5): upstream's forward finite and gradient NaN, repro's
     gradient finite and equal to upstream's at every position where upstream's is finite;
  3. tokens whose p^beta flushes to 0: dropped by both (same value, same gradient);
  4. eubo_beta 1.0 with a bf16-subnormal probability (the p < fp32-tiny branch): repro finite and equal;
  for logp_estimation mix and eubo, with positive, negative and zero advantages.
    python test_spg_eubo_logspace.py
"""
import importlib.util
import os
import sys
import types

import torch

B = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def load(tag):
    spec = importlib.util.spec_from_file_location(f"spg_trainer_{tag}", os.path.join(B, "spg", tag, "spg", "spg_trainer.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SPGTrainer


UP, RE = load("upstream"), load("repro")
BS, NT, P, L, V = 6, 2, 8, 64, 64
MASK = V - 1


def make_case(seed, gaps=()):
    """gaps: list of (b, t, pos, nats) — target logit set `nats` below the others at that masked position."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, V - 1, (BS, P + L), generator=g)
    comp_len = torch.randint(L // 2, L + 1, (BS,), generator=g)
    comp_mask = (torch.arange(L)[None] < comp_len[:, None]).int()
    is_mask = torch.rand(BS, NT, P + L, generator=g) < 0.5
    is_mask[:, :, :P] = False
    logits = torch.randn(BS, NT, P + L, V, generator=g) * 3
    for b, t, pos, nats in gaps:
        is_mask[b, t, P + pos] = True
        is_mask[b, 1 - t, P + pos] = False   # masked in one draw only, so the mean over t stays tiny
        tgt = ids[b, P + pos]
        logits[b, t, P + pos] = torch.randn(V, generator=g) * 0.1
        logits[b, t, P + pos, tgt] = -nats
    pert = torch.where(is_mask, torch.full_like(is_mask, MASK, dtype=torch.long), ids[:, None].expand(-1, NT, -1))
    reward_mask = torch.tensor([True, False, True, False, False, True])
    weights = torch.tensor([0.7, -0.4, 0.0, 0.0, -1.1, 0.3])   # advantages incl. zeros
    return ids, comp_mask, pert, logits.to(torch.bfloat16), reward_mask, weights


def run(cls, case, est, beta):
    ids, comp_mask, pert, logits_bf16, reward_mask, weights = case
    tr = cls.__new__(cls)
    tr.args = types.SimpleNamespace(num_t=NT, logp_estimation=est, mix_weight=0.5, eubo_beta=beta, mask_id=MASK, cfg_scale=0.0)
    leaf = logits_bf16.clone().requires_grad_(True)
    tr.forward_process = lambda batch, prompt_index, mask_id, seed=None, completion_mask=None: (pert, torch.ones_like(pert, dtype=torch.bool))
    tr.get_logits = lambda model, batch, prompt_index, cfg_scale, mask_id, prompt_mask=None: leaf
    out = tr._get_per_seq_logps(None, ids[None], L, [0], torch.ones(BS, P, dtype=torch.long), comp_mask, reward_mask=reward_mask)
    (out[0] * weights).sum().backward()
    return out.detach(), leaf.grad.float()


def close(a, b, rtol, atol):
    return torch.allclose(a, b, rtol=rtol, atol=atol)


fails = []
def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        fails.append(name)


for est in ("mix", "eubo"):
    for beta in (1.5, 1.0):
        for seed in range(5):   # 1. normal inputs
            c = make_case(seed)
            vu, gu = run(UP, c, est, beta)
            vr, gr = run(RE, c, est, beta)
            check(f"normal {est} beta={beta} seed={seed}: upstream finite", torch.isfinite(gu).all().item())
            check(f"normal {est} beta={beta} seed={seed}: forward equal", close(vu, vr, 1e-5, 1e-5))
            check(f"normal {est} beta={beta} seed={seed}: grad equal", close(gu, gr, 2e-2, 1e-4))

    # 2. window tokens, beta 1.5 (in a negative-advantage, a positive-advantage and a zero-advantage completion)
    for nats in (60, 62, 63, 64):   # window for V = 64 and t about 0.5
        c = make_case(10, gaps=[(1, 0, 3, nats), (0, 1, 5, nats), (2, 0, 7, nats)])
        vu, gu = run(UP, c, est, 1.5)
        vr, gr = run(RE, c, est, 1.5)
        fin = torch.isfinite(gu)
        check(f"window {est} {nats} nats: upstream forward finite, gradient NaN", torch.isfinite(vu).all().item() and not fin.all().item())
        check(f"window {est} {nats} nats: forward equal up to upstream's subnormal rounding", close(vu, vr, 0, 5e-2))   # upstream keeps few significant bits of a subnormal x
        check(f"window {est} {nats} nats: repro gradient finite", torch.isfinite(gr).all().item())
        check(f"window {est} {nats} nats: gradient equal where upstream finite", close(gu[fin], gr[fin], 2e-2, 1e-4))

    # 3. flushed tokens (p^1.5 == 0 in fp32): dropped by both
    c = make_case(11, gaps=[(1, 0, 3, 75), (4, 1, 9, 90)])
    vu, gu = run(UP, c, est, 1.5)
    vr, gr = run(RE, c, est, 1.5)
    check(f"flushed {est}: forward equal", close(vu, vr, 1e-5, 1e-5))
    check(f"flushed {est}: grad equal, finite", torch.isfinite(gu).all().item() and close(gu, gr, 2e-2, 1e-4))

    # 4. beta 1.0, bf16-subnormal probability (p < fp32 tiny)
    c = make_case(12, gaps=[(1, 0, 3, 85), (4, 1, 9, 87)])
    vu, gu = run(UP, c, est, 1.0)
    vr, gr = run(RE, c, est, 1.0)
    fin = torch.isfinite(gu)
    check(f"beta1 subnormal {est}: forward equal", close(vu, vr, 1e-4, 1e-4))
    check(f"beta1 subnormal {est}: repro gradient finite", torch.isfinite(gr).all().item())
    print(f"   (beta1 subnormal {est}: upstream gradient finite here: {fin.all().item()})")
    check(f"beta1 subnormal {est}: grad equal where upstream finite", close(gu[fin], gr[fin], 2e-2, 1e-4))

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
