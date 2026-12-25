"""RSPOTrainer.compute_loss on the tiny pinned-architecture LLaDA (CPU, fp32, venv_d1)  —  SPEC.md §6 test 2 + wiring.
  python test_rspo_tiny.py      (exit 1 on any failure)
  C1  coupling: zero-initialised LoRA B (theta = reference) -> delta == 0 exactly with the shared masks, so the loss is 0
      and its gradient equals the advantage-weighted gradient (Cor. 4.1 on the real model path)
  C2  the same completions with INDEPENDENT masks for theta and ref give delta != 0 (the coupling is what makes C1 exact)
  C3  random LoRA B: compute_loss == an independent re-implementation (d1-style F.cross_entropy log-probs, masks drawn from
      the trainer's own generator, Eq. 3.2/3.3 written out), value and gradient
  C4  the masks depend only on (seed, global_step, rank, _step % accum): resume-invariant and different across ranks
The trainer method is bound to a minimal stand-in for `self` (accelerator / state / metrics stubs); no Trainer is built.
"""
import os
import sys
import types
from collections import defaultdict

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "repro", "diffu-grpo"))
sys.path.insert(0, HERE)
from toy_llada import tiny_llada  # noqa: E402
import rspo_trainer as RT  # noqa: E402

OK = True
MASK = 126336


def check(cond, msg):
    global OK
    OK &= bool(cond)
    print(("PASS " if cond else "FAIL ") + msg, flush=True)


def peft_model(zero_b=True, seed=0):
    from peft import LoraConfig, get_peft_model
    base, _ = tiny_llada(seed=0)
    m = get_peft_model(base, LoraConfig(r=8, lora_alpha=4, lora_dropout=0.0, task_type="CAUSAL_LM",
                                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]))
    if not zero_b:
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for n, p in m.named_parameters():
                if "lora_B" in n:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    m.train()
    return m


def fake_self(model, step=3, rank=0, _step=5, K=2, lam=0.01, accum=2):
    s = types.SimpleNamespace()
    s.args = types.SimpleNamespace(seed=333, rspo_K=K, rspo_lambda=lam, rspo_t_eps=1e-3, rspo_max_resample=100,
                                   mask_id=MASK, gradient_accumulation_steps=accum)
    s.state = types.SimpleNamespace(global_step=step)
    s._step = _step
    s.model = model
    s.control = types.SimpleNamespace(should_evaluate=False)
    s._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    s.accelerator = types.SimpleNamespace(unwrap_model=lambda m: m, gather_for_metrics=lambda t: t, process_index=rank)
    s._mask_generator = types.MethodType(RT.RSPOTrainer._mask_generator, s)
    s._clean_token_logps = RT.RSPOTrainer._clean_token_logps
    return s


def batch(B=6, P=7, L=10, seed=1):
    g = torch.Generator().manual_seed(seed)
    prompt = torch.randint(0, 1000, (1, P), generator=g).repeat(B, 1)
    comp = torch.randint(0, 1000, (B, L), generator=g)
    cm = torch.ones(B, L, dtype=torch.long)
    for i, n in enumerate([10, 7, 3, 10, 1, 5][:B]):
        cm[i, n:] = 0
        comp[i, n - 1] = 126081  # EOS ends the completion
    r = torch.randn(B, generator=g)
    adv = r - r.mean()
    return {"prompt_ids": prompt, "completion_ids": comp, "completion_mask": cm, "advantages": adv}


def manual(model, inp, s):
    """Independent re-implementation: masks from the trainer's generator, log-probs via -F.cross_entropy as d1 does."""
    P = inp["prompt_ids"].size(1)
    K, lam = s.args.rspo_K, s.args.rspo_lambda
    ids = torch.cat([inp["prompt_ids"], inp["completion_ids"]], 1)
    msk = RT.sample_rspo_masks(inp["completion_mask"], K, 1e-3, s._mask_generator(), 100)
    deltas = []
    for i in range(ids.size(0)):
        acc = 0.0
        for k in range(K):
            x = ids[i].clone()
            x[P:][msk[k, i]] = MASK
            lt = -F.cross_entropy(model(x[None]).logits[0, P:], ids[i, P:], reduction="none")
            with model.disable_adapter(), torch.no_grad():
                lr = -F.cross_entropy(model(x[None]).logits[0, P:], ids[i, P:], reduction="none")
            sc = msk[k, i] & inp["completion_mask"][i].bool()
            acc = acc + (lt - lr)[sc].mean()
        deltas.append(acc / K)
    d = torch.stack(deltas)
    dh = d - d.mean().detach()
    w = inp["advantages"] - lam * dh.detach()
    return -(w * dh).mean(), d


def grads(model, loss):
    ps = [p for p in model.parameters() if p.requires_grad]
    return torch.autograd.grad(loss, ps, allow_unused=True)


def main():
    inp = batch()
    m0 = peft_model(zero_b=True)
    s = fake_self(m0)
    loss0 = RT.RSPOTrainer.compute_loss(s, m0, inp)
    check(loss0.item() == 0.0 and s._metrics["train"]["rspo/var_B_delta"][-1] == 0.0,
          f"C1 theta = ref (LoRA B = 0): delta == 0 exactly with shared masks, loss {loss0.item()}")
    g_r = grads(m0, RT.RSPOTrainer.compute_loss(fake_self(m0), m0, inp))
    # AW surrogate on the same masks: -mean(A * delta_hat)
    s2 = fake_self(m0)
    P = inp["prompt_ids"].size(1)
    msk = RT.sample_rspo_masks(inp["completion_mask"], 2, 1e-3, s2._mask_generator(), 100)
    ids = torch.cat([inp["prompt_ids"], inp["completion_ids"]], 1)
    noisy = ids.unsqueeze(0).repeat(2, 1, 1)
    c = noisy[:, :, P:]; c[msk] = MASK; noisy[:, :, P:] = c
    noisy = noisy.view(-1, ids.size(1))
    tg = inp["completion_ids"].unsqueeze(0).expand(2, -1, -1).reshape(-1, inp["completion_ids"].size(1))
    lt = RT.RSPOTrainer._clean_token_logps(m0, noisy, tg, P).view(2, 6, -1)
    with torch.no_grad(), m0.disable_adapter():
        lr = RT.RSPOTrainer._clean_token_logps(m0, noisy, tg, P).view(2, 6, -1)
    d = RT.rspo_delta(lt, lr, msk & inp["completion_mask"].bool().unsqueeze(0))
    g_aw = grads(m0, -(inp["advantages"] * (d - d.mean().detach())).mean())
    same = all((a is None and b is None) or torch.allclose(a, b, atol=1e-10) for a, b in zip(g_r, g_aw))
    nz = sum(int(a is not None and a.abs().sum() > 0) for a in g_r)
    check(same and nz > 0, f"C1 Cor. 4.1 on the model: grad RSPO == grad AW at theta = ref ({nz} nonzero LoRA grads)")
    # C2: independent masks for ref
    msk2 = RT.sample_rspo_masks(inp["completion_mask"], 2, 1e-3, torch.Generator().manual_seed(999), 100)
    n2 = ids.unsqueeze(0).repeat(2, 1, 1)
    c = n2[:, :, P:]; c[msk2] = MASK; n2[:, :, P:] = c
    with torch.no_grad(), m0.disable_adapter():
        lr2 = RT.RSPOTrainer._clean_token_logps(m0, n2.view(-1, ids.size(1)), tg, P).view(2, 6, -1)
    with torch.no_grad():
        lt1 = RT.RSPOTrainer._clean_token_logps(m0, noisy, tg, P).view(2, 6, -1)
    sc1 = (msk & inp["completion_mask"].bool()).double()
    sc2 = (msk2 & inp["completion_mask"].bool()).double()
    d_ind = ((lt1 * sc1).sum(-1) / sc1.sum(-1) - (lr2 * sc2).sum(-1) / sc2.sum(-1)).mean(0)
    check(d_ind.abs().max().item() > 1e-6, f"C2 independent masks -> delta != 0 (max |delta| {d_ind.abs().max().item():.2e})")
    # C3
    m1 = peft_model(zero_b=False, seed=4)
    s3 = fake_self(m1)
    l_tr = RT.RSPOTrainer.compute_loss(s3, m1, inp)
    g_tr = grads(m1, l_tr)
    l_man, d_man = manual(m1, inp, fake_self(m1))
    g_man = grads(m1, l_man)
    check(abs(l_tr.item() - l_man.item()) < 1e-6 * max(1, abs(l_man.item())) and abs(l_man.item()) > 0,
          f"C3 compute_loss {l_tr.item():.8e} == independent implementation {l_man.item():.8e}")
    gd = max((a - b).abs().max().item() for a, b in zip(g_tr, g_man) if a is not None)
    gn = max(a.abs().max().item() for a in g_tr if a is not None)
    check(gd <= 1e-5 * gn and gn > 0, f"C3 gradients agree (max |diff| {gd:.2e}, max |g| {gn:.2e})")
    want = {"rspo/var_B_delta", "rspo/abs_batch_offset_raw", "rspo/abs_batch_offset_centered", "rspo/mean_abs_w",
            "rspo/frac_w_opposes_A", "rspo/masked_frac"}
    check(want <= set(s3._metrics["train"]) and s3._metrics["train"]["rspo/abs_batch_offset_centered"][-1] < 1e-6,
          "C3 diagnostics logged (Var_B(delta), batch offsets, |w|); centered offset ~ 0 (Table 2)")
    # C4
    a = RT.sample_rspo_masks(inp["completion_mask"], 2, 1e-3, fake_self(m1, step=7, _step=3)._mask_generator())
    b = RT.sample_rspo_masks(inp["completion_mask"], 2, 1e-3, fake_self(m1, step=7, _step=1)._mask_generator())  # 3 % 2 == 1 % 2
    c_ = RT.sample_rspo_masks(inp["completion_mask"], 2, 1e-3, fake_self(m1, step=7, _step=1, rank=1)._mask_generator())
    check(torch.equal(a, b) and not torch.equal(a, c_), "C4 masks depend on _step % accum (resume-invariant) and on the rank")
    print("RSPO TINY TESTS", "PASS" if OK else "FAIL")
    sys.exit(0 if OK else 1)


if __name__ == "__main__":
    main()
