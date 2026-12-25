"""DAMTrainer.continue_from / compute_loss on the tiny pinned-architecture LLaDA (CPU, fp32, venv_d1)  —  SPEC.md §6 test 8.
  python test_dam_continuation.py      (exit 1 on any failure)
  S1  theta = base (LoRA B = 0): log w == 0 for every trajectory, so c = K softmax(r) exactly
  S2  every continuation writes exactly the masked positions of X_t (unmasked tokens untouched, nothing left masked);
      the first step writes ONE token, at a position masked in X_t, inside the first block that has a mask
  S3  log w equals an independent replay: re-run every recorded write of trajectory k under the adapter and with the
      adapter disabled and sum log pi_base - log pi_ubar (random LoRA B); first-jump log-probs match the replay
  S4  same global RNG state -> identical continuations (resume / grad-check reproducibility)
  S5  compute_loss (one micro-batch, real reward functions of the GSM8K task layer, all K first jumps) equals the hand
      formula mean_k w (rho - c log rho - c + c log c) on the trainer's own (Y_k, c_k), and its gradient at theta = ubar
      is (1 - c) grad log pi_theta(Y | X_t)
  S6  random in-block positions (USER 2026-10-09): independent of the model given the RNG; first jump ~ uniform
"""
import os
import sys
import types
from collections import defaultdict
from contextlib import contextmanager

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "repro", "diffu-grpo"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
sys.path.insert(0, HERE)
from toy_llada import tiny_llada  # noqa: E402
import dam_trainer as DT  # noqa: E402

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
                    p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    m.train()
    return m


def fake_self(model, K=6, bl=8, tok=None, rfs=None):
    s = types.SimpleNamespace()
    s.args = types.SimpleNamespace(mask_id=MASK, dam_cont_temperature=1.0, block_length=bl, dam_cont_tokens_per_step=2,
                                   dam_first_jump_one_token=True, dam_K=K, dam_rate_weight=False, dam_use_all_k=True, dam_cont_order="random",
                                   dam_max_resample=100, seed=333, gradient_accumulation_steps=2, output_dir="/tmp/x")
    s.add_gumbel_noise = types.MethodType(DT.DiffuGRPOTrainer.add_gumbel_noise, s)
    s.continue_from = types.MethodType(DT.DAMTrainer.continue_from, s)
    s._score = types.MethodType(DT.DAMTrainer._score, s)
    s._local_generator = types.MethodType(DT.DAMTrainer._local_generator, s)
    s.state = types.SimpleNamespace(global_step=4)
    s._step = 3
    s.model = model
    s.model_wrapped = model
    s.control = types.SimpleNamespace(should_evaluate=False)
    s._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    s.accelerator = types.SimpleNamespace(unwrap_model=lambda m: m, gather_for_metrics=lambda t: t, process_index=0)
    s.processing_class = tok
    s.reward_funcs = rfs or []
    s.reward_weights = torch.ones(len(s.reward_funcs))
    return s


def xt_example(P=5, L=24, seed=2):
    g = torch.Generator().manual_seed(seed)
    x1 = torch.randint(0, 1000, (1, P + L), generator=g)
    xt = x1.clone()
    m = torch.rand(L, generator=g) < 0.5
    m[3] = True
    xt[0, P:][m] = MASK
    return x1, xt, P


@contextmanager
def _null():
    yield


def main():
    m0 = peft_model(zero_b=True)
    x1, xt, P = xt_example()
    s = fake_self(m0)
    torch.manual_seed(0)
    x, (pos, tok, lpu, lpb), logw = s.continue_from(m0, m0.disable_adapter, xt, P, 6)
    check(torch.equal(logw, torch.zeros_like(logw)) and torch.equal(lpu, lpb), "S1 theta = base: log w == 0, first-jump log-probs equal")
    r = torch.randn(6, dtype=torch.float64)
    check(torch.allclose(DT.dam_coefficients(logw, r), 6 * torch.softmax(r, 0), atol=1e-14), "S1 c = K softmax(r)")
    was = xt[0] == MASK
    ok = bool((x[:, ~was] == xt[0, ~was]).all()) and not bool((x == MASK).any())
    check(ok, "S2 continuations write exactly the masked positions of X_t and leave nothing masked")
    first_block = P + (int(was[P:].nonzero()[0]) // 8) * 8
    check(bool(was[pos].all()) and bool(((pos >= first_block) & (pos < first_block + 8)).all()),
          "S2 the first jump is one token at a masked position inside the first block that has a mask")
    # S6 (USER 2026-10-09): positions are uniformly random inside the block and do not depend on the model
    m_alt = peft_model(zero_b=False, seed=13)
    torch.manual_seed(3)
    _, (p0, _, _, _), _ = s.continue_from(m0, m0.disable_adapter, xt, P, 6)
    torch.manual_seed(3)
    _, (p1, _, _, _), _ = fake_self(m_alt).continue_from(m_alt, m_alt.disable_adapter, xt, P, 6)
    check(torch.equal(p0, p1), "S6 same RNG, two different models -> identical first-jump positions (positions are model-independent)")
    cand = [int(i) for i in (was.nonzero().flatten()) if first_block <= int(i) < first_block + 8]
    counts = {c: 0 for c in cand}
    torch.manual_seed(5)
    for _ in range(60):
        _, (pp, _, _, _), _ = s.continue_from(m0, m0.disable_adapter, xt, P, 6)
        for v in pp.tolist():
            counts[v] += 1
    n = sum(counts.values()); e = n / len(cand)
    chi2 = sum((o - e) ** 2 / e for o in counts.values())
    check(chi2 < 3 * len(cand) + 10, f"S6 first-jump position ~ uniform over the {len(cand)} masked positions of the first block "
          f"(chi2 {chi2:.1f}, {n} draws)")
    check(bool((x[torch.arange(6), pos] == tok).all()), "S2 the recorded first-jump token is the one written")

    # S3: replay with random LoRA B (record the write order by instrumenting scatter_ through a wrapper tensor op)
    m1 = peft_model(zero_b=False, seed=5)
    s1 = fake_self(m1)
    order = []
    orig_scatter = torch.Tensor.scatter_

    def rec_scatter(self, dim, index, src):
        if self.dtype == torch.long and tuple(self.shape) == (6, xt.size(1)):  # only continue_from's write into x
            order.append((self.clone(), index.clone(), src.clone()))
        return orig_scatter(self, dim, index, src)
    torch.Tensor.scatter_ = rec_scatter
    try:
        torch.manual_seed(1)
        x, (pos, tok, lpu, lpb), logw = s1.continue_from(m1, m1.disable_adapter, xt, P, 6)
    finally:
        torch.Tensor.scatter_ = orig_scatter
    rep = torch.zeros(6, dtype=torch.float64)
    first_rep = None
    with torch.no_grad():
        for state, idx, src in order:
            lg_u = m1(state).logits.double(); lg_u[..., MASK] = -float("inf")  # D13: [MASK] is not a writable token
            lu = torch.log_softmax(lg_u, -1)
            with m1.disable_adapter():
                lg_b = m1(state).logits.double(); lg_b[..., MASK] = -float("inf")
                lb = torch.log_softmax(lg_b, -1)
            rows = torch.arange(6).unsqueeze(1)
            rep += (lb[rows, idx, src] - lu[rows, idx, src]).sum(1)
            if first_rep is None:
                first_rep = (lu[rows, idx, src][:, 0], lb[rows, idx, src][:, 0])
    check(torch.allclose(rep, logw, atol=1e-9) and logw.abs().max() > 1e-3,
          f"S3 log w == independent replay over {len(order)} decode steps (max |diff| {(rep - logw).abs().max():.1e}, |log w| up to {logw.abs().max():.2f})")
    check(torch.allclose(first_rep[0], lpu, atol=1e-9) and torch.allclose(first_rep[1], lpb, atol=1e-9), "S3 first-jump log-probs match the replay")

    # S4
    torch.manual_seed(7)
    xa, fa, wa = s1.continue_from(m1, m1.disable_adapter, xt, P, 6)
    torch.manual_seed(7)
    xb, fb, wb = s1.continue_from(m1, m1.disable_adapter, xt, P, 6)
    check(torch.equal(xa, xb) and torch.equal(wa, wb), "S4 same RNG state -> identical continuations")

    # S5: compute_loss with the real GSM8K reward functions (PACT task layer, d1 factor)
    import model_load
    import tasklayer
    tokz = model_load.load_tokenizer()
    rfs, _ = tasklayer.reward_functions("gsm8k", "d1")
    ds, _ = tasklayer.load_train_rows("gsm8k")
    ex = ds[0]
    pids = tokz.apply_chat_template(ex["prompt"], add_generation_prompt=True, return_tensors="pt")
    L = 16
    comp = torch.randint(0, 1000, (1, L))
    s5 = fake_self(m1, K=6, bl=8, tok=tokz, rfs=rfs)
    DT.unwrap_model_for_generation = lambda mw, acc: _null_yield(mw)
    inputs = {"prompt_ids": pids, "completion_ids": comp, "dam_examples": [ex]}
    torch.manual_seed(11)
    loss = DT.DAMTrainer.compute_loss(s5, m1, inputs)
    # hand: rerun the same pieces with the same generator / RNG
    torch.manual_seed(11)
    g = s5._local_generator()
    for _ in range(100):
        t = torch.rand((), generator=g).item()
        msk = DT.reciprocal_projection(L, t, g)
        if msk.any():
            break
    x1 = torch.cat([pids, comp], 1)
    xt5 = x1.clone(); xt5[0, pids.size(1):][msk] = MASK
    cont, (pos, tok, lpu, lpb), logw = s5.continue_from(m1, m1.disable_adapter, xt5, pids.size(1), 6)
    rr = s5._score(cont, pids.size(1), ex).double()
    c = DT.dam_coefficients(logw, rr)
    k = torch.arange(6)  # USER 2026-10-09: all K first jumps
    lpt = torch.log_softmax(m1(xt5).logits[0, pos[k]].float(), -1).gather(-1, tok[k].unsqueeze(-1)).squeeze(-1).double()
    lr_ = lpt - lpu[k]
    hand = (torch.exp(lr_) - c[k] * lr_ - c[k] + torch.xlogy(c[k], c[k])).mean()
    check(abs(loss.item() - hand.item()) < 1e-6 * max(1, abs(hand.item())), f"S5 compute_loss {loss.item():.8e} == hand formula {hand.item():.8e}")
    lg = m1(xt5).logits[0, pos[k]].float()
    lp_th = torch.log_softmax(lg, -1).gather(-1, tok[k].unsqueeze(-1)).squeeze(-1).double()
    ps = [p for p in m1.parameters() if p.requires_grad]
    gl = torch.autograd.grad(DT.dam_gkl_loss(lp_th, lp_th.detach(), c[k]).mean(), ps, retain_graph=True)
    glog = torch.autograd.grad(((1 - c[k].detach()) * lp_th).mean(), ps)
    gd = max((a - b).abs().max().item() for a, b in zip(gl, glog))
    check(gd < 1e-7, f"S5 gradient at theta = ubar == mean_k (1 - c_k) grad log pi_theta(Y_k|X_t) (c in [{c.min().item():.3f}, {c.max().item():.3f}], max |diff| {gd:.1e})")
    check({"dam/ess_over_K", "dam/c_selected", "dam/logw_mean", "dam/cont_reward_mean"} <= set(s5._metrics["train"]),
          "S5 diagnostics logged: " + ", ".join(sorted(s5._metrics["train"])))
    s6_mask_never_written()
    print("DAM CONTINUATION TESTS", "PASS" if OK else "FAIL")
    sys.exit(0 if OK else 1)


def s6_mask_never_written():
    """D13 regression: the toy model's [MASK] logit is boosted far above every real token; continue_from must still return
    a continuation with no [MASK] left (it raised 'continuation left masked tokens' on GPU at DAM Countdown round ~564)."""
    torch.manual_seed(0)
    m = peft_model(zero_b=True)
    orig = m.forward
    def fwd(*a, **k):
        o = orig(*a, **k); o.logits[..., MASK] += 50.0; return o
    m.forward = fwd
    s = fake_self(m, K=4)
    _, xt, P = xt_example()
    x1, first, logw = s.continue_from(m, _null, xt, P, 4)
    check(not bool((x1[:, P:] == MASK).any()), "S6 [MASK] boosted by +50 is never written; continuation fully unmasked")


@contextmanager
def _null_yield(m):
    yield m


if __name__ == "__main__":
    main()
