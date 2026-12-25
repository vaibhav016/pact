"""Gradient sync vs hand-averaged gradients on toy run A's optimizer step T_DUMP_STEP (RSPO; adapted from
baselines/d1/tests/check_grad_sync.py). From A_dump/: init_trainable.pt (LoRA weights at the start of that step),
loss_rank<r>_step<s>.pt (inputs of every compute_loss call of that step on every rank, with the global CPU RNG state at its
entry, global_step, rank and _step), synced_grads_preclip.pt (rank 0's gradients after DDP's all-reduce, before clipping).
In ONE process, without DDP:
  1. rebuild the tiny LLaDA + the entry script's LoraConfig (r/alpha/dropout from the resolved config), load the weights;
  2. for every (rank, micro-step): restore the RNG state, loss = RSPOTrainer.compute_loss(...) on the dumped inputs (the
     trainer's own method, bound to a minimal stand-in for `self` with that rank's index and global_step); it must equal the
     loss the run computed; backward(loss / accum / nproc);
  3. the accumulated gradients must equal the synced gradients (HF 4.49 divides by accum because TRL sets
     model_accepts_loss_kwargs=False; DDP averages over ranks), and the sum-over-accum hypothesis must NOT match.
  python check_grad_sync_rspo.py --work <dir> --accum 2 --nproc 2
"""
import argparse
import glob
import hashlib
import os
import re
import sys
import types
from collections import defaultdict
from contextlib import contextmanager

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPRO = os.path.abspath(os.path.join(HERE, "..", "repro"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
sys.path.insert(0, os.path.join(REPRO, "diffu-grpo"))
sys.path.insert(0, HERE)
from toy_llada import tiny_llada  # noqa: E402
import rspo_trainer as MT  # noqa: E402
from rspo_config import RSPOConfig  # noqa: E402


def resolved_args(work):
    from trl import TrlParser, ModelConfig
    cli = open(os.path.join(work, "args.txt")).read().split("\n")
    cli = [c for c in cli if c]
    os.chdir(REPRO)
    sys.argv = ["x"] + cli
    return TrlParser((RSPOConfig, ModelConfig)).parse_args_and_config()


def build_model(init, mcfg):
    from peft import LoraConfig, get_peft_model
    base, _ = tiny_llada(seed=0)
    cfg = LoraConfig(r=mcfg.lora_r, lora_alpha=mcfg.lora_alpha,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
                     task_type="CAUSAL_LM", lora_dropout=mcfg.lora_dropout)  # = rspo_train.py's LoraConfig
    m = get_peft_model(base, cfg)
    names = {n for n, p in m.named_parameters() if p.requires_grad}
    if names != set(init):
        raise RuntimeError(f"trainable names differ: {sorted(names ^ set(init))[:5]}")
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n in init:
                p.copy_(init[n])
    m.train()
    return m


def jitter_rfs(task):
    import tasklayer
    fns, _ = tasklayer.reward_functions(task, "d1")
    first = fns[0]

    def jittered(prompts=None, completions=None, **kw):
        out = first(prompts=prompts, completions=completions, **kw)
        txt = [tasklayer._text(c) for c in completions]
        return [None if v is None else v + 0.01 * (int(hashlib.sha1(t.encode()).hexdigest(), 16) % 7) for v, t in zip(out, txt)]
    return [jittered] + fns[1:]


@contextmanager
def _yield(m):
    yield m


def fake_self(args, model, d, task):
    s = types.SimpleNamespace()
    s.args = args
    s._step = d["_step"]
    s.state = types.SimpleNamespace(global_step=d["global_step"])
    s.beta, s.num_iterations = args.beta, args.num_iterations
    s.model = s.model_wrapped = model
    s.control = types.SimpleNamespace(should_evaluate=False)
    s._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    s.accelerator = types.SimpleNamespace(unwrap_model=lambda m: m, gather_for_metrics=lambda t: t, process_index=d["rank"])
    cls = MT.RSPOTrainer
    for meth in ("_mask_generator", "_local_generator", "continue_from", "_score", "add_gumbel_noise"):
        if hasattr(cls, meth):
            setattr(s, meth, types.MethodType(getattr(cls, meth), s))
    if hasattr(cls, "_clean_token_logps"):
        s._clean_token_logps = cls._clean_token_logps
    if "rspo" == "dam":
        import model_load
        s.processing_class = model_load.load_tokenizer()
        s.reward_funcs = jitter_rfs(task)
        s.reward_weights = torch.ones(len(s.reward_funcs))
        MT.unwrap_model_for_generation = lambda mw, acc: _yield(mw)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--accum", type=int, required=True)
    ap.add_argument("--nproc", type=int, required=True)
    ap.add_argument("--task", default="gsm8k")
    a = ap.parse_args()
    D = os.path.join(a.work, "A_dump")
    init = torch.load(os.path.join(D, "init_trainable.pt"))
    synced = torch.load(os.path.join(D, "synced_grads_preclip.pt"))
    dumps = {}
    for f in glob.glob(os.path.join(D, "loss_rank*_step*.pt")):
        r, st = map(int, re.search(r"rank(\d+)_step(\d+)", f).groups())
        dumps[(r, st)] = torch.load(f, weights_only=False)
    ok = len(dumps) == a.nproc * a.accum
    print(f"{'PASS' if ok else 'FAIL'} {len(dumps)} compute_loss dumps for the dumped optimizer step (= nproc*accum = {a.nproc * a.accum})")
    args, mcfg = resolved_args(a.work)
    m = build_model(init, mcfg)
    for (r, st), d in sorted(dumps.items()):
        torch.set_rng_state(d["rng"])
        loss = MT.RSPOTrainer.compute_loss(fake_self(args, m, d, a.task), m, d["inputs"])
        diff = (loss.detach() - d["loss"]).abs().item()
        good = diff <= 1e-6 * max(1.0, d["loss"].abs().item())
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} rank {r} _step {st}: hand loss {loss.item():.8e} vs run {d['loss'].item():.8e} "
              f"({'bitwise' if diff == 0 else f'|diff| {diff:.2e}'})")
        (loss / a.accum / a.nproc).backward()
    g = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.requires_grad and p.grad is not None}
    keys = sorted(synced)
    if set(keys) != set(g):
        print("FAIL gradient name sets differ", sorted(set(keys) ^ set(g))[:5]); ok = False
    num = sum(((g[k] - synced[k]).double() ** 2).sum().item() for k in keys) ** 0.5
    den = sum((synced[k].double() ** 2).sum().item() for k in keys) ** 0.5
    nz = sum(int((synced[k] != 0).any()) for k in keys)
    good = den > 0 and num / den < 1e-5
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} synced (DDP, {a.nproc} ranks) vs hand-averaged gradients: ||diff||/||g|| = {num / max(den, 1e-30):.3e}, "
          f"||g|| {den:.4e}, {nz}/{len(keys)} tensors nonzero")
    num2 = sum(((g[k] * a.accum - synced[k]).double() ** 2).sum().item() for k in keys) ** 0.5
    bad = num2 / max(den, 1e-30) > 0.1
    ok &= bad
    print(f"{'PASS' if bad else 'FAIL'} sum-over-accum hypothesis rejected: ||diff||/||g|| = {num2 / max(den, 1e-30):.3e}")
    print("GRAD SYNC", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
