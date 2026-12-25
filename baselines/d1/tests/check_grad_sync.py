"""Gradient sync vs hand-averaged gradients, and repro-vs-upstream loss/gradient bit-identity, on toy run A's optimizer step D1T_DUMP_STEP (1).

From A_dump/: init_trainable.pt (LoRA weights at the start of that step), loss_rank<r>_step<s>.pt (inputs of every compute_loss call of
that optimizer step on every rank, with the trainer's _step at the call), synced_grads_preclip.pt (rank 0's gradients
after DDP's all-reduce, before clipping). In ONE process, without DDP:
  1. rebuild the tiny LLaDA + the entry script's LoraConfig, load the initial LoRA weights;
  2. for every (rank, micro-step): loss = DiffuGRPOTrainer.compute_loss(...) on the dumped inputs (the trainer's own method,
     bound to a minimal stand-in for `self`), check it equals the loss the run computed, backward(loss / accum);
  3. average the accumulated gradients over ranks and compare with the synced gradients (HF 4.49: loss / accum because TRL
     sets model_accepts_loss_kwargs=False; DDP averages over ranks);
  4. repeat 2 with the UPSTREAM trainer module (upstream/diffu-grpo/diffu_grpo_trainer.py, imported from the read-only tree):
     losses and gradients must be bit-identical to the repro module's.
"""
import argparse
import glob
import importlib.util
import os
import re
import sys
import types
from collections import defaultdict

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
D1 = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(D1, "..", "common"))
sys.path.insert(0, HERE)
from toy_llada import tiny_llada  # noqa: E402


def load_trainer_module(path, name):
    d = os.path.dirname(path)
    sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.path.remove(d)
    return mod


def build_model(init):
    from peft import LoraConfig, get_peft_model
    import yaml
    y = yaml.safe_load(open(os.path.join(D1, "repro", "diffu-grpo", "slurm_scripts", "train.yaml")))
    base, _ = tiny_llada(seed=0)
    cfg = LoraConfig(r=y["lora_r"], lora_alpha=y["lora_alpha"],
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
                     task_type="CAUSAL_LM", lora_dropout=y["lora_dropout"])  # = diffu_grpo_train.py's LoraConfig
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


def fake_self(cls, args, step):
    s = types.SimpleNamespace()
    s.args = args
    s._step = step
    s.beta = args.beta
    s.epsilon = args.epsilon
    s.num_iterations = args.num_iterations
    s.control = types.SimpleNamespace(should_evaluate=False)
    s._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    s.accelerator = types.SimpleNamespace(gather_for_metrics=lambda t: t)
    for meth in ("_get_per_token_logps", "forward_process", "get_logits"):
        setattr(s, meth, types.MethodType(getattr(cls, meth), s))
    return s


def grads_for(cls, args, dumps, init, accum, nproc):
    m = build_model(init)
    losses = {}
    for (r, st), d in sorted(dumps.items()):
        loss = cls.compute_loss(fake_self(cls, args, d["_step"]), m, d["inputs"])
        losses[(r, st)] = loss.detach().clone()
        (loss / accum / nproc).backward()
    g = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
    return losses, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--mu", type=int, required=True)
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
        dumps[(r, st)] = torch.load(f)
    ok = len(dumps) == a.nproc * a.accum
    print(f"{'PASS' if ok else 'FAIL'} {len(dumps)} compute_loss dumps for the dumped optimizer step (= nproc*accum = {a.nproc * a.accum})")

    rep = load_trainer_module(os.path.join(D1, "repro", "diffu-grpo", "diffu_grpo_trainer.py"), "d1_repro_trainer")
    ups = load_trainer_module(os.path.join(D1, "upstream", "diffu-grpo", "diffu_grpo_trainer.py"), "d1_upstream_trainer")
    sys.path.insert(0, os.path.join(D1, "repro", "diffu-grpo"))
    from diffu_grpo_config import DiffuGRPOConfig
    from trl import TrlParser, ModelConfig
    import subprocess
    cli = subprocess.check_output(["bash", "-c", f"source {D1}/configs/{a.task}.sh; printf '%s\\n' \"${{OFFICIAL_ARGS[@]}}\""]).decode().split()
    os.chdir(os.path.join(D1, "repro"))
    sys.argv = ["x"] + cli + ["--output_dir", "/tmp/unused", "--num_iterations", str(a.mu), "--use_cpu", "true", "--bf16", "false"]
    args, _ = TrlParser((DiffuGRPOConfig, ModelConfig)).parse_args_and_config()

    loss_r, g_r = grads_for(rep.DiffuGRPOTrainer, args, dumps, init, a.accum, a.nproc)
    for k, d in sorted(dumps.items()):
        same = torch.equal(loss_r[k], d["loss"].to(loss_r[k].dtype))
        diff = (loss_r[k] - d["loss"]).abs().item()
        ok &= diff <= 1e-6 * max(1.0, d["loss"].abs().item())
        print(f"{'PASS' if diff <= 1e-6 * max(1.0, d['loss'].abs().item()) else 'FAIL'} rank {k[0]} _step {k[1]}: "
              f"hand loss {loss_r[k].item():.8e} vs run {d['loss'].item():.8e} ({'bitwise' if same else f'|diff| {diff:.2e}'})")
    keys = sorted(synced)
    if set(keys) != set(g_r):
        print("FAIL gradient name sets differ", sorted(set(keys) ^ set(g_r))[:5]); ok = False
    num = sum(((g_r[k] - synced[k]).double() ** 2).sum().item() for k in keys) ** 0.5
    den = sum((synced[k].double() ** 2).sum().item() for k in keys) ** 0.5
    mx = max((g_r[k] - synced[k]).abs().max().item() for k in keys)
    nz = sum(int((synced[k] != 0).any()) for k in keys)
    good = den > 0 and num / den < 1e-5
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} synced (DDP, 2 ranks) vs hand-averaged gradients: ||diff||/||g|| = {num / max(den, 1e-30):.3e}, "
          f"max |diff| {mx:.3e}, ||g|| {den:.4e}, {nz}/{len(keys)} tensors nonzero")
    # the hypothesis HF would follow without TRL's model_accepts_loss_kwargs=False (sum over micro-steps): must NOT match
    num2 = sum(((g_r[k] * a.accum - synced[k]).double() ** 2).sum().item() for k in keys) ** 0.5
    print(f"INFO  same comparison against sum-over-accum (no /accum): ||diff||/||g|| = {num2 / max(den, 1e-30):.3e} (expected large)")

    loss_u, g_u = grads_for(ups.DiffuGRPOTrainer, args, dumps, init, a.accum, a.nproc)
    lb = all(torch.equal(loss_u[k], loss_r[k]) for k in loss_r)
    gb = all(torch.equal(g_u[k], g_r[k]) for k in g_r)
    ok &= lb and gb
    print(f"{'PASS' if lb and gb else 'FAIL'} upstream vs repro DiffuGRPOTrainer: losses bit-identical {lb}, gradients bit-identical {gb}")
    print("GRAD SYNC", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
