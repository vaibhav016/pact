"""CPU/gloo test driver for RSPO: runs the REAL repro entry (repro/diffu-grpo/rspo_train.py, unmodified) under torchrun with a
tiny LLaDA (tests/toy_llada.py) in place of the 8B checkpoint. Adapted from baselines/d1/tests/toy_entry.py (read-only).
Test-only changes, all by monkeypatching before the entry runs (nothing under repro/ is touched):
  * model_load.load_llada_bf16 -> tiny fp32 LLaDA from the pinned modeling_llada.py (pinned snapshot path);
  * tasklayer.load_train_rows  -> the T_ROWS shortest rows of the real PACT task file;
  * T_REWARD_JITTER=1: +0.01*(sha1(completion) % 7) on the first reward component, so the tiny model's all-zero rewards
    still give nonzero advantages / tilts and the gradient test is not vacuous;
  * observation hooks (no effect on the update):
      T_LOG=<prefix>  per-rank JSONL of every generation (global_step, _step, prompt hashes, advantages) and every
                      compute_loss (global_step, _step, loss);
      T_DUMP=<dir>    for optimizer step T_DUMP_STEP: the inputs of every compute_loss call, the global CPU RNG state at its
                      entry (LoRA dropout and, for DAM, the continuation sampler draw from it), the trainable weights at the
                      start of the step, and rank 0's synchronized pre-clip gradients;
  * torch.load(map_location="cpu:<i>") -> "cpu" (transformers 4.49 + CPU DDP).
  torchrun --nproc_per_node 2 toy_entry_rspo.py <the launcher's args + test overrides>
"""
import hashlib
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPRO_ENTRY_DIR = os.path.abspath(os.path.join(HERE, "..", "repro", "diffu-grpo"))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "common")))
sys.path.insert(0, REPRO_ENTRY_DIR)
sys.path.insert(0, HERE)

import torch  # noqa: E402
import model_load  # noqa: E402
import tasklayer  # noqa: E402
from toy_llada import tiny_llada  # noqa: E402

RANK = int(os.environ.get("RANK", "0"))
LOG = os.environ.get("T_LOG")
DUMP = os.environ.get("T_DUMP")
DUMP_STEP = int(os.environ.get("T_DUMP_STEP", "2"))
TRAINER = {}


def _log(rec):
    if LOG:
        with open(f"{LOG}.rank{RANK}.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")


model_load.load_llada_bf16 = lambda **kw: tiny_llada(seed=int(os.environ.get("T_MODEL_SEED", "0")))
_orig_rows = tasklayer.load_train_rows


def _short_rows(task):
    ds, meta = _orig_rows(task)
    k = int(os.environ.get("T_ROWS", "8"))
    tok = model_load.load_tokenizer()
    lens = [len(tok.apply_chat_template(p, add_generation_prompt=True)) for p in ds["prompt"]]
    idx = sorted(range(len(lens)), key=lambda i: (lens[i], i))[:k]
    idx.sort()
    meta = dict(meta, test_subset=f"{k} shortest rows ({min(lens[i] for i in idx)}-{max(lens[i] for i in idx)} tokens)")
    if RANK == 0:
        print(f"[toy] rows: {meta['test_subset']}", flush=True)
    return ds.select(idx), meta


tasklayer.load_train_rows = _short_rows


def jitter_reward_functions(task, family, none_to_nan=False, _orig=tasklayer.reward_functions):
    fns, factor = _orig(task, family, none_to_nan)
    first = fns[0]

    def jittered(prompts=None, completions=None, **kw):
        out = first(prompts=prompts, completions=completions, **kw)
        txt = [tasklayer._text(c) for c in completions]
        return [None if v is None else v + 0.01 * (int(hashlib.sha1(t.encode()).hexdigest(), 16) % 7) for v, t in zip(out, txt)]
    jittered.__name__ = first.__name__
    return [jittered] + fns[1:], factor


if os.environ.get("T_REWARD_JITTER") == "1":
    tasklayer.reward_functions = jitter_reward_functions

_orig_torch_load = torch.load


def _torch_load(*a, **kw):
    ml = kw.get("map_location")
    if ml is not None and str(ml).startswith("cpu:"):
        kw["map_location"] = "cpu"
    return _orig_torch_load(*a, **kw)


torch.load = _torch_load

import rspo_trainer as MT  # noqa: E402  (the module object the entry script imports)
from transformers import TrainerCallback  # noqa: E402

CLS = MT.RSPOTrainer
_orig_init = CLS.__init__
_orig_gen = CLS._generate_and_score_completions
_orig_loss = CLS.compute_loss


class _DumpInit(TrainerCallback):
    done = False

    def on_step_begin(self, args, state, control, model=None, **kw):
        if DUMP and RANK == 0 and state.global_step == DUMP_STEP and not self.done:
            os.makedirs(DUMP, exist_ok=True)
            torch.save({n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad},
                       os.path.join(DUMP, "init_trainable.pt"))
            self.done = True


def _init(self, *a, **kw):
    kw["callbacks"] = list(kw.get("callbacks") or []) + [_DumpInit()]
    _orig_init(self, *a, **kw)
    TRAINER["t"] = self


def _gen(self, inputs):
    out = _orig_gen(self, inputs)
    qs = [x.get("question") or x["prompt"][-1]["content"] for x in inputs]
    _log({"ev": "gen", "global_step": self.state.global_step, "_step": self._step,
          "q": [hashlib.sha1(q.encode()).hexdigest()[:10] for q in qs],
          "adv": [round(float(v), 6) for v in out["advantages"]]})
    return out


def _loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
    rng = torch.get_rng_state()
    loss = _orig_loss(self, model, inputs, return_outputs, num_items_in_batch)
    gs, st = self.state.global_step, self._step
    _log({"ev": "loss", "global_step": gs, "_step": st, "itr": 0, "loss": float(loss.detach())})
    if DUMP and gs == DUMP_STEP:
        os.makedirs(DUMP, exist_ok=True)
        keep = {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in inputs.items()}
        torch.save({"_step": st, "global_step": gs, "rank": RANK, "rng": rng, "inputs": keep, "loss": loss.detach().clone()},
                   os.path.join(DUMP, f"loss_rank{RANK}_step{st}.pt"))
    return loss


CLS.__init__ = _init
CLS._generate_and_score_completions = _gen
CLS.compute_loss = _loss

import accelerate  # noqa: E402

_orig_clip = accelerate.Accelerator.clip_grad_norm_
_clip_calls = {"n": 0}


def _clip(self, parameters, max_norm, norm_type=2):
    if DUMP and _clip_calls["n"] == DUMP_STEP and RANK == 0:
        t = TRAINER["t"]
        torch.save({n: p.grad.detach().clone() for n, p in t.model.named_parameters() if p.requires_grad and p.grad is not None},
                   os.path.join(DUMP, "synced_grads_preclip.pt"))
    _clip_calls["n"] += 1
    return _orig_clip(self, parameters, max_norm, norm_type)


accelerate.Accelerator.clip_grad_norm_ = _clip

if __name__ == "__main__":
    sys.argv = [os.path.join(REPRO_ENTRY_DIR, "rspo_train.py")] + sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
