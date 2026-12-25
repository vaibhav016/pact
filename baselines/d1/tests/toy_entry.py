"""CPU/gloo test driver: runs the REAL repro entry script (repro/diffu-grpo/diffu_grpo_train.py, unmodified) under torchrun
with a tiny LLaDA (tests/toy_llada.py) in place of the 8B checkpoint. Test-only changes, all made here by monkeypatching
before the entry runs (nothing under repro/ is touched):
  * model_load.load_llada_bf16 -> (tiny fp32 LLaDA built from the pinned modeling_llada.py, pinned snapshot path);
  * tasklayer.load_train_rows -> the D1T_ROWS SHORTEST rows of the real PACT task file (memory: the vocab is 126,464);
  * observation hooks (no effect on the update):
      D1T_LOG=<prefix>   per-rank JSONL: every generation (global_step, _step, prompt hashes, rewards, advantages) and every
                         compute_loss (global_step, _step, iteration index, loss);
      D1T_DUMP=<dir>     inputs of every compute_loss call of optimizer step D1T_DUMP_STEP (default 1: the second update of
                         round 1, when the LoRA B matrices are no longer zero), the trainable weights at the start of that
                         step, and the rank-0 synchronized gradients before clipping (Accelerator.clip_grad_norm_);
  * D1T_REWARD_JITTER=1: adds 0.01 * (sha1(completion) % 7) to the first reward component, so that the tiny random model's
    groups (all-zero real rewards) still get nonzero advantages and the gradient test is not vacuous;
  * torch.load(map_location="cpu:<i>") -> "cpu": transformers 4.49 maps optimizer.pt to args.device, which is "cpu:0"
    under CPU DDP and which torch cannot restore (GPU runs map to cuda:<i>, unaffected).
  torchrun --nproc_per_node 2 toy_entry.py <the launcher's args + test overrides>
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
LOG = os.environ.get("D1T_LOG")
DUMP = os.environ.get("D1T_DUMP")
DUMP_STEP = int(os.environ.get("D1T_DUMP_STEP", "1"))
TRAINER = {}


def _log(rec):
    if LOG:
        with open(f"{LOG}.rank{RANK}.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")


model_load.load_llada_bf16 = lambda **kw: tiny_llada(seed=int(os.environ.get("D1T_MODEL_SEED", "0")))
_orig_rows = tasklayer.load_train_rows


def _short_rows(task):
    ds, meta = _orig_rows(task)
    k = int(os.environ.get("D1T_ROWS", "8"))
    tok = model_load.load_tokenizer()
    lens = [len(tok.apply_chat_template(p, add_generation_prompt=True)) for p in ds["prompt"]]
    idx = sorted(range(len(lens)), key=lambda i: (lens[i], i))[:k]
    idx.sort()  # keep PACT's row order among the chosen rows
    meta = dict(meta, test_subset=f"{k} shortest rows ({min(lens[i] for i in idx)}-{max(lens[i] for i in idx)} tokens)")
    if RANK == 0:
        print(f"[toy] rows: {meta['test_subset']}", flush=True)
    return ds.select(idx), meta


tasklayer.load_train_rows = _short_rows

if os.environ.get("D1T_REWARD_JITTER") == "1":
    _orig_rf = tasklayer.reward_functions

    def _jitter_rf(task, family, none_to_nan=False):
        fns, factor = _orig_rf(task, family, none_to_nan)
        first = fns[0]

        def jittered(prompts=None, completions=None, **kw):
            out = first(prompts=prompts, completions=completions, **kw)
            txt = [tasklayer._text(c) for c in completions]
            return [None if v is None else v + 0.01 * (int(hashlib.sha1(t.encode()).hexdigest(), 16) % 7) for v, t in zip(out, txt)]
        jittered.__name__ = first.__name__
        return [jittered] + fns[1:], factor
    tasklayer.reward_functions = _jitter_rf

_orig_torch_load = torch.load


def _torch_load(*a, **kw):
    ml = kw.get("map_location")
    if ml is not None and str(ml).startswith("cpu:"):
        kw["map_location"] = "cpu"
    return _orig_torch_load(*a, **kw)


torch.load = _torch_load

import diffu_grpo_trainer as DGT  # noqa: E402  (the module object the entry script imports)
from transformers import TrainerCallback  # noqa: E402

_orig_init = DGT.DiffuGRPOTrainer.__init__
_orig_gen = DGT.DiffuGRPOTrainer._generate_and_score_completions
_orig_loss = DGT.DiffuGRPOTrainer.compute_loss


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
          "adv": [round(float(v), 6) for v in out["advantages"]], "mask_seeds": [int(s) for s in out["mask_seeds"]]})
    return out


def _loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
    loss = _orig_loss(self, model, inputs, return_outputs, num_items_in_batch)
    gs, st = self.state.global_step, self._step
    _log({"ev": "loss", "global_step": gs, "_step": st, "itr": st % self.args.num_iterations, "loss": float(loss.detach())})
    if DUMP and gs == DUMP_STEP:
        os.makedirs(DUMP, exist_ok=True)
        keep = {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in inputs.items()}
        torch.save({"_step": st, "inputs": keep, "loss": loss.detach().clone()},
                   os.path.join(DUMP, f"loss_rank{RANK}_step{st}.pt"))
    return loss


DGT.DiffuGRPOTrainer.__init__ = _init
DGT.DiffuGRPOTrainer._generate_and_score_completions = _gen
DGT.DiffuGRPOTrainer.compute_loss = _loss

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
    sys.argv = [os.path.join(REPRO_ENTRY_DIR, "diffu_grpo_train.py")] + sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
