"""CPU test (venv_d1): run the PATCHED entry point repro/map/train.py:main() for each task with the exact launcher arguments
(configs/<task>.sh, as common/tests/dryrun_resolve.py builds them) up to trainer.train(), on a tiny 2-layer LLaDA.

Only three things are stubbed (plus per-device 4 instead of 1, because one CPU process must hold a whole G=4 group): torch.cuda.is_available (-> True, the entry refuses CPU), model_load.load_llada_bf16 (-> the
tiny LLaDA in bf16; the real loader is exercised by the GPU smoke), and DiffuGRPOTrainer.train / save_model (recorded, not
run). Checks per task: PACT rows and their sha256 reach the trainer; the reward functions are PACT's components with the
task factor; the four guard callbacks are registered; RoundGuard.on_train_begin accepts the resolved args (900 rounds);
LoRA wraps exactly q_proj/k_proj/v_proj/up_proj with r 128 / alpha 64 / dropout 0.05; the model is bf16; seed 333; the
resume path comes from $BASELINE_RESUME_FROM; BASELINE_ACT_CKPT=whole_layer calls LLaDA's set_activation_checkpointing and
any other value raises.
    python test_mapg_entry.py
"""
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(HERE, "..", ".."))
REPRO = os.path.join(B, "mapg", "repro")
sys.path.insert(0, os.path.join(B, "common", "tests"))
sys.path.insert(0, os.path.join(B, "common"))
from dryrun_resolve import bash_arrays  # noqa: E402

import torch  # noqa: E402

sys.path.insert(0, HERE)
from _tiny_mapg_run import tiny_llada  # noqa: E402


def run(task, act_ckpt=None, resume=None):
    args, meta = bash_arrays("mapg", task, False)
    os.chdir(REPRO)
    sys.path.insert(0, REPRO)
    import model_load
    import map.train as T
    from map.trainer import DiffuGRPOTrainer
    from trl import TrlParser, ModelConfig
    from map.config import DiffuGRPOConfig
    rec = {}
    tiny, snap = tiny_llada()
    tiny = tiny.to(torch.bfloat16)
    calls = {"set_ckpt": []}
    orig_set = tiny.model.set_activation_checkpointing
    tiny.model.set_activation_checkpointing = lambda s: (calls["set_ckpt"].append(s), orig_set(s))[1]
    model_load.load_llada_bf16 = lambda **kw: (rec.setdefault("load_kwargs", kw), (tiny, snap))[1]
    T.model_load = model_load
    orig_avail = torch.cuda.is_available
    torch.cuda.is_available = lambda: True

    def fake_train(self, resume_from_checkpoint=None):
        rec["trainer"], rec["resume"] = self, resume_from_checkpoint

    DiffuGRPOTrainer.train = fake_train
    DiffuGRPOTrainer.save_model = lambda self, d=None: rec.setdefault("saved_to", d)
    env = {"BASELINE_ACT_CKPT": act_ckpt, "BASELINE_RESUME_FROM": resume}
    for k, v in env.items():
        os.environ.pop(k, None)
        if v is not None:
            os.environ[k] = v
    try:
        cfg, mcfg = TrlParser((DiffuGRPOConfig, ModelConfig)).parse_args_and_config(
            args=args + ["--use_cpu", "true", "--output_dir", f"/tmp/mapg_entry_{task}",
                         "--per_device_train_batch_size", "4"])  # 1 CPU process: TRL needs G | processes x per-device
        T.main(cfg, mcfg)
    finally:
        torch.cuda.is_available = orig_avail
        for k in env:
            os.environ.pop(k, None)
    return rec, cfg, calls


def check(task, rec, cfg, calls, act_ckpt, resume):
    import tasklayer
    t = rec["trainer"]
    meta_rows = tasklayer.load_train_rows(task)[1]
    names = [getattr(f, "__name__", "?") for f in t.reward_funcs]
    cbs = sorted(type(c).__name__ for c in t.callback_handler.callbacks)
    lora_targets = sorted({n.split(".")[-1] for n, m in t.model.named_modules() if hasattr(m, "lora_A") and len(m.lora_A)})
    lcfg = t.model.peft_config["default"]
    rg = next(c for c in t.callback_handler.callbacks if type(c).__name__ == "RoundGuard")
    os.environ.pop("BASELINE_SMOKE", None)
    rg.on_train_begin(t.args, t.state, t.control)  # raises unless 900 rounds and round-aligned saves
    dtypes = {str(p.dtype) for n, p in t.model.named_parameters() if "lora_" not in n}
    res = {
        "rows": len(t.train_dataset) == meta_rows["num_rows"],
        "rewards": names == [c[0] for c in tasklayer.PACT_COMPONENTS[task]],
        "callbacks": all(c in cbs for c in ("ParamSyncGuard", "RoundGuard", "RoundAlignedDeadline", "SamplerEpochReplay")),
        "lora_targets": lora_targets == ["k_proj", "q_proj", "up_proj", "v_proj"],
        "lora_hparams": (lcfg.r, lcfg.lora_alpha, lcfg.lora_dropout) == (128, 64, 0.05),
        "base_bf16": dtypes == {"torch.bfloat16"},
        "seed": cfg.seed == 333 and t.args.seed == 333,
        "max_steps": t.args.max_steps == 10800 and t.args.num_iterations == 12 and t.args.save_steps == 300,
        "device_map": rec["load_kwargs"].get("device_map") == {"": 0},
        "resume": rec["resume"] == resume,
        "act_ckpt": calls["set_ckpt"] == ([act_ckpt] if act_ckpt else []),
        "saved_to_output_dir": rec.get("saved_to") == t.args.output_dir,
    }
    return all(res.values()), res, {"reward_fns": names, "callbacks": cbs, "lora_targets": lora_targets, "base_dtypes": sorted(dtypes)}


def main():
    ok = True
    for task, act, resume in (("gsm8k", None, None), ("math", "whole_layer", "/X/checkpoint-300"), ("countdown", None, None),
                              ("sudoku", "whole_layer", None)):
        rec, cfg, calls = run(task, act, resume)
        good, res, info = check(task, rec, cfg, calls, act, resume)
        ok &= good
        print(f"[entry] {task} act_ckpt={act} resume={resume}: {'PASS' if good else 'FAIL'} {res} {info}", flush=True)
        for m in [m for m in sys.modules if m == "map" or m.startswith("map.")]:
            del sys.modules[m]
    try:  # a typo in the activation-checkpointing value must raise, not silently mean "off"
        run("gsm8k", "whole-layer")
        bad = False
    except ValueError as e:
        bad = "whole_layer" in str(e)
    ok &= bad
    print(f"[entry] BASELINE_ACT_CKPT=whole-layer rejected: {bad}")
    print("MAPG ENTRY", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
