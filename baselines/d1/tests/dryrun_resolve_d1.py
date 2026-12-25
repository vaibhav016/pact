"""CPU dry run for d1 (venv_d1): resolve the full training configuration exactly as diffu-grpo/diffu_grpo_train.py would
(TrlParser over DiffuGRPOConfig + ModelConfig, train.yaml + CLI), without a GPU, and derive the budget on the REAL row counts.

  python dryrun_resolve_d1.py --task gsm8k|math|countdown|sudoku [--smoke]

Reuses baselines/common/tests/dryrun_resolve.py:bash_arrays (the launcher's own argument assembly). Adds, beyond the common
script (whose --method choices predate d1):
  * rows (meta file), prompts/round, rounds/epoch, epochs touched by 900 rounds, true optimizer steps per epoch;
  * HF's effective warmup for this run (args.get_warmup_steps(max_steps));
  * the OFFICIAL warmup (10 epochs over the official training-set size, HF/accelerate arithmetic with TRL's own __len__),
    which is what GSM8K's --warmup_steps pins.
Exits 1 if rounds != 900 (full run), max_steps != 900*mu, save_steps != 25*mu, or num_iterations != MU.
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(B, "common", "tests"))
sys.path.insert(0, os.path.join(B, "common"))
from dryrun_resolve import bash_arrays  # noqa: E402

DATA_DIR = os.environ.get("BASELINE_DATA_DIR", os.path.join(os.environ.get("PACT_WORK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")), "baseline_data"))
# Official training-set sizes after d1's own loader (data_utils.py) and the "last 500" hold-out (diffu_grpo_train.py:67-70)
OFFICIAL_ROWS = {"gsm8k": 7473}


def hf_steps_per_epoch(rows, pd, nproc, acc, g, mu, truthful):
    """len(train_dataloader) // accum as transformers 4.49 computes it, with accelerate 1.4's real BatchSamplerShard."""
    from torch.utils.data import DataLoader
    from accelerate.data_loader import prepare_data_loader
    from trl.trainer.grpo_trainer import RepeatRandomSampler
    orig = RepeatRandomSampler.__len__
    if truthful:
        import callbacks_hf
        RepeatRandomSampler.__len__ = callbacks_hf._truthful_repeat_sampler_len
    try:
        ds = list(range(rows))
        s = RepeatRandomSampler(ds, mini_repeat_count=g, batch_size=pd * nproc * acc // g, repeat_count=mu, seed=0)
        dl = prepare_data_loader(DataLoader(ds, batch_size=pd, sampler=s, collate_fn=list), num_processes=nproc,
                                 process_index=0, put_on_device=False, even_batches=True)
        return len(dl), len(dl) // acc
    finally:
        RepeatRandomSampler.__len__ = orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="gsm8k")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    args, meta = bash_arrays("d1", a.task, a.smoke)
    repro = os.path.join(B, "d1", "repro")
    os.chdir(os.path.join(repro, meta["WORKDIR"]))
    sys.argv = ["x"] + args
    sys.path.insert(0, os.path.join(repro, "diffu-grpo"))
    from trl import TrlParser, ModelConfig
    from diffu_grpo_config import DiffuGRPOConfig
    cfg, mcfg = TrlParser((DiffuGRPOConfig, ModelConfig)).parse_args_and_config()

    nproc, mu = int(meta["OFFICIAL_GPUS"]), int(meta["MU"])  # the launcher enforces nproc == OFFICIAL_GPUS (config geometry removed)
    pd, acc, g = cfg.per_device_train_batch_size, cfg.gradient_accumulation_steps, cfg.num_generations
    cpr = pd * nproc * acc
    ppr = cpr // g
    rows = json.load(open(os.path.join(DATA_DIR, f"{a.task}_train.meta.json")))["num_rows"]
    rounds_per_epoch = rows // ppr
    rounds = cfg.max_steps / cfg.num_iterations
    len_dl, spe_hf = hf_steps_per_epoch(rows, pd, nproc, acc, g, mu, truthful=True)
    derived = {
        "nproc": nproc, "official_gpus": int(meta["OFFICIAL_GPUS"]), "mu_config": mu, "num_iterations_resolved": cfg.num_iterations,
        "completions_per_round": cpr, "prompts_per_round": ppr, "rows": rows, "rounds_per_epoch": rounds_per_epoch,
        "rounds": rounds, "max_steps": cfg.max_steps, "save_every_rounds": cfg.save_steps / cfg.num_iterations,
        "epochs_touched": math.ceil(rounds / rounds_per_epoch), "true_steps_per_epoch": rounds_per_epoch * mu,
        "hf_steps_per_epoch_with_truthful_len": spe_hf, "per_device_x_nproc_divisible_by_G": (pd * nproc) % g == 0,
        "per_device_equals_G (one prompt per micro-batch, no prompt padding)": pd == g,
        "effective_warmup_steps": cfg.get_warmup_steps(cfg.max_steps),
        "rollout_temperature": cfg.temperature, "max_prompt_length": cfg.max_prompt_length,
    }
    if a.task in OFFICIAL_ROWS:
        ldl, spe = hf_steps_per_epoch(OFFICIAL_ROWS[a.task], pd, nproc, acc, g, mu, truthful=False)
        total = int(cfg.num_train_epochs) * spe
        derived["official_warmup"] = {"official_rows": OFFICIAL_ROWS[a.task], "len_dataloader_per_rank": ldl,
                                      "update_steps_per_epoch": spe, "epochs": cfg.num_train_epochs, "total_steps": total,
                                      "warmup_ratio": cfg.warmup_ratio, "warmup_steps": math.ceil(total * cfg.warmup_ratio)}
    keys = sorted(k for k in vars(cfg) if not k.startswith("_"))
    resolved = {k: getattr(cfg, k) for k in keys}
    resolved = {k: (v if isinstance(v, (int, float, str, bool, type(None), list, dict)) else str(v)) for k, v in resolved.items()}
    print(json.dumps({"method": "d1", "task": a.task, "smoke": a.smoke, "cli": args, "derived": derived,
                      "model_config": {k: str(v) for k, v in vars(mcfg).items()}, "resolved": resolved}, indent=1, default=str))
    ok = cfg.num_iterations == mu and cfg.save_steps == (mu if a.smoke else 25 * mu)
    ok &= cfg.max_steps == (2 * mu if a.smoke else 900 * mu)
    print("DRYRUN", a.task, "PASS" if ok else "FAIL", f"rounds={rounds} max_steps={cfg.max_steps} mu={cfg.num_iterations}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
