"""CPU dry run for RSPO (venv_d1): resolve the full training configuration exactly as diffu-grpo/rspo_train.py would
(TrlParser over RSPOConfig + ModelConfig, d1's train.yaml + the CLI the launcher assembles), without a GPU, and derive the
budget on the REAL row counts.   python dryrun_resolve_rspo.py --task gsm8k|math|countdown|sudoku [--smoke]
Adapted from baselines/d1/tests/dryrun_resolve_d1.py (read-only there). Exits 1 unless rounds = 900, max_steps = 900*mu,
save_steps = 25*mu, num_iterations = MU = 1 (smoke: 2 rounds, a checkpoint every round)."""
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

METHOD = "rspo"
DATA_DIR = os.environ.get("BASELINE_DATA_DIR", os.path.join(os.environ.get("PACT_WORK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")), "baseline_data"))


def hf_steps_per_epoch(rows, pd, nproc, acc, mini_repeat, mu):
    """len(train_dataloader) // accum as transformers 4.49 computes it, with accelerate's BatchSamplerShard and the truthful
    RepeatRandomSampler.__len__ installed by SamplerEpochReplay."""
    from torch.utils.data import DataLoader
    from accelerate.data_loader import prepare_data_loader
    from trl.trainer.grpo_trainer import RepeatRandomSampler
    import callbacks_hf
    orig = RepeatRandomSampler.__len__
    RepeatRandomSampler.__len__ = callbacks_hf._truthful_repeat_sampler_len
    try:
        ds = list(range(rows))
        s = RepeatRandomSampler(ds, mini_repeat_count=mini_repeat, batch_size=pd * nproc * acc // mini_repeat, repeat_count=mu, seed=0)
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
    args, meta = bash_arrays(METHOD, a.task, a.smoke)
    repro = os.path.join(B, METHOD, "repro")
    os.chdir(os.path.join(repro, meta["WORKDIR"]))
    sys.argv = ["x"] + args
    sys.path.insert(0, os.path.join(repro, "diffu-grpo"))
    from trl import TrlParser, ModelConfig
    from rspo_config import RSPOConfig
    cfg, mcfg = TrlParser((RSPOConfig, ModelConfig)).parse_args_and_config()

    nproc, mu = int(meta["OFFICIAL_GPUS"]), int(meta["MU"])  # the launcher enforces nproc == OFFICIAL_GPUS (config geometry removed)
    pd, acc, g = cfg.per_device_train_batch_size, cfg.gradient_accumulation_steps, cfg.num_generations
    mini = g if METHOD == "rspo" else 1          # DAM's sampler: one distinct prompt per rank micro-batch
    cpr = pd * nproc * acc                        # rollouts per round
    ppr = cpr // mini
    rows = json.load(open(os.path.join(DATA_DIR, f"{a.task}_train.meta.json")))["num_rows"]
    rounds_per_epoch = rows // ppr
    rounds = cfg.max_steps / cfg.num_iterations
    len_dl, spe_hf = hf_steps_per_epoch(rows, pd, nproc, acc, mini, mu)
    derived = {
        "nproc": nproc, "official_gpus": int(meta["OFFICIAL_GPUS"]), "mu_config": mu, "num_iterations_resolved": cfg.num_iterations,
        "rollouts_per_round": cpr, "prompts_per_round": ppr, "rows": rows, "rounds_per_epoch": rounds_per_epoch,
        "rounds": rounds, "max_steps": cfg.max_steps, "save_every_rounds": cfg.save_steps / cfg.num_iterations,
        "epochs_touched": math.ceil(rounds / rounds_per_epoch), "epoch_boundaries_at_round": [rounds_per_epoch * k for k in range(1, math.ceil(rounds / rounds_per_epoch))],
        "hf_steps_per_epoch_with_truthful_len": spe_hf, "per_device_x_nproc_divisible_by_G": (pd * nproc) % g == 0,
        "effective_warmup_steps": cfg.get_warmup_steps(cfg.max_steps), "lr_scheduler_type": str(cfg.lr_scheduler_type),
        "rollout_temperature": cfg.temperature, "max_prompt_length": cfg.max_prompt_length, "beta": cfg.beta,
    }
    if METHOD == "rspo":
        derived.update({"per_device_multiple_of_G": pd % g == 0, "lambda": cfg.rspo_lambda, "K": cfg.rspo_K,
                        "completions_per_step_paper": 256 if a.task == "math" else 96})
    else:
        derived.update({"K_continuations_per_state": cfg.dam_K, "continuations_per_round": cpr * cfg.dam_K,
                        "cont_temperature": cfg.dam_cont_temperature, "rate_weight": cfg.dam_rate_weight,
                        "use_all_k": cfg.dam_use_all_k, "first_jump_one_token": cfg.dam_first_jump_one_token})
    keys = sorted(k for k in vars(cfg) if not k.startswith("_"))
    resolved = {k: getattr(cfg, k) for k in keys}
    resolved = {k: (v if isinstance(v, (int, float, str, bool, type(None), list, dict)) else str(v)) for k, v in resolved.items()}
    print(json.dumps({"method": METHOD, "task": a.task, "smoke": a.smoke, "cli": args, "derived": derived,
                      "model_config": {k: str(v) for k, v in vars(mcfg).items()}, "resolved": resolved}, indent=1, default=str))
    ok = cfg.num_iterations == mu == 1 and cfg.save_steps == (mu if a.smoke else 25 * mu)
    ok &= cfg.max_steps == (2 * mu if a.smoke else 900 * mu)
    ok &= cfg.beta == 0.0 and (pd * nproc) % g == 0
    ok &= (pd % g == 0) if METHOD == "rspo" else (pd == 1)
    print("DRYRUN", METHOD, a.task, "PASS" if ok else "FAIL", f"rounds={rounds} max_steps={cfg.max_steps} mu={cfg.num_iterations}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
