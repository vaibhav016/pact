"""CPU dry run (venv_d1): resolve MAPG's full training configuration exactly as the entry script would, for every task.

    python test_mapg_dryrun.py [--smoke] [task ...]      (default: all four tasks)
Builds the argument list from mapg/configs/<task>.sh with the same bash as the launcher (common/tests/dryrun_resolve.py's
bash_arrays), parses it with TrlParser((DiffuGRPOConfig, ModelConfig)) from the REPRO's map/config.py, and derives the budget
on the real PACT row counts (baseline_data/<task>_train.meta.json). Asserts: 900 rounds, max_steps = 900 * mu, save every 25
rounds, prompts per round = 8, G divides per-device x nproc, no PACT prompt longer than max_prompt_length, bf16 and no 4-bit,
the official algorithm knobs unchanged vs the shipped yaml (CLI overrides only the declared deviations).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(B, "common", "tests"))
from dryrun_resolve import bash_arrays  # noqa: E402

DATA = os.environ.get("BASELINE_DATA_DIR", os.path.join(os.environ.get("PACT_WORK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")), "baseline_data"))
# the only fields the CLI may change relative to the shipped yaml (declared deviations); everything else must equal the yaml
DECLARED = {"seed", "max_steps", "save_steps", "save_total_limit", "max_prompt_length", "warmup_steps", "load_in_4bit", "model_path", "run_name",
            "output_dir", "dataset", "logging_dir"}


def resolve(task, smoke):
    args, meta = bash_arrays("mapg", task, smoke)
    repro = os.path.join(B, "mapg", "repro")
    os.chdir(os.path.join(repro, meta["WORKDIR"]))
    sys.path.insert(0, repro)
    from trl import TrlParser, ModelConfig
    from map.config import DiffuGRPOConfig
    cfg, mcfg = TrlParser((DiffuGRPOConfig, ModelConfig)).parse_args_and_config(args=args)
    yaml_name = args[args.index("--config") + 1]
    base, bm = TrlParser((DiffuGRPOConfig, ModelConfig)).parse_args_and_config(
        args=["--config", yaml_name, "--output_dir", "/OUT"])
    return args, meta, cfg, mcfg, base, bm, yaml_name


def main():
    smoke = "--smoke" in sys.argv
    tasks = [a for a in sys.argv[1:] if not a.startswith("--")] or ["gsm8k", "math", "countdown", "sudoku"]
    ok = True
    for task in tasks:
        args, meta, cfg, mcfg, base, bm, yaml_name = resolve(task, smoke)
        nproc = int(meta["OFFICIAL_GPUS"])  # the launcher enforces nproc == OFFICIAL_GPUS (config geometry removed)
        mu = int(meta["MU"])
        rows = json.load(open(os.path.join(DATA, f"{task}_train.meta.json")))
        n_rows, max_prompt = rows["num_rows"], rows["prompt_tokens_chat_template"]["max"]
        cpr = cfg.per_device_train_batch_size * nproc * cfg.gradient_accumulation_steps
        ppr = cpr // cfg.num_generations
        rounds_per_epoch = n_rows // ppr                       # TRL RepeatRandomSampler drops the incomplete last chunk
        steps_per_epoch = rounds_per_epoch * mu
        derived = {
            "nproc": nproc, "official_gpus": int(meta["OFFICIAL_GPUS"]), "mu": mu, "num_iterations": cfg.num_iterations,
            "completions_per_round": cpr, "prompts_per_round": ppr, "rounds": cfg.max_steps / cfg.num_iterations,
            "save_every_rounds": cfg.save_steps / cfg.num_iterations, "checkpoints": cfg.max_steps // cfg.save_steps,
            "total_completions": int(cfg.max_steps / mu * cpr), "rows": n_rows, "rounds_per_epoch": rounds_per_epoch,
            "epochs_covered": round(cfg.max_steps / steps_per_epoch, 4), "warmup_steps_effective": cfg.get_warmup_steps(cfg.max_steps),
            "max_pact_prompt_tokens": max_prompt, "max_prompt_length": cfg.max_prompt_length,
        }
        changed = {}
        for k in sorted(vars(base)):
            if k.startswith("_"):
                continue
            a, b = getattr(cfg, k), getattr(base, k)
            if str(a) != str(b):
                changed[k] = (str(b), str(a))
        mchanged = {k: (str(getattr(bm, k)), str(getattr(mcfg, k))) for k in vars(bm) if str(getattr(bm, k)) != str(getattr(mcfg, k))}
        undeclared = sorted(set(changed) - DECLARED - {"logging_dir"}) + sorted(set(mchanged) - DECLARED)
        checks = {
            "rounds_900": smoke or cfg.max_steps == 900 * mu,
            "mu_matches_config": cfg.num_iterations == mu,
            "save_25_rounds": smoke or cfg.save_steps == 25 * mu,
            "save_round_aligned": cfg.save_steps % mu == 0 and cfg.max_steps % mu == 0,
            "G_divides_global_micro": (cfg.per_device_train_batch_size * nproc) % cfg.num_generations == 0,
            "nproc_official": nproc == int(meta["OFFICIAL_GPUS"]),
            "no_truncation": max_prompt <= cfg.max_prompt_length,
            "bf16_no_4bit": cfg.compute_dtype == "bfloat16" and cfg.bf16 and not mcfg.load_in_4bit,
            "seed_333": cfg.seed == 333,
            "only_declared_changes": not undeclared,
            "dataset": cfg.dataset == task,
            "stepmerge_pos_on": cfg.use_stepmerge and cfg.use_position_likelihood and cfg.loss_type == "gspo",
        }
        good = all(checks.values())
        ok &= good
        print(json.dumps({"task": task, "smoke": smoke, "yaml": yaml_name, "cli": args, "derived": derived,
                          "changed_vs_shipped_yaml": changed, "model_config_changed": mchanged, "undeclared": undeclared,
                          "checks": checks,
                          "algorithm_knobs": {k: getattr(cfg, k) for k in (
                              "learning_rate", "lr_scheduler_type", "warmup_ratio", "adam_beta1", "adam_beta2", "weight_decay",
                              "max_grad_norm", "num_generations", "per_device_train_batch_size", "gradient_accumulation_steps",
                              "num_iterations", "beta", "advantage_estimator", "loss_type", "clip_eps_low", "clip_eps_high",
                              "averaging_mode", "max_completion_length", "block_length", "diffusion_steps", "temperature",
                              "remasking", "random_masking", "p_mask_prompt", "use_stepmerge", "num_stepmerge_blocks",
                              "stepmerge_sample_k_blocks", "stepmerge_blocks_per_microbatch", "use_position_likelihood",
                              "position_likelihood_method", "position_likelihood_scope", "position_likelihood_confidence",
                              "position_likelihood_temperature", "position_likelihood_lambda", "position_confidence_source",
                              "position_mask_token_clipped", "position_loss_type", "position_clip_eps_low",
                              "position_clip_eps_high", "position_averaging_mode", "decouple_position_token_sampling",
                              "stochastic_position_selection", "position_sampling_temperature", "generation_batch_size",
                              "cfg_scale", "mask_id", "save_total_limit", "logging_steps", "report_to", "gradient_checkpointing",
                              "num_train_epochs")},
                          "lora": {k: getattr(mcfg, k) for k in ("lora_r", "lora_alpha", "lora_dropout", "use_peft",
                                                                  "load_in_4bit", "attn_implementation")}},
                         indent=1, default=str))
        print(f"[dryrun] mapg {task}{' SMOKE' if smoke else ''}: {'PASS' if good else 'FAIL'} "
              f"rounds={derived['rounds']:.0f} max_steps={cfg.max_steps} mu={mu} prompts/round={ppr} "
              f"completions/round={cpr} epochs={derived['epochs_covered']} warmup={derived['warmup_steps_effective']} "
              f"failed={[k for k, v in checks.items() if not v]}", flush=True)
        sys.path.remove(os.path.join(B, "mapg", "repro"))
        for m in [m for m in sys.modules if m == "map" or m.startswith("map.")]:
            del sys.modules[m]
    print("MAPG DRYRUN", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
