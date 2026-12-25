"""CPU dry run: resolve a baseline's full training configuration exactly as its entry script would, without a GPU.

  venv_d1:  python dryrun_resolve.py --method spg|wd1|dmpo --task gsm8k [--smoke]
  venv_dtm: python dryrun_resolve.py --method dtm --task gsm8k [--smoke]
Prints every resolved field (config dataclass after YAML + CLI, or composed Hydra config) plus the derived budget:
completions per round, prompts per round, rounds = max_steps / mu. Nothing is trained or loaded.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys

B = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def bash_arrays(method, task, smoke):
    snap = "/SNAPSHOT"
    cmd = f"""source {B}/{method}/configs/{task}.sh; RUN={method}-{task}; OUT=/OUT;
if [ {int(smoke)} = 1 ]; then EXTRA=(--max_steps $((2 * MU)) --save_steps "$MU"); else EXTRA=(); fi
if [ {method} = dmpo ]; then MODELARG=(--pretrained_model_path {snap}); else MODELARG=(--model_path {snap}); fi
if [ {method} = dtm ]; then printf '%s\\n' "${{HYDRA_OVERRIDES[@]}}"; echo "@@NODES=${{NNODES:-1}} GPUS_PER_NODE=${{NPROC_PER_NODE:-8}} CONFIG_NAME=$CONFIG_NAME OFFICIAL_GPUS=$OFFICIAL_GPUS";
else ARGS=("${{OFFICIAL_ARGS[@]}}" "${{MODELARG[@]}}" --run_name "$RUN" --output_dir "$OUT" "${{REPRO_ARGS[@]}}" "${{EXTRA[@]}}");
printf '%s\\n' "${{ARGS[@]}}"; echo "@@NODES=$NODES MU=$MU ROUNDS=$ROUNDS OFFICIAL_GPUS=$OFFICIAL_GPUS WORKDIR=${{WORKDIR:-.}} ENTRY=$ENTRY ACCEL=$ACCEL_CONFIG"; fi"""
    out = subprocess.check_output(["bash", "-c", cmd]).decode().splitlines()
    meta = dict(kv.split("=", 1) for kv in out[-1][2:].split())
    return out[:-1], meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["spg", "wd1", "dmpo", "dtm"])
    ap.add_argument("--task", default="gsm8k")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    args, meta = bash_arrays(a.method, a.task, a.smoke)
    repro = os.path.join(B, a.method, "repro")

    if a.method == "dtm":
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        with initialize_config_dir(config_dir=os.path.join(repro, "configs"), version_base=None):
            cfg = compose(config_name=meta["CONFIG_NAME"], overrides=args)
        d = OmegaConf.to_container(cfg, resolve=False)
        ws = int(cfg.world_size)
        tm = cfg.tm
        derived = {
            "world_size": ws, "nodes_x_devices": int(cfg.nodes) * int(cfg.devices),
            "per_gpu_batch": tm.num_batch_prompts * tm.grad_accum_steps,
            "global_batch": tm.num_batch_prompts * tm.grad_accum_steps * ws,
            "buffer_build_rollouts_global": tm.num_buffer_prompts * tm.num_completions_per_prompt * ws,
            "refresh_rollouts_global": tm.num_buffer_refresh * tm.num_completions_per_prompt * ws,
            "refresh_events_per_phase": 1 + (tm.steps_per_h // tm.buffer_refresh_steps - 1),
            "phases_to_a_end": tm.a_end / tm.h,
        }
        print(json.dumps({"method": "dtm", "task": a.task, "resolved": d, "derived": derived}, indent=1))
        return

    os.chdir(os.path.join(repro, meta["WORKDIR"]))
    sys.argv = ["x"] + args
    from trl import TrlParser, ModelConfig
    if a.method == "spg":
        sys.path.insert(0, os.path.join(repro, "spg"))
        from diffu_grpo_config import DiffuGRPOConfig as Cfg
    elif a.method == "wd1":
        sys.path.insert(0, repro)
        from wd1.trainers.diffu_grpo_config import DiffuGRPOConfig as Cfg
    else:
        sys.path.insert(0, os.path.join(repro, "DMPO"))
        from DMPO_config import DMPOConfig as Cfg
    cfg, mcfg = TrlParser((Cfg, ModelConfig)).parse_args_and_config()
    nproc = int(meta["OFFICIAL_GPUS"])  # the launcher enforces nproc == OFFICIAL_GPUS (config geometry removed)
    mu = int(meta["MU"])
    completions_per_round = cfg.per_device_train_batch_size * nproc * cfg.gradient_accumulation_steps
    derived = {
        "nproc": nproc, "official_gpus": int(meta["OFFICIAL_GPUS"]), "mu_config": mu, "num_iterations_resolved": cfg.num_iterations,
        "completions_per_round": completions_per_round, "prompts_per_round": completions_per_round / cfg.num_generations,
        "rounds": cfg.max_steps / cfg.num_iterations, "save_every_rounds": cfg.save_steps / cfg.num_iterations,
        "per_device_x_nproc_divisible_by_G": (cfg.per_device_train_batch_size * nproc) % cfg.num_generations == 0,
    }
    keys = sorted(k for k in vars(cfg) if not k.startswith("_"))
    resolved = {k: getattr(cfg, k) for k in keys}
    resolved = {k: (v if isinstance(v, (int, float, str, bool, type(None), list, dict)) else str(v)) for k, v in resolved.items()}
    print(json.dumps({"method": a.method, "task": a.task, "smoke": a.smoke, "cli": args, "derived": derived,
                      "model_config": {k: str(v) for k, v in vars(mcfg).items()}, "resolved": resolved}, indent=1, default=str))


if __name__ == "__main__":
    main()
