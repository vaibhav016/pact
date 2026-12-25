"""CPU dry run of the DTM budget, per task: resolve the full-run configuration exactly as run_dtm_full_fir.sbatch passes it
(Hydra compose of repro/configs/<CONFIG_NAME> + HYDRA_OVERRIDES of dtm/configs/<task>.sh + the launcher's max_steps_cap /
ckpt_freq), then replay DTM's schedule counter by counter as upstream code executes it:
  training_step (lightning_module.py:412-427): at (gs - start) % steps_per_h == 0 -> a += h, h clipped so a never passes
      a_end, should_stop when a >= a_end;
  on_train_batch_end (:503-515): phase boundary -> rebuild flag (full build at the next on_train_batch_start, :237-240), else
      every buffer_refresh_steps -> refresh num_buffer_refresh prompts;
  Lightning stops at max_steps (= max_steps_cap) or at should_stop; a flagged rebuild after the last step never runs.
Prints, per task: optimizer steps, phases, final a, buffer builds / refreshes (= "buffer events"), completions generated,
distinct prompt draws and passes over the PACT rows, sample-gradients, eval checkpoints, and the same quantities for PACT's
900 rounds. `--tiny` replays the CPU e2e test's tiny schedule (expected: 3 builds, 5 refreshes in 14 steps).

  venv_dtm:  python dryrun_budget_dtm.py [--json out.json]
"""
import argparse
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
DTM = os.path.dirname(HERE)
B = os.path.dirname(DTM)
DATA = os.environ.get("BASELINE_DATA_DIR", os.path.join(os.environ.get("PACT_WORK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")), "baseline_data"))
PACT = {"rounds": 900, "completions_per_round": 128, "prompts_per_round": 16, "optimizer_steps": 7200, "gpus": 16}


def task_cfg(task):
    out = subprocess.check_output(["bash", "-c", f"""source {B}/dtm/configs/{task}.sh;
printf '%s\\n' "${{HYDRA_OVERRIDES[@]}}"; echo "@@ $CONFIG_NAME $MAX_STEPS $CKPT_FREQ ${{NNODES:-1}} ${{NPROC_PER_NODE:-8}} $OFFICIAL_GPUS" """]).decode()
    lines = out.strip().splitlines()
    name, max_steps, ckpt_freq, nodes, gpn, official = lines[-1].split()[1:]
    ovr = lines[:-1] + [f"++max_steps_cap={max_steps}", f"ckpt_freq={ckpt_freq}", "checkpoint_dir=/OUT/ckpts"]
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=os.path.join(DTM, "repro", "configs"), version_base=None):
        cfg = compose(config_name=name, overrides=ovr)
    return cfg, {"config": name, "overrides": ovr, "nodes": int(nodes), "gpus_per_node": int(gpn), "official_gpus": int(official)}


def replay(P, R, h, a_end, cap):
    a, gs, builds, refreshes, rebuild, ev = 0.0, 0, 1, 0, False, []
    phases = 0
    while True:
        if rebuild:
            builds, rebuild = builds + 1, False
        gs += 1
        stop = False
        if gs % P == 0:
            a += h
            phases += 1
            if a + h > a_end:
                h = a_end - a
            stop = a >= a_end
        if gs % P == 0:
            rebuild = True
        elif gs % R == 0:
            refreshes += 1
        if stop or (cap > 0 and gs >= cap):
            return {"optimizer_steps": gs, "phases_completed": phases, "final_a": a, "builds": builds, "refreshes": refreshes,
                    "buffer_events": builds + refreshes, "ended_by": "a_end" if stop else "max_steps_cap"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    if a.tiny:
        r = replay(6, 2, 1.0, 100.0, 14)
        print("tiny e2e schedule:", r)
        assert (r["builds"], r["refreshes"]) == (3, 5), r
        return
    res = {}
    for task in ("gsm8k", "math", "countdown", "sudoku"):
        cfg, meta = task_cfg(task)
        t = cfg.tm
        ws = int(cfg.world_size)
        assert ws == meta["nodes"] * meta["gpus_per_node"] == meta["official_gpus"] == 8, (task, ws, meta)
        r = replay(int(t.steps_per_h), int(t.buffer_refresh_steps), float(t.h), float(t.a_end), int(cfg.max_steps_cap))
        full = replay(int(t.steps_per_h), int(t.buffer_refresh_steps), float(t.h), float(t.a_end), -1)
        rows = json.load(open(os.path.join(DATA, f"{cfg.get('train_rows') or task}_train.meta.json")))["num_rows"]
        cpp = int(t.num_completions_per_prompt)
        prompts = ws * (r["builds"] * int(t.num_buffer_prompts) + r["refreshes"] * int(t.num_buffer_refresh))
        per_gpu_batch = int(t.num_batch_prompts) * int(t.grad_accum_steps)
        res[task] = {
            "config": meta["config"], "seed": int(cfg.seed), "max_prompt_length": int(cfg.max_prompt_length),
            "max_rwd": float(cfg.max_rwd), "lr": float(cfg.learning_rate), "lr_min": float(cfg.lr_min),
            "clip": float(cfg.max_grad_norm), "temperature": float(cfg.sampling_temperature), "h": float(t.h),
            "steps_per_h": int(t.steps_per_h), "buffer": f"{t.num_buffer_prompts}x{cpp}",
            "refresh": f"{t.num_buffer_refresh} every {t.buffer_refresh_steps}", "per_gpu_batch": per_gpu_batch,
            "micro_x_accum": f"{t.num_batch_prompts}x{t.grad_accum_steps}", "ema": bool(t.use_ema),
            "max_steps_cap": int(cfg.max_steps_cap), "ckpt_freq": int(cfg.ckpt_freq), **r,
            "completions": prompts * cpp, "prompt_draws": prompts, "passes_over_rows": round(prompts / rows, 2), "rows": rows,
            "sample_gradients": r["optimizer_steps"] * per_gpu_batch * ws,
            "eval_checkpoints": r["optimizer_steps"] // int(cfg.ckpt_freq),
            "completions_vs_pact": round(prompts * cpp / (PACT["rounds"] * PACT["completions_per_round"]), 2),
            "official_full_schedule_steps": full["optimizer_steps"], "fraction_of_official_anneal": round(r["final_a"] / float(t.a_end), 3),
            "rounds_if_round_is_buffer_event": r["buffer_events"],
            "steps_for_900_buffer_events": None,
        }
        # steps needed for 900 buffer events under this schedule (capped by the official end)
        P, R = int(t.steps_per_h), int(t.buffer_refresh_steps)
        ev_per_phase = 1 + (P // R - 1 if P % R == 0 else P // R)
        res[task]["steps_for_900_buffer_events"] = min(int(900 / ev_per_phase * P), full["optimizer_steps"])
        print(json.dumps({task: res[task]}), flush=True)
    print("PACT reference:", json.dumps(PACT))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
