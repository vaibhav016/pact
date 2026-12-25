# wd1 — MATH run definition (sourced by baselines/run_baseline.sh).
# OFFICIAL_ARGS reproduce, flag for flag, run/wll_NP_math.sh @1a2e254f (accelerate launch --config_file wd1/accelerate.yaml --num_processes 4 wd1/run_train.py --config wd1/train.yaml ...).
# --model_path/--run_name/--output_dir are set by the launcher. REPRO_ARGS are the declared deviations (DEVIATIONS.md).
# Warmup: NOT pinned (user 2026-09-14): the official warmup_ratio 0.0001 applies to this run's own max_steps.
METHOD=wd1
TASK=math
STACK=d1                                        # Python stack: baselines/requirements-d1.txt (activate it before run_baseline.sh)
ENTRY=wd1/run_train.py
ACCEL_CONFIG=wd1/accelerate.yaml
OFFICIAL_GPUS=4
MU=12                                             # --num_iterations (inner updates per rollout round)
ROUNDS=900                                       # same 900 rollout rounds as PACT
EVAL_CONFIG=eval_instruct_math500.yaml
EVAL_TAG=math500
ACT_CKPT=whole_layer                                        # D9: probe_smoke_d1 verdict
OFFICIAL_ARGS=(
  --config wd1/train.yaml
  --num_iterations 12
  --dataset math
  --trainer_type wll_d1_neg
  --wandb_project var-diff-v2
)
REPRO_ARGS=(
  --load_in_4bit false                          # informational: 4-bit is hard-coded in the entry script and removed there (D2)
  --seed 333                                    # official 42 (train.yaml)
  --max_steps $((ROUNDS * MU))                  # 10800 optimizer steps = 900 rounds
  --save_steps $((25 * MU))                     # every 25 rounds = 300 steps (official 500)
  --save_total_limit 100                        # keep every 25-round checkpoint (official 20)
  --eval_strategy no                            # official in-training eval (d1 prompts/test split) removed, see D5
  --max_prompt_length 1927                     # official 200 would left-truncate PACT's math prompts
)
