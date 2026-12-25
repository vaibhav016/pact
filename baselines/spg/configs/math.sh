# SPG w/ Mixture — MATH run definition (sourced by baselines/run_baseline.sh).
# OFFICIAL_ARGS reproduce, flag for flag, spg/slurm_scripts/spg_mix/math_base_spg_mix_beta1.5_weight0.5.sbatch @bc8f521c (accelerate launch --config_file ../accelerate_genai_a100.yaml ../../diffu_grpo_train.py --config ../train.yaml ...).
# --model_path/--run_name/--output_dir are set by the launcher. REPRO_ARGS are the declared deviations (DEVIATIONS.md).
# Warmup: NOT pinned (user 2026-09-14): the official warmup_ratio 0.0001 applies to this run's own max_steps.
METHOD=spg
TASK=math
STACK=d1                                        # Python stack: baselines/requirements-d1.txt (activate it before run_baseline.sh)
ENTRY=spg/diffu_grpo_train.py
ACCEL_CONFIG=spg/slurm_scripts/accelerate_genai_a100.yaml
OFFICIAL_GPUS=8
MU=4                                             # --num_iterations (inner updates per rollout round)
ROUNDS=900                                       # same 900 rollout rounds as PACT
EVAL_CONFIG=eval_instruct_math500.yaml
EVAL_TAG=math500
ACT_CKPT=whole_layer                                        # D9: probe_smoke_d1 verdict
OFFICIAL_ARGS=(
  --config spg/slurm_scripts/train.yaml
  --num_iterations 4
  --dataset math
  --trainer spg
  --forward_type block_random
  --num_t 2
  --min_t 0
  --max_t 1
  --num_generations 6
  --per_device_train_batch_size 6
  --gradient_accumulation_steps 2
  --beta 0.0
  --logp_estimation mix
  --mix_weight 0.5
  --eubo_beta 1.5
)
REPRO_ARGS=(
  --load_in_4bit false                          # informational: 4-bit is hard-coded in the entry script and removed there (D2)
  --seed 333                                    # official 42 (train.yaml)
  --max_steps $((ROUNDS * MU))                  # 3600 optimizer steps = 900 rounds
  --save_steps $((25 * MU))                     # every 25 rounds = 100 steps (official save_steps 100)
  --max_prompt_length 1927                     # official 200 would left-truncate PACT's MATH prompts (max 1927 tokens)
)
