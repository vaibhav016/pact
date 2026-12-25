# DMPO — Sudoku run definition (sourced by baselines/run_baseline.sh).
# OFFICIAL_ARGS reproduce, flag for flag, DMPO/run_dmpo.sh @e037f666 (HEAD; user 2026-09-13) with DATASET=sudoku.
# --model_path/--run_name/--output_dir are set by the launcher. REPRO_ARGS are the declared deviations (DEVIATIONS.md).
# Warmup: NOT pinned (user 2026-09-14): the official warmup_ratio 0.0001 applies to this run's own max_steps.
METHOD=dmpo
TASK=sudoku
STACK=d1                                        # Python stack: baselines/requirements-d1.txt (activate it before run_baseline.sh)
WORKDIR=DMPO
ENTRY=dmpo_train.py
ACCEL_CONFIG=accelerate.yaml
OFFICIAL_GPUS=8
MU=8                                             # --num_iterations (inner updates per rollout round)
ROUNDS=900                                       # same 900 rollout rounds as PACT
EVAL_CONFIG=eval_instruct_sudoku.yaml
EVAL_TAG=sudoku
ACT_CKPT=whole_layer                                        # D9: probe_smoke_d1 verdict
OFFICIAL_ARGS=(
  --config dmpo_train_config.yaml
  --dataset sudoku
  --advantage_centering true
  --advantage_centering_unbias false
  --advantage_centering_neg true
  --compute_ref_log_prob_elbo true
  --compute_ref_log_prob_elbo_size 4
  --centering_strength 1.0
  --alpha 0.04
  --num_generations 16
  --num_iterations 8
  --per_device_train_batch_size 4
  --sync_ref_model true
  --ref_model_sync_steps 64
  --generation_batch_size 8
  --save_total_limit 10
  --loss_mask_non_eos false
  --loss wdce
  --use_fast_sampler fast_dllm
  --sampler pd_cache_prefix
  --temperature 0.2
)
REPRO_ARGS=(
  --load_in_4bit false                          # informational: 4-bit is hard-coded in the entry script and removed there (D2)
  --seed 333                                    # official 42 (yaml)
  --max_steps $((ROUNDS * MU))                  # 7200 optimizer steps = 900 rounds
  --save_steps $((25 * MU))                     # every 25 rounds = 200 steps (official 100)
  --save_total_limit 100                        # keep every 25-round checkpoint (official 10)
  --log_completions false                       # logging only (D-LOG)
  --max_prompt_length 1069                     # official 200 would left-truncate PACT's sudoku prompts
)
