# DMPO — GSM8K run definition (sourced by baselines/run_baseline.sh).
# OFFICIAL_ARGS reproduce DMPO/run_dmpo.sh @e037f666 (HEAD; DATASET=gsm8k)
# (accelerate launch --config_file accelerate.yaml --num_processes 8 dmpo_train.py --config dmpo_train_config.yaml ...).
# PROVISIONAL: the DMPO recipe/commit question (HEAD vs paper text vs paper-era 50ebd3ea) is open for the DMPO step.
METHOD=dmpo
TASK=gsm8k
STACK=d1                                        # Python stack: baselines/requirements-d1.txt (activate it before run_baseline.sh)
WORKDIR=DMPO                                     # run_dmpo.sh runs from DMPO/ (relative config paths)
ENTRY=dmpo_train.py                              # relative to WORKDIR
ACCEL_CONFIG=accelerate.yaml
OFFICIAL_GPUS=8                                  # NUM_PROCESSES=8
MU=8                                             # --num_iterations 8
ROUNDS=900
OFFICIAL_ARGS=(
  --config dmpo_train_config.yaml
  --dataset gsm8k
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
  --warmup_steps 15                             # = official warmup: HF ceil(warmup_ratio 0.0001 x official total steps); 10 epochs x (7473*16*8/4/8 = 29892 batches // accum 2 = 14946) = 149460 steps x 0.0001 -> ceil = 15
  --seed 333                                    # official 42 (yaml)
  --max_steps $((ROUNDS * MU))                  # 7200 optimizer steps = 900 rounds (paper: 4000 steps)
  --save_steps $((25 * MU))                     # every 25 rounds = 200 steps (official 100)
  --save_total_limit 100                        # keep every 25-round checkpoint (official 10)
  --max_prompt_length 314                       # official 200 would left-truncate PACT prompts
  --log_completions false                       # logging only (DMPO_config default True: a 64-row table to stdout + wandb every round); D-LOG
)
