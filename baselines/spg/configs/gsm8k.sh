# SPG w/ Mixture — GSM8K run definition (sourced by baselines/run_baseline.sh).
# OFFICIAL_ARGS reproduce, flag for flag, spg/slurm_scripts/spg_mix/gsm_base_spg_mix_beta1.5_weight0.5.sbatch @bc8f521c
# (which runs  accelerate launch --config_file ../accelerate_genai_a100.yaml ../../diffu_grpo_train.py --config ../train.yaml ...).
# Its --model_path/--run_name/--output_dir are replaced by the launcher; everything else is kept verbatim.
# REPRO_ARGS are the declared deviations (DEVIATIONS.md): seed, budget (900 rollout rounds), checkpoint cadence, prompt length.
METHOD=spg
TASK=gsm8k
STACK=d1                                        # Python stack: baselines/requirements-d1.txt (activate it before run_baseline.sh)
ENTRY=spg/diffu_grpo_train.py                    # relative to repro/
ACCEL_CONFIG=spg/slurm_scripts/accelerate_genai_a100.yaml
OFFICIAL_GPUS=8                                  # sbatch: --nodes=1 --gpus-per-node=8
MU=4                                             # --num_iterations 4 (inner updates per rollout round)
ROUNDS=900                                       # user decision: same 900 rollout rounds as PACT/AGRPO
OFFICIAL_ARGS=(
  --config spg/slurm_scripts/train.yaml
  --num_iterations 4
  --dataset gsm8k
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
  --warmup_steps 2                             # = official warmup: HF ceil(warmup_ratio 0.0001 x official total steps); 10 epochs x (7473*6*4/6/8 -> 3737 batches // accum 2 = 1868) = 18680 steps x 0.0001 -> ceil = 2
  --seed 333                                    # official 42 (train.yaml)
  --max_steps $((ROUNDS * MU))                  # 3600 optimizer steps = 900 rounds (official: num_train_epochs 10; paper trains GSM8K 6000 steps = 1500 rounds)
  --save_steps $((25 * MU))                     # every 25 rounds = 100 steps (official save_steps 100)
  --max_prompt_length 314                       # official 200 would left-truncate PACT prompts (max 314 tokens)
)
