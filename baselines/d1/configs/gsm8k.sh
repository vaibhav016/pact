# d1 (diffu-GRPO, RL-only on LLaDA-8B-Instruct) — GSM8K run definition (sourced by baselines/run_baseline.sh).
# OFFICIAL_ARGS reproduce, flag for flag, diffu-grpo/slurm_scripts/gsm_base.sbatch @faf85d6d
# (srun accelerate launch --config_file ./accelerate_a100.yaml ../diffu_grpo_train.py --config ./train.yaml ...).
# Its --model_path/--run_name/--output_dir are replaced by the launcher; everything else is kept verbatim.
# REPRO_ARGS are the declared deviations (DEVIATIONS.md): seed, budget (900 rollout rounds), checkpoint cadence, prompt length.
METHOD=d1
TASK=gsm8k
STACK=d1                                        # Python stack: baselines/requirements-d1.txt (activate it before run_baseline.sh)
ENTRY=diffu-grpo/diffu_grpo_train.py            # relative to repro/
ACCEL_CONFIG=diffu-grpo/slurm_scripts/accelerate_a100.yaml
OFFICIAL_GPUS=8                                  # sbatch: --nodes=1 --gres=gpu:8
MU=12                                           # NUM_ITER=12 (--num_iterations, inner updates per rollout round)
ROUNDS=900                                       # same 900 rollout rounds as PACT/AGRPO
ACT_CKPT=                                        # D9: probe verdict
OFFICIAL_ARGS=(
  --config diffu-grpo/slurm_scripts/train.yaml
  --num_iterations 12
  --dataset gsm8k
)
REPRO_ARGS=(
  --load_in_4bit false                          # informational: 4-bit is hard-coded in the entry script and removed there (D2)
  --warmup_steps 6                            # = official warmup: HF ceil(warmup_ratio 0.0001 x official total steps); 10 epochs x (7473*6*12/6/8 = 11209.5 -> 11210 batches per rank // accum 2 = 5605) = 56050 steps x 0.0001 -> ceil = 6 (tests/dryrun_resolve_d1.py recomputes it with accelerate's own BatchSamplerShard)
  --seed 333                                    # official 42 (train.yaml)
  --max_steps $((ROUNDS * MU))                  # 10800 optimizer steps = 900 rounds (official: num_train_epochs 10; paper App. D.1 trains 7700 steps)
  --save_steps $((25 * MU))                     # every 25 rounds = 300 steps (official save_steps 100)
  --max_prompt_length 314                     # official 200 would left-truncate PACT prompts (max 314 tokens)
)
