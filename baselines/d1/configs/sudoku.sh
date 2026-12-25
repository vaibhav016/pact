# d1 (diffu-GRPO, RL-only on LLaDA-8B-Instruct) — Sudoku run definition (sourced by baselines/run_baseline.sh).
# OFFICIAL_ARGS reproduce, flag for flag, diffu-grpo/slurm_scripts/sudoku_base.sbatch @faf85d6d
# (srun accelerate launch --config_file ./accelerate_a100.yaml ../diffu_grpo_train.py --config ./train.yaml ...).
# Its --model_path/--run_name/--output_dir are replaced by the launcher; everything else is kept verbatim.
# REPRO_ARGS are the declared deviations (DEVIATIONS.md): seed, budget (900 rollout rounds), checkpoint cadence, prompt length.
# Warmup: NOT pinned (same rule as SPG/wd1/DMPO, user 2026-09-14): the official warmup_ratio 0.0001 applies to this run's own max_steps.
# Official quirk KEPT: in sudoku_base.sbatch the line before '--temperature 0.3' has no trailing backslash, so the srun
# command ends at '--output_dir ...' and '--temperature 0.3' runs as a separate (failing) shell command after training.
# The official Sudoku run therefore sampled at the DiffuGRPOConfig default temperature 0.9 (diffu_grpo_config.py:193-194),
# like every other d1 task. It is NOT passed here. See STATUS.md OPEN-2.
METHOD=d1
TASK=sudoku
STACK=d1                                        # Python stack: baselines/requirements-d1.txt (activate it before run_baseline.sh)
ENTRY=diffu-grpo/diffu_grpo_train.py            # relative to repro/
ACCEL_CONFIG=diffu-grpo/slurm_scripts/accelerate_a100.yaml
OFFICIAL_GPUS=8                                  # sbatch: --nodes=1 --gres=gpu:8
MU=8                                            # NUM_ITER=8 (--num_iterations, inner updates per rollout round)
ROUNDS=900                                       # same 900 rollout rounds as PACT/AGRPO
EVAL_CONFIG=eval_instruct_sudoku.yaml
EVAL_TAG=sudoku
ACT_CKPT=whole_layer                                        # D9: probe verdict
OFFICIAL_ARGS=(
  --config diffu-grpo/slurm_scripts/train.yaml
  --num_iterations 8
  --dataset sudoku
)
REPRO_ARGS=(
  --load_in_4bit false                          # informational: 4-bit is hard-coded in the entry script and removed there (D2)
  --seed 333                                    # official 42 (train.yaml)
  --max_steps $((ROUNDS * MU))                  # 7200 optimizer steps = 900 rounds (official: num_train_epochs 10; paper App. D.1 trains 3800 steps)
  --save_steps $((25 * MU))                     # every 25 rounds = 200 steps (official save_steps 100)
  --max_prompt_length 1069                    # official 200 would left-truncate PACT's Sudoku prompts (all 1069 tokens)
)
