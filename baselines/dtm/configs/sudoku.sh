# DTM — Sudoku run definition (OFFICIAL task; sourced by baselines/run_baseline.sh).
# Mirrors scripts/train_sudoku.sbatch @901c244b with the official sudoku.yaml (byte-identical to upstream); every deviation is
# a Hydra override below (DEVIATIONS.md). Official quirks kept: greedy rollouts (sampling_temperature 0.0), 1 completion per
# prompt, no EMA, clip 1.0 (App. D.2 prints 2.0), h 5 (§4.3 prints 2.5). RECIPE.md / BUDGET.md.
METHOD=dtm
TASK=sudoku
STACK=dtm                                        # Python stack: baselines/requirements-dtm.txt (activate it before run_baseline.sh)
CONFIG_NAME=sudoku.yaml
OFFICIAL_GPUS=8                                  # sudoku.yaml: nodes=4 devices=2 world_size=8
STEPS_PER_PHASE=256
REFRESH_STEPS=32
# D-BUDGET: the 7200 cap is never reached — the official schedule ends at a_end=100 after 20 phases x 256 = 5120 steps
# (upstream sets should_stop at a >= a_end). The Sudoku run is the FULL official schedule, not a truncated one.
MAX_STEPS=7200
CKPT_FREQ=200                                    # 25 checkpoints + the final export at 5120
EVAL_CONFIG=eval_instruct_sudoku.yaml
EVAL_TAG=sudoku
ACT_CKPT=
# Estimates: 80 / 20 greedy completions at 1388 tokens, chunk 16 (x1.3 for the smaller chunk); the run measures its own.
# DTM_*_S_EST: H100 seconds per buffer build / refresh / step, read by DTMDeadline (dtm/resumable.py) under a Slurm limit.
export DTM_BUILD_S_EST=656 DTM_REFRESH_S_EST=164 DTM_STEP_S_EST=15.5
HYDRA_OVERRIDES=(
  nodes=${NNODES:-1} devices=${NPROC_PER_NODE:-8} world_size=8   # official world size 8 (any nodes x devices = 8)
  seed=333                                       # D-SEED
  load_in_4bit=false                             # D2-BF16
  wandb.entity=null wandb.project=pact-baselines-dtm
)
# max_prompt_length stays the official 1132: every PACT Sudoku prompt is 1069 tokens (3-shot), so no override is needed.
