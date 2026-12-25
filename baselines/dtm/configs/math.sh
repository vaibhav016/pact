# DTM — MATH run definition (DECLARED EXTENSION; sourced by baselines/run_baseline.sh).
# Official code, config repro/configs/math_ext.yaml (paper App. D.2 MATH500 values; unprinted values from countdown.yaml,
# each marked in the YAML). RECIPE.md / BUDGET.md; the [OPEN] items are in STATUS.md.
METHOD=dtm
TASK=math
STACK=dtm                                        # Python stack: baselines/requirements-dtm.txt (activate it before run_baseline.sh)
CONFIG_NAME=math_ext.yaml
OFFICIAL_GPUS=8                                  # App. D.2: 8 H100
STEPS_PER_PHASE=400
REFRESH_STEPS=50
# D-BUDGET: 7200 optimizer steps = 18 phases of 400 exactly (h=1: a reaches 18 of a_end 100).
MAX_STEPS=7200
CKPT_FREQ=200
EVAL_CONFIG=eval_instruct_math500.yaml
EVAL_TAG=math500
ACT_CKPT=
# Rows: math_dtm768 (D1b-MATH768, user 2026-10-09; set in math_ext.yaml), max_prompt_length 757 -> 1013-token sequences.
# DTM_*_S_EST: measured H100 seconds for a buffer build / refresh / optimizer step (x1.1-1.15 headroom). Read by
# dtm/resumable.py's DTMDeadline only when a Slurm time limit is set (it stops before the limit and saves a resume point).
export DTM_BUILD_S_EST=3194 DTM_REFRESH_S_EST=799 DTM_STEP_S_EST=19.4
HYDRA_OVERRIDES=(
  nodes=${NNODES:-1} devices=${NPROC_PER_NODE:-8} world_size=8   # official world size 8 (any nodes x devices = 8)
)
