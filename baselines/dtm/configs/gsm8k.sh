# DTM — GSM8K run definition (DECLARED EXTENSION; sourced by baselines/run_baseline.sh).
# Mirrors scripts/train_countdown.sbatch @901c244b (torch.distributed.run per node, -m dtm.train, Hydra config) with the
# GSM8K config repro/configs/gsm8k_ext.yaml (paper App. D.2 values; unprinted values from countdown.yaml). RECIPE.md / BUDGET.md.
METHOD=dtm
TASK=gsm8k
STACK=dtm                                        # Python stack: baselines/requirements-dtm.txt (activate it before run_baseline.sh)
CONFIG_NAME=gsm8k_ext.yaml
OFFICIAL_GPUS=8                                  # nodes=4 devices=2 world_size=8
STEPS_PER_PHASE=800
REFRESH_STEPS=50
# D-BUDGET (user 2026-09-15, "match steps, truncated anneal"): 7200 optimizer steps = PACT's 900 rounds x 8 per-block updates.
# 7200 = 9 phases of 800 exactly (a reaches 9 of a_end 100). BUDGET.md has the buffer-event and rollout accounting.
MAX_STEPS=7200
CKPT_FREQ=200                                    # eval checkpoint every 200 steps = PACT's 25-round cadence (36 checkpoints)
EVAL_CONFIG=eval_instruct_gsm8k.yaml
EVAL_TAG=
ACT_CKPT=
# DTM_*_S_EST: H100 seconds per buffer build / refresh / step, read by DTMDeadline (dtm/resumable.py) under a Slurm limit.
export DTM_BUILD_S_EST=1700 DTM_REFRESH_S_EST=450 DTM_STEP_S_EST=12
HYDRA_OVERRIDES=(
  nodes=${NNODES:-1} devices=${NPROC_PER_NODE:-8} world_size=8   # official world size 8 (any nodes x devices = 8)
)
