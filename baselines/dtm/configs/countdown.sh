# DTM — Countdown run definition (OFFICIAL task; sourced by baselines/run_baseline.sh).
# Mirrors scripts/train_countdown.sbatch @901c244b: `python -m torch.distributed.run ... -m dtm.train --config-path configs
# --config-name countdown.yaml nodes=.. devices=.. world_size=8 checkpoint_dir=..`. The YAML is the official one, byte-identical
# to upstream; every deviation is a Hydra override below (DEVIATIONS.md). RECIPE.md / BUDGET.md.
METHOD=dtm
TASK=countdown
STACK=dtm                                        # Python stack: baselines/requirements-dtm.txt (activate it before run_baseline.sh)
CONFIG_NAME=countdown.yaml
OFFICIAL_GPUS=8                                  # countdown.yaml: nodes=4 devices=2 world_size=8
STEPS_PER_PHASE=1200                             # countdown.yaml tm.steps_per_h (paper App. D.2 prints 800)
REFRESH_STEPS=25
# D-BUDGET: 7200 optimizer steps = 6 phases of 1200 exactly (h=6: a reaches 36 of a_end 100; official full run 20,400 steps).
MAX_STEPS=7200
CKPT_FREQ=200
EVAL_CONFIG=eval_instruct_countdown.yaml
EVAL_TAG=countdown
ACT_CKPT=
# DTM_*_S_EST: H100 seconds per buffer build / refresh / step, read by DTMDeadline (dtm/resumable.py) under a Slurm limit.
export DTM_BUILD_S_EST=755 DTM_REFRESH_S_EST=189 DTM_STEP_S_EST=7.7
HYDRA_OVERRIDES=(
  nodes=${NNODES:-1} devices=${NPROC_PER_NODE:-8} world_size=8   # official world size 8 (any nodes x devices = 8)
  seed=333                                       # D-SEED (official 42)
  max_prompt_length=190                          # D-PROMPTLEN: longest PACT Countdown prompt (official 172; PACT prompts 186-190)
  load_in_4bit=false                             # D2-BF16 (informational; train.py loads bf16)
  wandb.entity=null wandb.project=pact-baselines-dtm   # D2-WANDB (offline)
)
