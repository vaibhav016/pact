#!/bin/bash
# slurm_example.sbatch — OPTIONAL example: one baseline run on one node with 8 GPUs (the official layout of every method
# except wd1, which uses 4). Edit the placeholders for your cluster; nothing here is required by the code.
#
#   sbatch baselines/slurm_example.sbatch METHOD=spg TASK=gsm8k
#
# Long runs: resubmit the same command (or use --array=1-N%1 --dependency=singleton); run_baseline.sh resumes from the newest
# complete round-aligned checkpoint (DTM: from ckpts/RESUME.json). Under a Slurm time limit the trainers save a checkpoint
# and stop cleanly before the limit (common/callbacks_hf.py RoundAlignedDeadline, dtm/repro/dtm/resumable.py DTMDeadline).
#SBATCH --job-name=pact-baseline
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -e
for kv in "$@"; do export "$kv"; done
cd "${SLURM_SUBMIT_DIR:?}"
# Activate the method's stack, e.g.:  source /path/to/venv_d1/bin/activate   (dtm: venv_dtm)
source "${BASELINE_VENV:?set BASELINE_VENV=/path/to/venv}/bin/activate"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=$((20000 + RANDOM % 20000))
# One launcher per node; with --nodes=N set NNODES=N (MACHINE_RANK comes from SLURM_NODEID).
srun --export=ALL --ntasks="$SLURM_NNODES" --ntasks-per-node=1 bash -c \
  "MACHINE_RANK=\$SLURM_NODEID NNODES=$SLURM_NNODES bash baselines/run_baseline.sh $*"
