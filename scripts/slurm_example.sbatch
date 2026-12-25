#!/bin/bash
# slurm_example.sbatch -- OPTIONAL example: one multi-node training job on a generic Slurm cluster.
# Edit the #SBATCH lines for your site (account, partition, GPU type). The paper's runs used 4 nodes x 4 H100 80GB.
#   sbatch --account=<your-account> scripts/slurm_example.sbatch METHOD=pact TASK=gsm8k
# Jobs can be chained (e.g. --array=1-20%1 --dependency=singleton): scripts/train.sh resumes from the newest complete
# checkpoint, and the trainer saves and stops before the Slurm time limit (deadline_checkpoint in the configs).
#SBATCH --job-name=pact
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?run with sbatch from the repository root}"
# source <your venv>/bin/activate   # environment with requirements.txt installed
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
MASTER_PORT=$((20000 + RANDOM % 20000))
srun --export=ALL --ntasks="$SLURM_NNODES" --ntasks-per-node=1 bash -c \
  "bash scripts/train.sh $* NNODES=$SLURM_NNODES NPROC_PER_NODE=4 NODE_RANK=\$SLURM_NODEID MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT"
