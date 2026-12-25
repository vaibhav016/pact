#!/usr/bin/env bash
# train.sh -- train PACT, AGRPO or TraFL on one task with the paper's configuration.
#
#   bash scripts/train.sh METHOD=pact TASK=gsm8k                          # one node, 8 GPUs (see the note on 16 GPUs)
#   bash scripts/train.sh METHOD=pact TASK=gsm8k NNODES=4 NPROC_PER_NODE=4 NODE_RANK=$RANK MASTER_ADDR=host0
#   bash scripts/train.sh METHOD=trafl TASK=math OUTPUT_DIR=/data/runs/trafl-math -- --max_steps 50
#
# METHOD: pact | agrpo | trafl         TASK: gsm8k | math | countdown | sudoku
# Optional: NNODES (1), NPROC_PER_NODE (8), NODE_RANK (0), MASTER_ADDR (127.0.0.1), MASTER_PORT (29500),
#           OUTPUT_DIR (outputs/<method>-<task>), PACT_MODEL (default: the pinned snapshot from scripts/download_model.py),
#           RESUME (auto: resume from the newest complete checkpoint in OUTPUT_DIR | none). Arguments after `--` are passed
#           to the trainer (any config key as --key value).
# The paper's runs used 16 processes (4 nodes x 4 H100): per_device_train_batch_size 8 x 16 = 128 completions per round
# (16 prompts x 8 rollouts), and PACT/TraFL's per-block schedule (lfpo_block_trajs 1 per process) gives 8 optimizer
# steps per round for PACT. Another process count changes the global batch and the block layout; scripts/train.sh warns.
set -euo pipefail
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --) shift; EXTRA=("$@"); break;;
    *=*) export "$1"; shift;;
    *) echo "unexpected argument '$1' (use KEY=VALUE, then -- trainer args)" >&2; exit 2;;
  esac
done
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
METHOD="${METHOD:?METHOD=pact|agrpo|trafl}"; TASK="${TASK:?TASK=gsm8k|math|countdown|sudoku}"
case "$METHOD" in
  pact) ENTRY=train_pact.py; HEAD_FILE=pact_head.pt;;
  agrpo) ENTRY=train.py; HEAD_FILE=;;
  trafl) ENTRY=train_trafl.py; HEAD_FILE=trafl_zhead.pt;;
  *) echo "unknown METHOD=$METHOD" >&2; exit 2;;
esac
CONFIG="$ROOT/configs/$METHOD/$TASK.yaml"
[ -f "$CONFIG" ] || { echo "no config $CONFIG" >&2; exit 2; }
NNODES="${NNODES:-1}"; NPROC_PER_NODE="${NPROC_PER_NODE:-8}"; NODE_RANK="${NODE_RANK:-${MACHINE_RANK:-0}}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"; MASTER_PORT="${MASTER_PORT:-29500}"
NPROC=$((NNODES * NPROC_PER_NODE))
[ "$NPROC" = 16 ] || echo "[train] WARNING: $NPROC processes; the paper's runs used 16 (global batch 128 completions, 8 PACT updates per round)." >&2
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/$METHOD-$TASK}"; mkdir -p "$OUTPUT_DIR"; OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
PACT_MODEL="${PACT_MODEL:-$(python "$ROOT/scripts/download_model.py" --print-path)}"
[ -f "$ROOT/pact/train_sudoku_split_new.csv" ] || [ "$TASK" != sudoku ] || { echo "run scripts/download_data.py first (Sudoku train split missing)" >&2; exit 2; }

RESUME_ARGS=()
if [ "${RESUME:-auto}" = auto ]; then
  for n in $(ls -d "$OUTPUT_DIR"/checkpoint-* 2>/dev/null | sed -E 's/.*checkpoint-([0-9]+)$/\1/' | grep -E '^[0-9]+$' | sort -rn); do
    c="$OUTPUT_DIR/checkpoint-$n"
    if [ -f "$c/trainer_state.json" ] && [ -f "$c/adapter_model.safetensors" ] && { [ -z "$HEAD_FILE" ] || [ -f "$c/$HEAD_FILE" ] || [ -f "$c/${HEAD_FILE/pact_/dofb_}" ]; }; then
      RESUME_ARGS=(--resume_from_checkpoint "$c"); break
    fi
    echo "[train] skipping incomplete checkpoint $c" >&2
  done
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_DATASETS_IN_MEMORY_MAX_SIZE="${HF_DATASETS_IN_MEMORY_MAX_SIZE:-2000000000}"   # avoid cache-file races between ranks
echo "[train] method=$METHOD task=$TASK config=$CONFIG nproc=$NPROC output_dir=$OUTPUT_DIR model=$PACT_MODEL resume=${RESUME_ARGS[1]:-none}"
cd "$ROOT/pact"   # the task layer opens its local data files relative to this directory
exec accelerate launch --config_file "$ROOT/configs/accelerate/ddp.yaml" \
  --num_machines "$NNODES" --num_processes "$NPROC" --machine_rank "$NODE_RANK" \
  --main_process_ip "$MASTER_ADDR" --main_process_port "$MASTER_PORT" \
  "$ENTRY" --config "$CONFIG" --model_name_or_path "$PACT_MODEL" --output_dir "$OUTPUT_DIR" \
  ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} ${EXTRA[@]+"${EXTRA[@]}"}
