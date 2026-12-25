#!/usr/bin/env bash
# eval_checkpoints.sh -- the paper's evaluation protocol on every checkpoint of one run (or on the base model).
#
#   bash scripts/eval_checkpoints.sh CKPT_DIR=outputs/pact-gsm8k TASK=gsm8k LEN=256
#   bash scripts/eval_checkpoints.sh CKPT_DIR=outputs/pact-gsm8k TASK=gsm8k LEN=512
#   bash scripts/eval_checkpoints.sh CKPT_DIR=none TASK=sudoku LEN=256            # untuned LLaDA-8B-Instruct ("Base")
#   bash scripts/eval_checkpoints.sh CKPT_DIR=outputs/pact-math TASK=math LEN=256 ONLY=775,900
#   python scripts/select_best.py outputs/pact-gsm8k/eval_gsm8k_len256
#
# Protocol (configs/eval/<task>.yaml): greedy Pass@1 (temperature 0), low-confidence remasking, block length 32,
# denoising steps = LEN/2, generation length LEN in {256, 512}, per-device batch 8. The paper evaluated with 8 processes
# (8 x 8 = 64 prompts per batch); keep NPROC=8 to reproduce batch composition (left padding) exactly.
# A checkpoint dir must contain adapter_model.safetensors (a PEFT LoRA adapter). Results: <RESULTS_DIR>/step-<N>.json.
# Optional: NPROC (8), RESULTS_DIR (<CKPT_DIR>/eval_<task>_len<LEN>), ONLY (comma list of steps), PACT_MODEL, BS (8),
#           MASTER_PORT (29501).
set -euo pipefail
for kv in "$@"; do export "$kv"; done
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CKPT_DIR="${CKPT_DIR:?CKPT_DIR=<run dir with checkpoint-*> or none}"; TASK="${TASK:?TASK=gsm8k|math|countdown|sudoku}"
LEN="${LEN:-256}"; STEPS=$((LEN / 2)); NPROC="${NPROC:-8}"; BS="${BS:-8}"
case "$TASK" in gsm8k) EVCFG=gsm8k;; math|math500) EVCFG=math500; TASK=math;; countdown) EVCFG=countdown;; sudoku) EVCFG=sudoku;;
  *) echo "unknown TASK=$TASK" >&2; exit 2;; esac
PACT_MODEL="${PACT_MODEL:-$(python "$ROOT/scripts/download_model.py" --print-path)}"
if [ "$CKPT_DIR" = none ]; then
  RESULTS_DIR="${RESULTS_DIR:-$ROOT/outputs/base/eval_${TASK}_len${LEN}}"; CKPTS=("none:0")
else
  CKPT_DIR="$(cd "$CKPT_DIR" && pwd)"; RESULTS_DIR="${RESULTS_DIR:-$CKPT_DIR/eval_${TASK}_len${LEN}}"; CKPTS=()
  for n in $(ls -d "$CKPT_DIR"/checkpoint-* 2>/dev/null | sed -E 's/.*checkpoint-([0-9]+)$/\1/' | grep -E '^[0-9]+$' | sort -n); do
    [ -n "${ONLY:-}" ] && ! echo ",$ONLY," | grep -q ",$n," && continue
    [ -f "$CKPT_DIR/checkpoint-$n/adapter_model.safetensors" ] && CKPTS+=("$CKPT_DIR/checkpoint-$n:$n")
  done
  [ ${#CKPTS[@]} -gt 0 ] || { echo "no checkpoint-*/adapter_model.safetensors under $CKPT_DIR" >&2; exit 2; }
fi
mkdir -p "$RESULTS_DIR"; RESULTS_DIR="$(cd "$RESULTS_DIR" && pwd)"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd "$ROOT/pact"
for item in "${CKPTS[@]}"; do
  CK="${item%:*}"; N="${item##*:}"; OUT="$RESULTS_DIR/step-$N.json"
  [ -f "$OUT" ] && { echo "[eval] step $N: done already ($OUT)"; continue; }
  RESUME=(); [ "$CK" != none ] && RESUME=(--resume_from_checkpoint "$CK")
  echo "[eval] $TASK len $LEN steps $STEPS: ${CK} -> $OUT"
  LFPO_EVAL_OUT="$OUT.part" accelerate launch --config_file "$ROOT/configs/accelerate/ddp.yaml" --num_machines 1 \
    --num_processes "$NPROC" --main_process_port "${MASTER_PORT:-29501}" \
    eval.py --config "$ROOT/configs/eval/$EVCFG.yaml" --model_name_or_path "$PACT_MODEL" \
    --max_completion_length "$LEN" --sampling_steps "$STEPS" --per_device_eval_batch_size "$BS" --report_to none ${RESUME[@]+"${RESUME[@]}"}
  mv -f "$OUT.part" "$OUT"
done
python "$ROOT/scripts/select_best.py" "$RESULTS_DIR"
