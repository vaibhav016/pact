#!/bin/bash
# run_baseline.sh — train one baseline on one task with the exact run definition used for the paper.
#
#   bash baselines/run_baseline.sh METHOD=<d1|wd1|spg|dmpo|mapg|rspo|dam|dtm> TASK=<gsm8k|math|countdown|sudoku> \
#        [SMOKE=0|1] [NNODES=1] [NPROC_PER_NODE=<OFFICIAL_GPUS>] [OUTPUT_DIR=...] [MASTER_ADDR=..] [MASTER_PORT=..] [MACHINE_RANK=0]
#
# Activate the method's Python stack first (baselines/requirements-d1.txt or requirements-dtm.txt; STACK= in the config)
# and materialize the training rows (python baselines/common/materialize_data.py --task <task>, PACT stack).
# The LLaDA-8B-Instruct snapshot 08b83a6f must be in the Hugging Face cache (scripts/download_model.py); model_load.py
# verifies its commit and modeling_llada.py hash.
#
# What this script does (same argument assembly as the research launchers):
#   d1 family (d1, wd1, spg, dmpo, mapg, rspo, dam): accelerate launch <ACCEL_CONFIG> <ENTRY> OFFICIAL_ARGS + model arg +
#     --run_name/--output_dir + REPRO_ARGS. Resume is automatic: the newest complete, round-aligned checkpoint is passed as
#     BASELINE_RESUME_FROM (DMPO also gets --resume_from_checkpoint). A run whose checkpoint-<ROUNDS*MU> exists is complete.
#   dtm: python -m torch.distributed.run -m dtm.train with the Hydra config + HYDRA_OVERRIDES; resume from ckpts/RESUME.json;
#     after training, eval-cadence .ckpt files are converted to checkpoint-<global_step>/ PEFT dirs (dtm/tools/export_eval_ckpts.py).
# SMOKE=1: same configuration, 2 rollout rounds only (d1 family: max_steps 2*mu, a checkpoint every round), output <run>-smoke.
# Multi-node: run this script once per node with the same MASTER_ADDR/MASTER_PORT and MACHINE_RANK=0..NNODES-1.
set -o pipefail
for kv in "$@"; do export "$kv"; done
: "${METHOD:?METHOD=d1|wd1|spg|dmpo|mapg|rspo|dam|dtm}" "${TASK:?TASK=gsm8k|math|countdown|sudoku}"
SMOKE="${SMOKE:-0}"
B="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$B")"
unset BASELINE_RESUME_FROM BASELINE_SMOKE BASELINE_ACT_CKPT ACT_CKPT WORKDIR HYDRA_OVERRIDES
source "$B/$METHOD/configs/$TASK.sh" || { echo "[run_baseline] ERROR: no config $B/$METHOD/configs/$TASK.sh"; exit 2; }
NNODES="${NNODES:-1}"; NPROC_PER_NODE="${NPROC_PER_NODE:-$((OFFICIAL_GPUS / NNODES))}"
NPROC=$((NNODES * NPROC_PER_NODE))
[ "$NPROC" = "$OFFICIAL_GPUS" ] || { echo "[run_baseline] ERROR: $NPROC processes != the official $OFFICIAL_GPUS for $METHOD"; exit 2; }
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"; MASTER_PORT="${MASTER_PORT:-$((20000 + RANDOM % 20000))}"; MACHINE_RANK="${MACHINE_RANK:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export BASELINE_DATA_DIR="${BASELINE_DATA_DIR:-$ROOT/data/baseline_data}"
[ -n "${ACT_CKPT:-}" ] && export BASELINE_ACT_CKPT="$ACT_CKPT"
SNAPSHOT=$(python -c "import sys; sys.path.insert(0, '$B/common'); import model_load; print(model_load.snapshot_path())") \
  || { echo "[run_baseline] ERROR: pinned LLaDA snapshot not found (python scripts/download_model.py)"; exit 2; }
RUN="${METHOD}-${TASK}"; [ "$SMOKE" = "1" ] && RUN="${RUN}-smoke"
OUT="${OUTPUT_DIR:-$ROOT/outputs/baselines/$RUN}"; mkdir -p "$OUT"
REPRO="$B/$METHOD/repro"
export PYTHONPATH="$REPRO${PYTHONPATH:+:$PYTHONPATH}"     # wd1 imports wd1.eval.* from the repo root
echo "[run_baseline] method=$METHOD task=$TASK smoke=$SMOKE nproc=$NPROC (nodes $NNODES x $NPROC_PER_NODE) out=$OUT act_ckpt=${BASELINE_ACT_CKPT:-off}"

if [ "$METHOD" = "dtm" ]; then
  : "${MAX_STEPS:?}" "${CKPT_FREQ:?}"
  CK="$OUT/ckpts"; mkdir -p "$CK" "$OUT/logs"
  export_ckpts() { python "$B/dtm/tools/export_eval_ckpts.py" --ckpts "$CK" --out "$OUT" --ckpt-freq "$CKPT_FREQ" --prune --keep-resume 2; }
  if [ -f "$CK/COMPLETE.json" ]; then echo "[run_baseline] run complete ($(cat "$CK/COMPLETE.json"))"; export_ckpts; exit 0; fi
  [ "$SMOKE" = "1" ] && MAX_STEPS="${SMOKE_STEPS:-51}"
  RESUME=""
  if [ -f "$CK/RESUME.json" ]; then
    RESUME=$(python -c "import json; print(json.load(open('$CK/RESUME.json'))['ckpt'])")
    NSIDE=$(ls "$RESUME".rank*.pt 2>/dev/null | wc -l)
    [ -f "$RESUME" ] && [ "$NSIDE" = "$OFFICIAL_GPUS" ] || { echo "[run_baseline] ERROR: RESUME.json -> $RESUME (sidecars $NSIDE/$OFFICIAL_GPUS)"; exit 3; }
  elif ls "$CK"/dtm-resume-step*.ckpt >/dev/null 2>&1; then
    echo "[run_baseline] ERROR: $CK has resume checkpoints but no RESUME.json (an interrupted save); write it for the newest complete one"; exit 3
  fi
  GEOM=(); for o in "${HYDRA_OVERRIDES[@]}"; do case "$o" in nodes=*) GEOM+=("nodes=$NNODES");; devices=*) GEOM+=("devices=$NPROC_PER_NODE");; *) GEOM+=("$o");; esac; done
  OVR=("${GEOM[@]}" "checkpoint_dir=$CK" "++export_adapter_dir=$OUT/export-final" "++max_steps_cap=$MAX_STEPS"
       "ckpt_freq=$CKPT_FREQ" "hydra.run.dir=$OUT/hydra/$(date +%Y%m%d-%H%M%S)")
  [ -n "$RESUME" ] && OVR+=("resume_path=$RESUME")
  printf '[run_baseline] override: %s\n' "${OVR[@]}"
  cd "$REPRO" || exit 2
  python -m torch.distributed.run --nproc_per_node="$NPROC_PER_NODE" --nnodes="$NNODES" --node_rank="$MACHINE_RANK" \
    --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" --rdzv_id="$RUN" \
    -m dtm.train --config-path "$REPRO/configs" --config-name "$CONFIG_NAME" "${OVR[@]}"
  RC=$?
  echo "[run_baseline] training exit=$RC"
  [ "$MACHINE_RANK" = 0 ] && export_ckpts
  exit "$RC"
fi

# ---- d1 family
EXTRA=()
if [ "$SMOKE" = "1" ]; then
  export BASELINE_SMOKE=1
  EXTRA=(--max_steps $((2 * MU)) --save_steps "$MU")
else
  LAST=""
  for n in $(ls -d "$OUT"/checkpoint-* 2>/dev/null | sed -E 's/.*checkpoint-//' | grep -E '^[0-9]+$' | sort -rn); do
    c="$OUT/checkpoint-$n"   # complete = RoundGuard marker + trainer state + adapter + DeepSpeed state
    if [ -f "$c/ROUND.json" ] && [ -f "$c/trainer_state.json" ] && [ -f "$c/adapter_model.safetensors" ] && [ -f "$c/latest" ]; then LAST="$n"; break; fi
    echo "[run_baseline] skipping incomplete checkpoint $c"
  done
  if [ -n "$LAST" ]; then
    [ $((LAST % MU)) = 0 ] || { echo "[run_baseline] ERROR: newest checkpoint-$LAST not round-aligned (mu=$MU)"; exit 3; }
    [ "$LAST" -ge $((ROUNDS * MU)) ] && { echo "[run_baseline] run complete (checkpoint-$LAST)"; exit 0; }
    export BASELINE_RESUME_FROM="$OUT/checkpoint-$LAST"
  fi
fi
WD="$REPRO/${WORKDIR:-.}"
if [ "$METHOD" = "dmpo" ]; then MODELARG=(--pretrained_model_path "$SNAPSHOT"); else MODELARG=(--model_path "$SNAPSHOT"); fi
ARGS=("${OFFICIAL_ARGS[@]}" "${MODELARG[@]}" --run_name "$RUN" --output_dir "$OUT" "${REPRO_ARGS[@]}" "${EXTRA[@]}")
[ "$METHOD" = "dmpo" ] && [ -n "${BASELINE_RESUME_FROM:-}" ] && ARGS+=(--resume_from_checkpoint "$BASELINE_RESUME_FROM")
printf '[run_baseline] arg: %s\n' "${ARGS[@]}"
cd "$WD" || exit 2
accelerate launch --config_file "$ACCEL_CONFIG" --num_machines "$NNODES" --num_processes "$NPROC" --machine_rank "$MACHINE_RANK" \
  --main_process_ip "$MASTER_ADDR" --main_process_port "$MASTER_PORT" "$ENTRY" "${ARGS[@]}"
RC=$?
echo "[run_baseline] training exit=$RC"
exit "$RC"
