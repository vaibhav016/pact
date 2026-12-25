#!/bin/bash
# check_configs.sh — semantic check that every released baselines/<m>/configs/<task>.sh defines the SAME run as the research
# config it was cleaned from: sources both (in subshells) and compares every variable the launcher passes to the trainer.
#   bash baselines/tools/check_configs.sh /path/to/research/repo
SRC="${1:?research repo root}"; B="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; bad=0
dump() {  # $1 config file; prints the run-defining variables, one per line (HYDRA geometry normalised to the world size)
  ( unset NNODES NPROC_PER_NODE; SMOKE=1; source "$1" >/dev/null 2>&1
    for v in METHOD TASK ENTRY ACCEL_CONFIG WORKDIR OFFICIAL_GPUS MU ROUNDS ACT_CKPT CONFIG_NAME STEPS_PER_PHASE REFRESH_STEPS \
             MAX_STEPS CKPT_FREQ DTM_BUILD_S_EST DTM_REFRESH_S_EST DTM_STEP_S_EST; do echo "$v=${!v}"; done
    printf 'OFFICIAL_ARGS=%s\n' "${OFFICIAL_ARGS[@]}"; printf 'REPRO_ARGS=%s\n' "${REPRO_ARGS[@]}"
    for o in "${HYDRA_OVERRIDES[@]}"; do case "$o" in nodes=*|devices=*) ;; *) echo "HYDRA=$o";; esac; done )
}
for f in "$B"/*/configs/*.sh; do
  rel="${f#$B/}"
  if diff <(dump "$SRC/baselines/$rel") <(dump "$f") >/dev/null; then echo "[same] $rel"
  else echo "[DIFF] $rel"; diff <(dump "$SRC/baselines/$rel") <(dump "$f"); bad=$((bad + 1)); fi
done
echo "configs with a different run definition: $bad"; [ "$bad" = 0 ]
