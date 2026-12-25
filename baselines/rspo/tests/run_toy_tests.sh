#!/bin/bash
# run_toy_tests.sh — CPU/gloo integration tests of the REAL RSPO repro entry (repro/diffu-grpo/rspo_train.py) on a tiny LLaDA
# (CPU, d1 stack). Adapted from baselines/d1/tests/run_toy_tests.sh (read-only there).
#   bash baselines/rspo/tests/run_toy_tests.sh [TASK=gsm8k]
# A  uninterrupted: 2 processes (gloo), the config's own per-device 6 / accum 2 / G 6 (-> 4 prompts per round), mu = 1
#    (USER 2026-10-08), 5 rounds, a checkpoint every round, on the T_ROWS=8 shortest PACT rows -> 2 rounds per epoch
#    (rounds 1-2 epoch 0, 3-4 epoch 1, 5 epoch 2). Dumps optimizer step 2 (inputs, RNG, weights, synced pre-clip grads).
# B  resume: a copy of A/checkpoint-3 (end of round 3, inside epoch 1) continued to round 5 (crosses into epoch 2).
# Then check_toy.py compares A and B and check_grad_sync_rspo.py recomputes step 2's gradient by hand.
# Test-only overrides (CPU memory): completion 32 tokens (1 block of 32, 4 diffusion steps), fp32 tiny model, no bf16,
# no wandb, torch DDP over gloo instead of DeepSpeed ZeRO-2.
for kv in "$@"; do export "$kv"; done
TASK="${TASK:-gsm8k}"
B="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; T="$B/rspo/tests"
# run inside the d1 stack (baselines/requirements-d1.txt), activated by the caller
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${TOY_OMP:-8}" BASELINE_SMOKE=1 BASELINE_LOG_PROMPTS=1 WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=""
unset BASELINE_RESUME_FROM BASELINE_ACT_CKPT BASELINE_TEST_ROWS BASELINE_TEST_LONGEST SLURM_JOB_ID
: "${PACT_WORK_DIR:=$B/../data}"
W="$PACT_WORK_DIR/rspo_tests/toy_$TASK"; rm -rf -- "${W:?}"; mkdir -p "$W"
SNAP=$(python -c "import sys; sys.path.insert(0, '$B/common'); import model_load; print(model_load.snapshot_path())")
source "$B/rspo/configs/$TASK.sh"
OVR=(--max_steps 5 --save_steps 1 --max_completion_length 32 --block_length 32 --diffusion_steps 4 --bf16 false
     --report_to none --use_cpu true --logging_steps 1 --dataloader_num_workers 0 ${TOY_EXTRA:-})   # TOY_EXTRA: e.g. '--rspo_K 1' (Sudoku: login-node memory)
ARGS0=("${OFFICIAL_ARGS[@]}" --model_path "$SNAP" "${REPRO_ARGS[@]}" "${OVR[@]}")
printf '%s\n' "${ARGS0[@]}" --output_dir /tmp/unused > "$W/args.txt"
run() {  # run <tag> <outdir>
  local tag=$1 out=$2
  ARGS=("${ARGS0[@]}" --run_name "toy-$tag" --output_dir "$out")
  ( cd "$B/rspo/repro" && torchrun --nproc_per_node 2 --master_port $((20000 + RANDOM % 20000)) "$T/toy_entry_rspo.py" "${ARGS[@]}" ) \
    > "$W/$tag.log" 2>&1
  echo "[toy] $tag exit=$? (log $W/$tag.log)"
}
export T_REWARD_JITTER=1
T_ROWS=8 T_LOG="$W/A" T_DUMP="$W/A_dump" T_DUMP_STEP=2 run A "$W/A"
mkdir -p "$W/B"; command cp -r "$W/A/checkpoint-3" "$W/B/"
BASELINE_RESUME_FROM="$W/B/checkpoint-3" T_ROWS=8 T_LOG="$W/B" run B "$W/B"
G=$(printf '%s\n' "${OFFICIAL_ARGS[@]}" | grep -A1 -x -- --num_generations | tail -1)   # 6, MATH 16
python "$T/check_toy.py" --work "$W" --mu 1 --rounds 5 --resume_round 3 --accum 2 --nproc 2 --G "$G"
python "$T/check_grad_sync_rspo.py" --work "$W" --accum 2 --nproc 2 --task "$TASK"
