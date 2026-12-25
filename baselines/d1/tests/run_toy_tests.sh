#!/bin/bash
# run_toy_tests.sh — CPU/gloo integration tests of the REAL d1 repro entry on a tiny LLaDA (CPU, d1 stack).
#   bash baselines/d1/tests/run_toy_tests.sh [TASK=gsm8k]
# A  uninterrupted: 2 processes (gloo), official per_device 6 / accum 2 / G 6 (-> 4 prompts per round), mu=3, 5 rounds,
#    a checkpoint every round, on the D1T_ROWS=8 shortest PACT rows (-> 2 rounds per epoch: rounds 1-2 epoch 0, 3-4 epoch 1,
#    5 epoch 2). Logs every generation and loss, dumps optimizer step 2 (inputs, weights, synced pre-clip grads; step 0 runs at LR 0 under constant_with_warmup and step 1 at LR/6, so step 2 is the first with nonzero LoRA-B and hence nonzero LoRA-A gradients).
#    Rewards carry a deterministic test-only jitter (D1T_REWARD_JITTER, toy_entry.py) so advantages are nonzero.
# B  resume: a copy of A/checkpoint-9 (end of round 3, inside epoch 1) continued to round 5 (crosses into epoch 2).
# Then check_toy.py compares A and B and recomputes step 2's gradient by hand (check_grad_sync.py).
# Test-only overrides (scaled for CPU memory; the real geometry is covered by dryrun_resolve_d1.py and
# test_sampler_epochs_d1.py): mu 3, completion 32 tokens (1 block of 32, 4 diffusion steps), fp32 tiny model, no bf16,
# no wandb, torch DDP over gloo instead of DeepSpeed ZeRO-2.
for kv in "$@"; do export "$kv"; done
TASK="${TASK:-gsm8k}"
B="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; T="$B/d1/tests"
# run inside the d1 stack (baselines/requirements-d1.txt), activated by the caller
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 BASELINE_SMOKE=1 BASELINE_LOG_PROMPTS=1 WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=""
unset BASELINE_RESUME_FROM BASELINE_ACT_CKPT BASELINE_TEST_ROWS BASELINE_TEST_LONGEST SLURM_JOB_ID
W="${PACT_WORK_DIR:-$B/../data}/d1_tests/toy_$TASK"; rm -rf "$W"; mkdir -p "$W"
SNAP=$(python -c "import sys; sys.path.insert(0, '$B/common'); import model_load; print(model_load.snapshot_path())")
source "$B/d1/configs/$TASK.sh"
MU_T=3
OVR=(--num_iterations $MU_T --max_steps $((5 * MU_T)) --save_steps $MU_T --max_completion_length 32 --block_length 32
     --diffusion_steps 4 --bf16 false --report_to none --use_cpu true --logging_steps 1 --dataloader_num_workers 0)
run() {  # run <tag> <outdir>
  local tag=$1 out=$2
  ARGS=("${OFFICIAL_ARGS[@]}" --model_path "$SNAP" --run_name "toy-$tag" --output_dir "$out" "${REPRO_ARGS[@]}" "${OVR[@]}")
  ( cd "$B/d1/repro" && torchrun --nproc_per_node 2 --master_port $((20000 + RANDOM % 20000)) "$T/toy_entry.py" "${ARGS[@]}" ) \
    > "$W/$tag.log" 2>&1
  echo "[toy] $tag exit=$? (log $W/$tag.log)"
}
export D1T_REWARD_JITTER=1
D1T_ROWS=8 D1T_LOG="$W/A" D1T_DUMP="$W/A_dump" D1T_DUMP_STEP=2 run A "$W/A"
mkdir -p "$W/B"; command cp -r "$W/A/checkpoint-$((3 * MU_T))" "$W/B/"
BASELINE_RESUME_FROM="$W/B/checkpoint-$((3 * MU_T))" D1T_ROWS=8 D1T_LOG="$W/B" run B "$W/B"
python "$T/check_toy.py" --work "$W" --mu $MU_T --rounds 5 --resume_round 3 --accum 2 --nproc 2 --G 6
python "$T/check_grad_sync.py" --work "$W" --mu $MU_T --accum 2 --nproc 2 --task "$TASK"
