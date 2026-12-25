#!/bin/bash
# run_all_cpu_tests.sh — every DAM CPU test on CPU (d1 stack); outputs in tests/outputs/. No Slurm.
#   bash baselines/dam/tests/run_all_cpu_tests.sh
B="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; T="$B/dam/tests"; O="$T/outputs"; mkdir -p "$O"
# run inside the d1 stack (baselines/requirements-d1.txt), activated by the caller
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8
F='warn|pkg_resources|accelerator.py|nvml|from pkg'
python "$T/test_dam_equations.py" 2>&1 | grep -v -i -E "$F" > "$O/test_dam_equations.out"; echo "equations: $(tail -1 "$O/test_dam_equations.out")"
python "$T/test_dam_continuation.py" 2>&1 | grep -v -i -E "$F" > "$O/test_dam_continuation.out"; echo "continuation: $(tail -1 "$O/test_dam_continuation.out")"
for t in gsm8k math countdown sudoku; do
  python "$T/dryrun_resolve_dam.py" --task $t > "$O/dryrun_$t.json" 2> "$O/dryrun_$t.err"; echo "dryrun $t: $(tail -1 "$O/dryrun_$t.json")"
  python "$B/d1/tests/parity_rewards_d1.py" --mode d1 --task $t 2>&1 | grep -E "completions|prompt ids|reward |PARITY" > "$O/parity_rewards_$t.out"
  echo "parity $t (DAM uses family d1 unchanged): $(tail -1 "$O/parity_rewards_$t.out")"
done
for t in gsm8k math countdown sudoku; do
  bash "$T/run_toy_tests.sh" TASK=$t > "$O/run_toy_$t.out" 2>&1
  echo "toy $t: $(grep -c '^PASS' "$O/run_toy_$t.out") PASS, $(grep -c '^FAIL' "$O/run_toy_$t.out") FAIL; $(grep -E 'TOY CHECKS|GRAD SYNC' "$O/run_toy_$t.out" | tr '\n' ' ')"
done
