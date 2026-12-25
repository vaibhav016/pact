#!/bin/bash
# run_all_cpu_tests.sh — every RSPO CPU test on CPU (d1 stack); outputs in tests/outputs/. No Slurm.
#   bash baselines/rspo/tests/run_all_cpu_tests.sh
B="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; T="$B/rspo/tests"; O="$T/outputs"; mkdir -p "$O"
# run inside the d1 stack (baselines/requirements-d1.txt), activated by the caller
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8
F='warn|pkg_resources|accelerator.py|nvml|from pkg'
python "$T/test_rspo_equations.py" 2>&1 | grep -v -i -E "$F" > "$O/test_rspo_equations.out"; echo "equations: $(tail -1 "$O/test_rspo_equations.out")"
python "$T/test_rspo_tiny.py" 2>&1 | grep -v -i -E "$F" > "$O/test_rspo_tiny.out"; echo "tiny: $(tail -1 "$O/test_rspo_tiny.out")"
for t in gsm8k math countdown sudoku; do
  python "$T/dryrun_resolve_rspo.py" --task $t > "$O/dryrun_$t.json" 2> "$O/dryrun_$t.err"; echo "dryrun $t: $(tail -1 "$O/dryrun_$t.json")"
  python "$T/parity_rewards_rspo.py" --mode d1 --task $t 2>&1 | grep -E "rspo-parity|completions|prompt ids|reward |PARITY" > "$O/parity_rewards_$t.out"
  echo "parity $t: $(tail -1 "$O/parity_rewards_$t.out")"
done
for t in gsm8k countdown math; do
  bash "$T/run_toy_tests.sh" TASK=$t > "$O/run_toy_$t.out" 2>&1
  echo "toy $t: $(grep -c '^PASS' "$O/run_toy_$t.out") PASS, $(grep -c '^FAIL' "$O/run_toy_$t.out") FAIL; $(grep -E 'TOY CHECKS|GRAD SYNC' "$O/run_toy_$t.out" | tr '\n' ' ')"
done
echo "toy sudoku: not run (login-node SIGKILL, the 2-process toy run on 1,069-token prompts was killed by the login node memory limit; run run_toy_tests.sh TASK=sudoku on a larger machine)"
