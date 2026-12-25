#!/usr/bin/env python3
"""Summarise the per-checkpoint results of scripts/eval_checkpoints.sh and pick the reported checkpoint.

  python scripts/select_best.py outputs/pact-gsm8k/eval_gsm8k_len256 [--mu 1]

The paper evaluates a checkpoint every 25 rollout rounds and reports the best test accuracy among them (for PACT and
for the reproduced baselines alike, as AGRPO, d1, SPG and RSPO do). Ties go to the earliest checkpoint. For baselines
whose trainer counts optimizer steps rather than rounds, pass --mu (inner updates per round) to print rounds.
"""
import argparse
import glob
import json
import os
import re


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir")
    ap.add_argument("--mu", type=int, default=1, help="optimizer steps per rollout round (round = step / mu)")
    args = ap.parse_args()
    rows = []
    for p in glob.glob(os.path.join(args.results_dir, "step-*.json")):
        m = re.search(r"step-(\d+)\.json$", p)
        if not m:
            continue
        with open(p) as f:
            d = json.load(f)
        rows.append((int(m.group(1)), d["final_accuracy"], d["num_correct"], d["num_examples"], d["avg_response_length"]))
    if not rows:
        raise SystemExit(f"no step-*.json in {args.results_dir}")
    rows.sort()
    print(f"{'step':>7} {'round':>6} {'acc %':>7} {'correct':>9} {'avg len':>8}")
    for s, a, c, n, l in rows:
        print(f"{s:7d} {s / args.mu:6.0f} {a:7.2f} {c:4d}/{n:<4d} {l:8.1f}")
    best = max(rows, key=lambda r: (r[1], -r[0]))
    print(f"best: step {best[0]} (round {best[0] / args.mu:.0f}) = {best[1]:.2f}% ({best[2]}/{best[3]}) over {len(rows)} checkpoint(s)")


if __name__ == "__main__":
    main()
