# [BASELINE-REPRO] D-LAUNCH: script entry for the shared launcher (baselines/run_baseline.sh takes a script path).
# Equivalent to the official `accelerate launch --module map.train` (scripts/train_gsm8k.sh): runs map/train.py as
# __main__ with the package context its relative imports need. Run from the repro root (the launchers cd there).
import runpy

if __name__ == "__main__":
    runpy.run_module("map.train", run_name="__main__", alter_sys=True)
