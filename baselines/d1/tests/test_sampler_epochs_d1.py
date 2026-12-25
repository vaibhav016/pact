"""CPU test (venv_d1): baselines/common/tests/test_sampler_epochs_hf.py run on the four d1 geometries (unchanged logic).
    python test_sampler_epochs_d1.py [--quick]
d1 crosses an epoch on GSM8K (467 rounds/epoch), MATH (468) and Countdown (621) within 900 rounds; Sudoku (1250) does not.
Geometry: 8 processes x per_device 6 x accum 2, G 6 -> 16 prompts/round; mu 12 (GSM8K, MATH) / 8 (Countdown, Sudoku).
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "common", "tests")))
import test_sampler_epochs_hf as T  # noqa: E402

# name: (rows, per_device, nproc, accum, G, mu, max_steps)
T.CASES = {
    "d1_gsm8k": (7473, 6, 8, 2, 6, 12, 10800),
    "d1_math": (7496, 6, 8, 2, 6, 12, 10800),
    "d1_countdown": (9949, 6, 8, 2, 6, 8, 7200),
    "d1_sudoku": (20000, 6, 8, 2, 6, 8, 7200),
}

if __name__ == "__main__":
    T.main()
