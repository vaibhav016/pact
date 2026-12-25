"""CPU test (venv_d1): common/tests/test_sampler_epochs_hf.py (HF 4.49 epoch/skip loop + SamplerEpochReplay vs the official
uninterrupted order, with accelerate's real wrappers around TRL's RepeatRandomSampler) run on MAPG's geometry:
8 processes x per-device 1 x accum 4, G 4, mu 12, seed 333.
  real-size cases: the four PACT row counts, max_steps 10800 (every run stays inside epoch 0: resume points inside it);
  epoch-crossing cases: 44 and 48 rows (5 and 6 rounds per epoch; 44 % 8 != 0, so TRL's own __len__ over-counts), 60 rounds
  = 12 / 10 epochs, resumes at every real and over-counted epoch boundary +-2 rounds.
    python test_mapg_sampler_epochs.py [--quick]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "common", "tests")))
import test_sampler_epochs_hf as T  # noqa: E402

# name: (rows, per_device, nproc, accum, G, mu, max_steps)
T.CASES = {
    "mapg_gsm8k": (7473, 1, 8, 4, 4, 12, 10800),
    "mapg_math": (7496, 1, 8, 4, 4, 12, 10800),
    "mapg_countdown": (9949, 1, 8, 4, 4, 12, 10800),
    "mapg_sudoku": (20000, 1, 8, 4, 4, 12, 10800),
    "mapg_44rows": (44, 1, 8, 4, 4, 12, 720),
    "mapg_48rows": (48, 1, 8, 4, 4, 12, 720),
}

if __name__ == "__main__":
    T.main()
