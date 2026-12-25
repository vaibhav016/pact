"""Reward + prompt-id parity for RSPO's reward scale (USER 2026-10-09: factor = 1 / PACT_MAX on every task).
Reuses baselines/d1/tests/parity_rewards_d1.py (fixture of >= 2,400 real completions per task; read-only there) and the
comparison logic of common/tests/parity_prompts_rewards.py unchanged; the only difference is that the reward family is the
one rspo_train.py registers (repro/diffu-grpo/rspo_tasklayer.py), so the factor under test is the factor the run uses.
  venv_d1:  python parity_rewards_rspo.py --mode d1 --task <t>     (refs from the PACT venv already in $D1P)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(B, "common", "tests"))
sys.path.insert(0, os.path.join(B, "common"))
sys.path.insert(0, os.path.join(B, "d1", "tests"))
sys.path.insert(0, os.path.join(HERE, "..", "repro", "diffu-grpo"))
import parity_prompts_rewards as P  # noqa: E402
import parity_rewards_d1 as D  # noqa: E402
import tasklayer  # noqa: E402
import rspo_tasklayer  # noqa: E402

FAMILY = rspo_tasklayer.register(tasklayer)
_orig = tasklayer.reward_functions


def _rspo_family(task, family, none_to_nan=False):
    if family != "d1":
        raise RuntimeError(f"unexpected family {family}")
    return _orig(task, FAMILY, none_to_nan)


if __name__ == "__main__":
    tasklayer.reward_functions = _rspo_family
    print(f"[rspo-parity] reward family {FAMILY}: factors " +
          ", ".join(f"{t} {tasklayer.reward_factor(t, FAMILY)}" for t in tasklayer.PACT_MAX), flush=True)
    P.OUT = D.D1P
    P.fixture = D.fixture
    P.main()
