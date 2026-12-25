# [BASELINE-REPRO] RSPO reward scale (USER 2026-10-09): every task's reward normalised to [0, 1], factor = 1 / PACT_MAX, so
# lambda = 0.01 acts on the scale the paper plots (Fig. 2/4 axes <= 1). Registers a reward family "rspo" in
# baselines/common/tasklayer.py's OFFICIAL_MAX at runtime (that file is not edited); everything else of the task layer is
# used unchanged.
FAMILY = "rspo"


def register(tasklayer):
    tasklayer.OFFICIAL_MAX.setdefault(FAMILY, {t: 1.0 for t in tasklayer.PACT_MAX})
    for t, m in tasklayer.PACT_MAX.items():
        f = tasklayer.reward_factor(t, FAMILY)
        if abs(f * m - 1.0) > 1e-12:
            raise RuntimeError(f"[rspo_tasklayer] {t}: factor {f} x PACT max {m} != 1")
    return FAMILY
