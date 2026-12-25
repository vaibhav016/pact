"""Reward parity for DTM on >= 2,000 real completions per task, through DTM's OWN reward call path.

  main venv (PACT):  python parity_dtm.py --mode ref --task {gsm8k,math,countdown,sudoku}  -> $OUT/parity_dtm_ref_<task>.json
  venv_dtm:          python parity_dtm.py --mode dtm --task ...                           -> compares, exits 1 on mismatch

Fixture: PACT's own eval completions for the task (untuned base + PACT checkpoints spanning training) plus the adversarial
strings of common/tests/parity_prompts_rewards.py; kwargs parsed from each eval prompt by that script's fixture().
ref: PACT's reward components (pact/rewards.py) called directly, raw values.
dtm: the reward functions train.py hands to DTMModule (tasklayer.reward_functions(task, "dtm", none_to_nan=True), with the
     MATH maximum registered by importing dtm.train), called exactly as lightning_module._update_buffer (:650-666) calls them:
     one prompt row per completion carrying EVERY non-prompt column of a training row (columns from <task>_train.meta.json;
     columns the eval fixture does not determine are filled with a training row's values), completions in TRL conversational
     form, then torch.tensor(scores).clamp(min=0) per component and nansum over components (_tm_step).
Checks: per component, value == factor x PACT value exactly (None -> NaN); and the summed DTM reward equals
sum_c max(0, factor x PACT_c) with NaN components dropped (documents the official clamp on PACT's negative Countdown format).
Prompt-token parity (DTM's tokenization path vs PACT's apply_chat_template on every training row) is
common/tests/parity_prompts_rewards.py --mode dtm, run for all four tasks (MATH via --register-math here).
"""
import argparse
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(os.path.dirname(HERE))
COMMON = os.path.join(B, "common")
sys.path.insert(0, COMMON)
sys.path.insert(0, os.path.join(COMMON, "tests"))
OUT = os.path.join(os.environ.get("PACT_WORK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")), "baseline_data")
STEPS = {"gsm8k": (775,), "math": (25, 186, 900), "countdown": (25, 100, 200, 300, 450, 600, 900),
         "sudoku": (50, 100, 150, 175, 200, 250, 291)}


def build_fixture(task):
    import parity_prompts_rewards as P
    P.FIXTURES[task] = P.FIXTURES[task][:2] + (STEPS[task],)
    comps, kw, files = P.fixture(task)
    keys = P.kwargs_for(task, kw)
    return comps, {k: kw[k] for k in keys}, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["ref", "dtm", "register-math-prompt-parity"])
    ap.add_argument("--task", required=True, choices=sorted(STEPS))
    a = ap.parse_args()
    os.environ.setdefault("CD_SIGN_CREDIT", "0.0")

    if a.mode == "register-math-prompt-parity":   # run the common prompt-id parity in dtm mode with the DTM MATH max known
        sys.path.insert(0, os.path.join(B, "dtm", "repro"))
        import dtm.train  # noqa: F401  (registers tasklayer.OFFICIAL_MAX["dtm"]["math"])
        import parity_prompts_rewards as P
        sys.argv = ["x", "--mode", "dtm", "--task", a.task]
        return P.main()

    comps, kw, files = build_fixture(a.task)
    fx_sha = hashlib.sha256(json.dumps([comps, kw]).encode()).hexdigest()
    import tasklayer
    names = [c[0] for c in tasklayer.PACT_COMPONENTS[a.task]]
    if a.mode == "ref":
        import importlib.util
        spec = importlib.util.spec_from_file_location("pact_rewards", os.path.join(COMMON, "..", "..", "pact", "rewards.py"))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        vals = {n: getattr(mod, n)(completions=comps, **kw) for n in names}
        json.dump({"task": a.task, "files": files, "n": len(comps), "fixture_sha256": fx_sha, "rewards": vals},
                  open(os.path.join(OUT, f"parity_dtm_ref_{a.task}.json"), "w"))
        print(f"[parity-dtm ref] {a.task}: {len(comps)} completions from {len(files)} files")
        return

    import torch
    sys.path.insert(0, os.path.join(B, "dtm", "repro"))
    import dtm.train  # noqa: F401
    ref = json.load(open(os.path.join(OUT, f"parity_dtm_ref_{a.task}.json")))
    if ref["fixture_sha256"] != fx_sha:
        print("FIXTURE MISMATCH"); sys.exit(1)
    fns, factor = tasklayer.reward_functions(a.task, "dtm", none_to_nan=True)
    meta = json.load(open(os.path.join(OUT, f"{a.task}_train.meta.json")))
    row0 = json.loads(open(os.path.join(OUT, f"{a.task}_train.jsonl")).readline())
    # one "training row" per completion, with every non-prompt column of the real rows (DTM passes them all as kwargs)
    data_keys = [c for c in meta["columns"] if c != "prompt"]
    reward_kwargs = {k: [] for k in data_keys}
    for i in range(len(comps)):
        for k in data_keys:
            reward_kwargs[k].append(kw[k][i] if k in kw else row0[k])
    missing = [k for k in kw if k not in data_keys]
    if missing:
        print(f"fixture kwargs {missing} are not training-row columns {data_keys}"); sys.exit(1)
    conv = [[{"role": "assistant", "content": c}] for c in comps]
    prompts = [row0["prompt"]] * len(comps)
    ok = True
    per = torch.zeros(len(comps), len(fns))
    for j, (fn, name) in enumerate(zip(fns, names)):
        scores = fn(prompts=prompts, completions=conv, **reward_kwargs)
        mism = 0
        for g, e in zip(scores, ref["rewards"][name]):
            mism += not ((isinstance(g, float) and math.isnan(g)) if e is None else (g == factor * e))
        n_none = sum(e is None for e in ref["rewards"][name])
        n_neg = sum(1 for e in ref["rewards"][name] if e is not None and e < 0)
        print(f"reward {name}: factor {factor}, {len(scores)} values ({n_none} None->NaN, {n_neg} negative before clamp), "
              f"{mism} mismatches")
        ok &= mism == 0 and len(scores) == len(comps)
        per[:, j] = torch.tensor(scores, dtype=torch.float32).clamp(min=0.0)   # lightning_module.py:666
    total = torch.nansum(per, dim=1)                                            # _tm_step: nansum of weighted components
    exp = torch.tensor([sum(max(0.0, factor * ref["rewards"][n][i]) for n in names if ref["rewards"][n][i] is not None)
                        for i in range(len(comps))], dtype=torch.float32)
    tmax = float(total.max())
    max_rwd = factor * tasklayer.PACT_MAX[a.task]
    print(f"summed DTM reward: max |dtm - expected| {float((total - exp).abs().max()):.2e}; range [{float(total.min()):.4f}, "
          f"{tmax:.4f}] (official max {max_rwd}); mean {float(total.mean()):.4f}; reaches max on {int((total - max_rwd).abs().lt(1e-6).sum())}")
    ok &= bool(torch.allclose(total, exp, atol=1e-6)) and tmax <= max_rwd + 1e-6
    print(f"[parity-dtm] {a.task}: {len(comps)} completions from {len(ref['files'])} files ->", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
