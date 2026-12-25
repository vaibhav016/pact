"""PACT's task layer for the baseline trainers (imported inside the baseline venvs).

User decisions 2026-09-13: baselines train on PACT's datasets, prompts, order and reward components; each reward component
is multiplied by a per-task constant so that the maximum total reward equals the maximum of the official code's reward.

  load_train_rows(task)            -> datasets.Dataset with exactly the rows PACT trained on (materialize_data.py output),
                                      sha256-verified against its meta file. Columns: prompt (chat messages), answer, question...
  reward_functions(task, family)   -> PACT's reward components for `task`, wrapped for the trainers' call convention:
                                      completions arrive as [[{"role": "assistant", "content": text}], ...] (TRL
                                      conversational format used by SPG/wd1/DMPO/DTM) or plain strings; PACT's functions take
                                      plain strings. Output = factor * PACT value; None stays None (TRL -> NaN; DTM wrapper
                                      maps None -> NaN itself because it calls torch.tensor on the list).
"""
import functools
import hashlib
import importlib.util
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TASKLAYER = os.path.join(HERE, "..", "..", "pact")
DATA_DIR = os.environ.get("BASELINE_DATA_DIR", os.path.join(HERE, "..", "..", "data", "baseline_data"))

# PACT reward components per task (pact/utils.py get_reward_functions) with each component's (min, max), read from
# pact/rewards.py:
#   GSM8K / MATH : thinking_format 0|0.5, answer_format 0|0.5, correctness 0|3.0              -> max 4.0
#   Countdown    : countdown_format in [-0.5, 1.0] (-0.5 for >1 '=', +1/3 x3; None on parse error),
#                  countdown_correctness 0|3.0 (CD_SIGN_CREDIT must be 0: PACT's runs used 0)  -> max 4.0
#   Sudoku       : sudoku_format in [0, 1.0] (0.25+0.25+0.5), sudoku_correctness 3.0 * cell fraction -> max 4.0
PACT_COMPONENTS = {
    "gsm8k": [("thinking_format_reward", 0.0, 0.5), ("answer_format_reward", 0.0, 0.5), ("correctness_reward", 0.0, 3.0)],
    "math": [("thinking_format_reward", 0.0, 0.5), ("answer_format_reward", 0.0, 0.5), ("correctness_reward", 0.0, 3.0)],
    "countdown": [("countdown_format_reward", -0.5, 1.0), ("countdown_correctness_reward", 0.0, 3.0)],
    "sudoku": [("sudoku_format_reward", 0.0, 1.0), ("sudoku_correctness_reward", 0.0, 3.0)],
}
PACT_MAX = {t: sum(hi for _, _lo, hi in comps) for t, comps in PACT_COMPONENTS.items()}

# Official reward maxima (verified in the pinned upstream reward_func.py files; see each method's RECIPE.md).
#   d1 family (SPG, wd1, DMPO) GSM8K: xmlcount 4x0.125 + soft 0.5 + strict 0.5 + int 0.5 + correctness 2.0 = 4.0
#   d1 family MATH: boxed/answer-tag format up to 1.0 + correctness 2.0 = 3.0 (user 2026-09-13: nominal 3.0 for all three,
#     although the SPG/wd1 escape bug caps their reachable maximum at 2.75)
#   d1 family Countdown: countdown_reward_func 1.0 / 0.1 / 0;  Sudoku: fraction of empty cells correct, max 1.0
#   DTM: Countdown 1.0 (dtm/reward_func.py:32-58), Sudoku 2.0 (:70-82); GSM8K and MATH have no code, paper App. D.1 -> 2.5 and 1.375 [PROVISIONAL]
OFFICIAL_MAX = {
    "d1": {"gsm8k": 4.0, "math": 3.0, "countdown": 1.0, "sudoku": 1.0},
    "dtm": {"gsm8k": 2.5, "math": 1.375, "countdown": 1.0, "sudoku": 2.0},
    # ESPO @b5f2dac4 espo/rewards.py: one component per task, each max 1.0 (gsm8k :211-238, math :386-413,
    #   countdown compute_score score=1.0 :266, sudoku fraction of empty cells :355). Added 2026-11-07.
    "espo": {"gsm8k": 1.0, "math": 1.0, "countdown": 1.0, "sudoku": 1.0},
    # JustGRPO @1a2fddb5 data/math.py: +1 correct / -1 incorrect (reward_gsm8k, reward_MATH), max 1.0; Countdown/Sudoku
    #   are the declared extension and use the same maximum. Group z-scored advantages make the scale immaterial. Added 2026-11-07.
    "justgrpo": {"gsm8k": 1.0, "math": 1.0, "countdown": 1.0, "sudoku": 1.0},
}


def reward_factor(task, family):
    return OFFICIAL_MAX[family][task] / PACT_MAX[task]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_train_rows(task):
    from datasets import Dataset
    jpath = os.path.join(DATA_DIR, f"{task}_train.jsonl")
    meta = json.load(open(os.path.join(DATA_DIR, f"{task}_train.meta.json")))
    got = _sha256(jpath)
    if got != meta["jsonl_sha256"]:
        raise RuntimeError(f"{jpath}: sha256 {got} != meta {meta['jsonl_sha256']}")
    rows = [json.loads(line) for line in open(jpath)]
    if len(rows) != meta["num_rows"]:
        raise RuntimeError(f"{jpath}: {len(rows)} rows != meta {meta['num_rows']}")
    rows = _test_subset(rows, meta)
    return Dataset.from_list(rows), meta


def _test_subset(rows, meta):
    """TEST-ONLY row subsets (resume / memory tests). Refused unless BASELINE_SMOKE=1; never used by a full run.
      BASELINE_TEST_ROWS=k     keep the first k rows (small epochs, so a resume can be tested across an epoch boundary)
      BASELINE_TEST_LONGEST=k  keep the k rows with the longest chat-templated prompts (worst-case memory probe)"""
    k_rows, k_long = os.environ.get("BASELINE_TEST_ROWS"), os.environ.get("BASELINE_TEST_LONGEST")
    if not (k_rows or k_long):
        return rows
    if os.environ.get("BASELINE_SMOKE") != "1":
        raise RuntimeError("[tasklayer] BASELINE_TEST_ROWS/BASELINE_TEST_LONGEST are test-only and require BASELINE_SMOKE=1")
    if k_rows:
        rows = rows[: int(k_rows)]
        tag = f"first {k_rows} rows"
    else:
        from transformers import AutoTokenizer
        import model_load
        tok = AutoTokenizer.from_pretrained(model_load.snapshot_path(), trust_remote_code=True)
        lens = [len(tok.apply_chat_template(r["prompt"], add_generation_prompt=True)) for r in rows]
        order = sorted(range(len(rows)), key=lambda i: -lens[i])[: int(k_long)]
        rows = [rows[i] for i in order]
        tag = f"{k_long} longest prompts ({lens[order[-1]]}-{lens[order[0]]} tokens)"
    meta["test_subset"] = tag
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"[tasklayer] TEST SUBSET ACTIVE: {tag} -> {len(rows)} rows", flush=True)
    return rows


def _load_pact_rewards_module():
    path = os.path.join(TASKLAYER, "rewards.py")
    spec = importlib.util.spec_from_file_location("pact_rewards", path)  # unique name: repos ship their own reward_func/utils
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _text(c):
    if isinstance(c, str):
        return c
    if isinstance(c, list) and len(c) == 1 and isinstance(c[0], dict) and c[0].get("role") == "assistant":
        return c[0]["content"]
    raise TypeError(f"unexpected completion format: {type(c)} {str(c)[:200]}")


def reward_functions(task, family, none_to_nan=False):
    if task == "countdown" and float(os.environ.get("CD_SIGN_CREDIT", "0.0")) != 0.0:
        raise RuntimeError("[tasklayer] CD_SIGN_CREDIT is set; PACT's Countdown runs used the plain reward (0.0)")
    mod = _load_pact_rewards_module()
    factor = reward_factor(task, family)
    fns = []
    fns_first = [getattr(mod, PACT_COMPONENTS[task][0][0])]
    for name, comp_min, comp_max in PACT_COMPONENTS[task]:
        fn = getattr(mod, name)

        def make(fn=fn, comp_min=comp_min, comp_max=comp_max):
            @functools.wraps(fn)  # keeps __name__, which TRL uses for per-component logging
            def wrapped(prompts=None, completions=None, **kwargs):
                texts = [_text(c) for c in completions]
                if os.environ.get("BASELINE_LOG_PROMPTS") == "1" and fn is fns_first[0]:
                    _log_prompts(prompts, kwargs)
                out = fn(completions=texts, **kwargs)
                if len(out) != len(texts):
                    raise RuntimeError(f"{fn.__name__}: {len(out)} rewards for {len(texts)} completions")
                res = []
                for r in out:
                    if r is None:
                        res.append(float("nan") if none_to_nan else None)
                        continue
                    r = float(r)
                    if not (comp_min - 1e-9 <= r <= comp_max + 1e-9):
                        raise RuntimeError(f"{fn.__name__} returned {r}, outside PACT's range [{comp_min}, {comp_max}]")
                    res.append(factor * r)
                return res
            return wrapped
        fns.append(make())
    return fns, factor


def _log_prompts(prompts, kwargs):
    """TEST-ONLY: one line per reward call (= per generated micro-batch) with the questions' hashes, so a resumed run's
    prompt sequence can be compared with an uninterrupted run. Uses the `question` column when present (GSM8K), else the
    user turn of each prompt."""
    qs = kwargs.get("question") or [p[-1]["content"] if isinstance(p, list) else str(p) for p in (prompts or [])]
    hs = [hashlib.sha1(q.encode()).hexdigest()[:10] for q in qs]
    print(f"[prompts] rank {os.environ.get('RANK', '0')} step {kwargs.get('step')} n {len(hs)} q {','.join(hs)}", flush=True)


def describe(task, family):
    return {"task": task, "family": family, "factor": reward_factor(task, family), "pact_max": PACT_MAX[task],
            "official_max": OFFICIAL_MAX[family][task], "components": PACT_COMPONENTS[task],
            "rewards_py_sha256": _sha256(os.path.join(TASKLAYER, "rewards.py"))}


if __name__ == "__main__":
    for fam in OFFICIAL_MAX:
        for t in OFFICIAL_MAX[fam]:
            print(describe(t, fam))
    assert math.isclose(reward_factor("gsm8k", "d1"), 1.0)
