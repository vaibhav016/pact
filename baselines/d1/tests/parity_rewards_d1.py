"""Cross-venv prompt-id and reward parity for d1, on a LARGER fixture than common/tests/parity_prompts_rewards.py
(>= 2,000 real completions per task). The comparison logic is that script's, unchanged (imported); only the fixture file
list and the output directory differ, so the shared refs in baseline_data/ are never overwritten.

  main venv (PACT):  python parity_rewards_d1.py --mode ref --task <t>   -> $D1P/parity_ref_<t>.json
  venv_d1:           python parity_rewards_d1.py --mode d1  --task <t>   -> compares, exits 1 on any mismatch
D1P = $PACT_WORK_DIR/baseline_data/d1_parity (holds symlinks to the materialized <task>_train.jsonl).

Fixture per task: PACT's base-model eval samples at 256 and 512, plus every evaluated checkpoint of PACT's own run at 256
and 512 (dofb-* chains), capped at MAX_FILES files, plus the shared adversarial strings. The d1 prompt path
(maybe_apply_chat_template -> tok(text, add_special_tokens=False), diffu_grpo_trainer.py:385-395) is checked on every row.
"""
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common", "tests"))
import parity_prompts_rewards as P  # noqa: E402

D1P = os.path.join(os.environ.get("PACT_WORK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")), "baseline_data", "d1_parity")
SRC = {  # task -> result dirs (base first), all under $PACT_WORK_DIR/results
    "gsm8k": ["instruct_base_gsm8k_len256_2node", "dofb-gsm256-lr2e5_ckpts_len256"],
    "math": ["instruct_base_math500_len256_2node", "instruct_base_math500_len512_2node", "dofb-math256-recipe_ckpts_math500_len256"],
    "countdown": ["instruct_base_countdown_len256_2node", "instruct_base_countdown_len512_2node",
                  "dofb-cd256-lr5e6_ckpts_countdown_len256", "dofb-cd256-lr5e6_ckpts_countdown_len512"],
    "sudoku": ["instruct_base_sudoku_len256_2node", "instruct_base_sudoku_len512_2node",
               "dofb-sd256-recipe_ckpts_sudoku_len256", "dofb-sd256-recipe_ckpts_sudoku_len512"],
}
TARGET = 2400  # completions per task (real samples), at least


def files_for(task):
    out, n = [], 0
    for d in SRC[task]:
        steps = sorted(glob.glob(os.path.join(P.RES, d, "step-*.json")), key=lambda f: int(re.search(r"step-(\d+)", f).group(1)))
        out.append(steps)
    # interleave: base files first, then checkpoints spread over the run until TARGET real completions
    chosen = [s[0] for s in out if s and "instruct_base" in s[0]]
    pool = [f for s in out for f in s if "instruct_base" not in f]
    import json
    for f in chosen:
        n += len(json.load(open(f))["samples"])
    stride = max(1, len(pool) // 24)
    for f in pool[::stride] + [f for i, f in enumerate(pool) if i % stride]:
        if n >= TARGET:
            break
        chosen.append(f)
        n += len(json.load(open(f))["samples"])
    return chosen


def fixture(task):
    files = files_for(task)
    comps, kw = [], {"answer": [], "target": [], "nums": [], "puzzle": []}
    import ast
    import json

    def add(c, prompt, true_ans):
        comps.append(c)
        kw["answer"].append(str(true_ans))
        m = re.search(r"Target:\s*(-?\d+)\s*\nNumbers:\s*(\[[^\]]*\])", prompt or "")
        kw["target"].append(int(m.group(1)) if m else 0)
        kw["nums"].append(ast.literal_eval(m.group(2)) if m else [])
        p = re.search(r"Puzzle:\s*(\d{16})", prompt or "")
        kw["puzzle"].append(p.group(1) if p else "0" * 16)
    for f in files:
        for r in json.load(open(f))["samples"]:
            add(r["completion"], r["prompt"], r["true_ans"])
    ref_prompt = {"gsm8k": "q", "math": "q", "countdown": "Target: 23\nNumbers: [30, 100, 93]",
                  "sudoku": "Puzzle: 0310200404001043"}[task]
    ref_ans = {"gsm8k": "18", "math": "\\frac{1}{2}", "countdown": "23", "sudoku": "4312213434211243"}[task]
    for s in P.SYNTH[task]:
        add(s, ref_prompt, ref_ans)
    print(f"[d1-parity] {task}: {len(files)} result files, {len(comps)} completions ({len(P.SYNTH[task])} synthetic)", flush=True)
    return comps, kw, files


if __name__ == "__main__":
    os.makedirs(D1P, exist_ok=True)
    for t in SRC:
        link = os.path.join(D1P, f"{t}_train.jsonl")
        if not os.path.exists(link):
            os.symlink(os.path.join(P.OUT, f"{t}_train.jsonl"), link)
    P.OUT = D1P
    P.fixture = fixture
    P.main()
