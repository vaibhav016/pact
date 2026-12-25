"""Reward parity through MAPG's own reward call site, on >= 2,000 real completions per task.

  main venv (PACT):  python test_mapg_parity.py --mode ref  --task <t>  -> $BASELINE_DATA_DIR/parity_ref_mapg_<t>.json
  venv_d1:           python test_mapg_parity.py --mode mapg --task <t>  -> compares, exits 1 on any mismatch

Completions: PACT's own eval samples for the task (base model + early/middle/late PACT checkpoints, @256 and @512) plus the
adversarial strings of common/tests/parity_prompts_rewards.py. The reference is PACT's reward components evaluated in PACT's
venv. The MAPG side reproduces map/trainer.py:810-851 line for line: each reward function from map/train.py's task layer
(tasklayer.reward_functions(task, "d1")) is called as reward_func(prompts=..., completions=[[{"role": "assistant", ...}]],
step=..., run_name=..., **reward_kwargs) with reward_kwargs = EVERY dataset column except prompt/completion (as the trainer
builds them), None -> NaN, then the total is rewards_per_func.nansum(dim=1) with TRL's reward_weights (all 1).
PASS iff every component equals factor x PACT exactly (NaN where PACT returns None) and every total equals the nansum of
factor x PACT; also checks MAPG's official maximum equals the d1-family maximum the factor uses.
"""
import argparse
import ast
import hashlib
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(HERE, "..", ".."))
COMMON = os.path.join(B, "common")
sys.path.insert(0, COMMON)
sys.path.insert(0, os.path.join(COMMON, "tests"))
from parity_prompts_rewards import SYNTH, kwargs_for  # noqa: E402

OUT = os.environ.get("BASELINE_DATA_DIR", os.path.join(os.environ.get("PACT_WORK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")), "baseline_data"))
RES = os.path.join(os.environ.get("PACT_WORK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")), "results")
FILES = {
    "gsm8k": ["instruct_base_gsm8k_len256_2node/step-0.json"] +
             [f"dofb-gsm256-lr2e5_ckpts_len256/step-{s}.json" for s in (100, 775, 900)],
    "math": ["instruct_base_math500_len256_2node/step-0.json"] +
            [f"dofb-math256-recipe_ckpts_math500_len256/step-{s}.json" for s in (25, 186, 450, 900)],
    "countdown": ["instruct_base_countdown_len256_2node/step-0.json", "instruct_base_countdown_len512_2node/step-0.json"] +
                 [f"dofb-cd256-lr5e6_ckpts_countdown_len{n}/step-{s}.json" for n in (256, 512) for s in (25, 450, 900)],
    "sudoku": ["instruct_base_sudoku_len256_2node/step-0.json", "instruct_base_sudoku_len512_2node/step-0.json"] +
              [f"dofb-sd256-recipe_ckpts_sudoku_len256/step-{s}.json" for s in (50, 150, 291)] +
              [f"dofb-sd256-recipe_ckpts_sudoku_len512/step-{s}.json" for s in (25, 150, 291)],
}


def fixture(task):
    rows = {"completion": [], "prompt_text": [], "answer": [], "target": [], "nums": [], "puzzle": []}

    def add(c, prompt, true_ans):
        rows["completion"].append(c)
        rows["prompt_text"].append(prompt or "")
        rows["answer"].append(str(true_ans))
        m = re.search(r"Target:\s*(-?\d+)\s*\nNumbers:\s*(\[[^\]]*\])", prompt or "")
        rows["target"].append(int(m.group(1)) if m else 0)
        rows["nums"].append(ast.literal_eval(m.group(2)) if m else [])
        p = re.search(r"Puzzle:\s*(\d{16})", prompt or "")
        rows["puzzle"].append(p.group(1) if p else "0" * 16)

    files = [os.path.join(RES, f) for f in FILES[task]]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        raise SystemExit(f"missing fixture files: {missing}")
    for f in files:
        for r in json.load(open(f))["samples"]:
            add(r["completion"], r["prompt"], r["true_ans"])
    ref_prompt = {"gsm8k": "q", "math": "q", "countdown": "Target: 23\nNumbers: [30, 100, 93]",
                  "sudoku": "Puzzle: 0310200404001043"}[task]
    ref_ans = {"gsm8k": "18", "math": "\\frac{1}{2}", "countdown": "23", "sudoku": "4312213434211243"}[task]
    for s in SYNTH[task]:
        add(s, ref_prompt, ref_ans)
    return rows, files


def official_max_check(task):
    """MAPG's own reward functions (upstream map/reward_func.py) at their best case vs tasklayer.OFFICIAL_MAX['d1']."""
    import tasklayer
    sys.path.insert(0, os.path.join(B, "mapg", "upstream"))
    from map import reward_func as rf
    if task == "gsm8k":
        # candidates: strict layout (newlines inside the tags) and soft layout (no newline inside <reasoning>): the soft regex
        # has no re.DOTALL, so no single completion satisfies both -> reachable 3.5 vs nominal (sum of component maxima) 4.0
        cands = ["<reasoning>\nx\n</reasoning>\n<answer>\n42\n</answer>\n", "<reasoning>x</reasoning>\n<answer>\n42\n</answer>\n",
                 "<reasoning>x</reasoning><answer>42</answer>", "42"]
        fns = (rf.xmlcount_reward_func, rf.soft_format_reward_func, rf.strict_format_reward_func, rf.int_reward_func,
               rf.correctness_reward_func)
        table = [[f(prompts=[None], completions=[[{"content": c}]], answer=["42"])[0] for f in fns] for c in cands]
        nominal = sum(max(col) for col in zip(*table))
        reachable = max(sum(row) for row in table)
    elif task == "math":
        c = [[{"content": "<reasoning>\nx\n</reasoning>\n<answer>\n\\boxed{42}\n</answer>"}]]
        corr = rf.correctness_reward_func_math(prompts=[None], completions=c, answer=["\\boxed{42}"])[0]
        fmt = rf.boxed_and_answer_tags_format_reward(prompts=[None], completions=c, answer=["\\boxed{42}"])[0]
        # math500_utils.boxed_in_answer tests '"\boxed" in r' = backspace + 'oxed' (the d1-family escape quirk): the 1.0 branch
        # needs a literal backspace, so a real "\boxed{}" earns 0.5 -> reachable 2.75, nominal 2.0 + 0.5 x (1.0 + 1.0) = 3.0
        c_bs = [[{"content": "<answer>\x08oxed</answer>"}]]
        fmt_nominal = rf.boxed_and_answer_tags_format_reward(prompts=[None], completions=c_bs, answer=["x"])[0]
        reachable, nominal = corr + fmt, corr + fmt_nominal
    else:  # MAPG ships no Countdown/Sudoku reward; paper App. B follows d1/SPG (countdown 1.0 / 0.1 / 0, sudoku cell fraction)
        return True, {"task": task, "mapg_reward": "none shipped (declared extension: d1/SPG reward, max 1.0)",
                      "d1_family_max": tasklayer.OFFICIAL_MAX["d1"][task]}
    ok = math.isclose(nominal, tasklayer.OFFICIAL_MAX["d1"][task])
    return ok, {"task": task, "mapg_nominal_max": nominal, "mapg_reachable_max": reachable,
                "d1_family_max": tasklayer.OFFICIAL_MAX["d1"][task]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["ref", "mapg"])
    ap.add_argument("--task", required=True, choices=sorted(FILES))
    a = ap.parse_args()
    os.environ.setdefault("CD_SIGN_CREDIT", "0.0")
    rows, files = fixture(a.task)
    keys = kwargs_for(a.task, None)
    fx_sha = hashlib.sha256(json.dumps([rows["completion"], {k: rows[k] for k in keys}]).encode()).hexdigest()
    import tasklayer
    names = [c[0] for c in tasklayer.PACT_COMPONENTS[a.task]]
    ref_path = os.path.join(OUT, f"parity_ref_mapg_{a.task}.json")

    if a.mode == "ref":
        import importlib.util
        spec = importlib.util.spec_from_file_location("pact_rewards", os.path.join(COMMON, "..", "..", "pact", "rewards.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        vals = {n: getattr(mod, n)(completions=rows["completion"], **{k: rows[k] for k in keys}) for n in names}
        json.dump({"task": a.task, "files": files, "n": len(rows["completion"]), "fixture_sha256": fx_sha, "rewards": vals},
                  open(ref_path, "w"))
        print(f"[ref] {a.task}: {len(rows['completion'])} completions from {len(files)} files -> {ref_path}")
        return

    ref = json.load(open(ref_path))
    if ref["fixture_sha256"] != fx_sha:
        print("FIXTURE MISMATCH"); sys.exit(1)
    import torch
    fns, factor = tasklayer.reward_functions(a.task, "d1")
    n = len(rows["completion"])
    # dataset rows as the trainer sees them: every column of a PACT row (prompt, answer, question / target, nums / puzzle ...)
    inputs = [{"prompt": [{"role": "user", "content": rows["prompt_text"][i]}], "question": rows["prompt_text"][i],
               **{k: rows[k][i] for k in ("answer", "target", "nums", "puzzle")}} for i in range(n)]
    prompts = [x["prompt"] for x in inputs]
    completions = [[{"role": "assistant", "content": c}] for c in rows["completion"]]
    rewards_per_func = torch.zeros(n, len(fns))
    for i, reward_func in enumerate(fns):  # map/trainer.py:811-837
        reward_kwargs = {key: [example[key] for example in inputs] for key in [k for k in inputs[0] if k not in ["prompt", "completion"]]}
        out = reward_func(prompts=prompts, completions=completions, step=0, run_name="/OUT", **reward_kwargs)
        out = [r if r is not None else torch.nan for r in out]
        rewards_per_func[:, i] = torch.tensor(out, dtype=torch.float32)
    total = (rewards_per_func * torch.ones(len(fns)).unsqueeze(0)).nansum(dim=1)  # trainer.py:851, reward_weights = 1
    ok = True
    exp = torch.zeros(n, len(fns))
    for i, name in enumerate(names):
        e = [float("nan") if v is None else float(factor * v) for v in ref["rewards"][name]]
        exp[:, i] = torch.tensor(e, dtype=torch.float32)
        got = rewards_per_func[:, i]
        same = (got == exp[:, i]) | (torch.isnan(got) & torch.isnan(exp[:, i]))
        mism = int((~same).sum())
        ok &= mism == 0
        print(f"reward {name}: factor {factor}, {n} values ({sum(v is None for v in ref['rewards'][name])} None), {mism} mismatches")
    tmis = int((total != exp.nansum(dim=1)).sum())
    ok &= tmis == 0
    print(f"total (nansum, trainer.py:851): {tmis} mismatches; range [{total.min():.4f}, {total.max():.4f}]")
    mok, mres = official_max_check(a.task)
    ok &= mok
    print(f"official max: {json.dumps(mres)} {'OK' if mok else 'MISMATCH'}")
    print(f"MAPG PARITY {a.task}", "PASS" if ok else "FAIL", f"({n} completions, {len(files)} fixture files)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
