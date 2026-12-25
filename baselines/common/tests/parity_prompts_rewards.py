"""Cross-venv parity: prompt token ids and reward values seen by the baselines vs. PACT's own environment.

  main venv (PACT):  python parity_prompts_rewards.py --mode ref  --task {gsm8k,math,countdown,sudoku}  -> $OUT/parity_ref_<task>.json
  venv_d1:           python parity_prompts_rewards.py --mode d1   --task ...   -> compares against the ref, exits 1 on mismatch
  venv_dtm:          python parity_prompts_rewards.py --mode dtm  --task ...

Prompt ids: PACT tokenizes with tokenizer.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True)
(research agrpo/agrpo_trainer.py:98, dofb_trainer.py:145, eval.py:78 = release pact/). d1-family trainers (TRL @0f88c179) build
maybe_apply_chat_template(example, tok)["prompt"] then tok(text, add_special_tokens=False) (spg_trainer.py:582-593);
DTM builds apply_chat_template(tokenize=False, add_generation_prompt=True) then tok(text, add_special_tokens=False)
(lightning_module.py:583-594). All must produce identical ids for every training row.
Rewards: PACT's reward components on real completions (PACT's own eval samples for that task: base model plus early and
late checkpoints) and adversarial strings; baseline value must equal factor * PACT value exactly (None stays None/NaN).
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
COMMON = os.path.dirname(HERE)
sys.path.insert(0, COMMON)
OUT = os.path.join(os.environ.get("PACT_WORK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")), "baseline_data")
RES = os.path.join(os.environ.get("PACT_WORK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")), "results")

# task -> (base-model result dir, PACT run result dir, steps to sample, component names in PACT order)
FIXTURES = {
    "gsm8k": ("instruct_base_gsm8k_len256_2node", "dofb-gsm256-lr2e5_ckpts_len256", (100, 775, 900)),
    "math": ("instruct_base_math500_len256_2node", "dofb-math256-recipe_ckpts_math500_len256", (25, 186, 900)),
    "countdown": ("instruct_base_countdown_len256_2node", "dofb-cd256-lr5e6_ckpts_countdown_len256", (25, 450, 900)),
    "sudoku": ("instruct_base_sudoku_len256_2node", "dofb-sd256-recipe_ckpts_sudoku_len256", (25, 150, 291)),
}
SYNTH = {
    "gsm8k": ["", "18", "<think>x</think>", "<answer>\\boxed{18}</answer>", "<think>a</think><answer>\\boxed{18}</answer>",
              "<think>a</think>\n<answer>\n\\boxed{1,234}\n</answer>", "<answer>18</answer>",
              "<THINK>a</THINK><ANSWER>\\boxed{18.0}</ANSWER>", "\\boxed{18}", "<answer>\\boxed{\\frac{36}{2}}</answer>"],
    "math": ["", "<think>a</think><answer>\\boxed{\\frac{1}{2}}</answer>", "<answer>\\boxed{0.5}</answer>", "\\boxed{1/2}",
             "<think></think><answer>\\boxed{\\left( 3, \\frac{\\pi}{2} \\right)}</answer>"],
    "countdown": ["", "<answer>30 - 7 = 23</answer>", "<answer>30 - 7 = 23 = 23</answer>", "<answer>foo = bar</answer>",
                  "<think>x</think><answer>(100 - 93) + 30 = 37</answer>", "<answer>100-93+30=37</answer>",
                  "<answer>1 = 99999999999999999999999</answer>"],
    "sudoku": ["", "<answer>1234341221434321</answer>", "<answer>123</answer>", "<answer>12343412214343211</answer>",
               "<think>x</think><answer>\n4312213434211243\n</answer>", "<answer>abcdabcdabcdabcd</answer>"],
}


def fixture(task):
    base, run, steps = FIXTURES[task]
    files = [os.path.join(RES, base, "step-0.json")] + [os.path.join(RES, run, f"step-{s}.json") for s in steps]
    files = [f for f in files if os.path.exists(f)]
    comps, kw = [], {"answer": [], "target": [], "nums": [], "puzzle": []}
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
    for s in SYNTH[task]:
        add(s, ref_prompt, ref_ans)
    return comps, kw, files


def kwargs_for(task, kw):
    return {"gsm8k": ["answer"], "math": ["answer"], "countdown": ["target", "nums"], "sudoku": ["puzzle", "answer"]}[task]


def prompt_ids_digest(ids_list):
    h = hashlib.sha256()
    for ids in ids_list:
        h.update(json.dumps(ids).encode())
    lens = [len(x) for x in ids_list]
    return {"sha256": h.hexdigest(), "n": len(ids_list), "max_len": max(lens), "min_len": min(lens)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["ref", "d1", "dtm"])
    ap.add_argument("--task", default="gsm8k", choices=sorted(FIXTURES))
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(OUT, f"{a.task}_train.jsonl"))]
    prompts = [r["prompt"] for r in rows]
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    snap = snapshot_download("GSAI-ML/LLaDA-8B-Instruct", local_files_only=True)
    tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=True)
    comps, kw, files = fixture(a.task)
    keys = kwargs_for(a.task, kw)
    fx_sha = hashlib.sha256(json.dumps([comps, {k: kw[k] for k in keys}]).encode()).hexdigest()
    os.environ.setdefault("CD_SIGN_CREDIT", "0.0")

    if a.mode == "ref":
        ids = [tok.apply_chat_template(p, add_generation_prompt=True, tokenize=True) for p in prompts]
        import importlib.util
        spec = importlib.util.spec_from_file_location("pact_rewards", os.path.join(COMMON, "..", "..", "pact", "rewards.py"))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        import tasklayer
        names = [c[0] for c in tasklayer.PACT_COMPONENTS[a.task]]
        vals = {n: getattr(mod, n)(completions=comps, **{k: kw[k] for k in keys}) for n in names}
        out = {"task": a.task, "prompt_ids": prompt_ids_digest(ids), "fixture_files": files, "n_completions": len(comps),
               "rewards": vals, "fixture_sha256": fx_sha}
        json.dump(out, open(os.path.join(OUT, f"parity_ref_{a.task}.json"), "w"))
        summary = {n: {"min": min(v for v in vals[n] if v is not None), "max": max(v for v in vals[n] if v is not None),
                       "n_none": sum(v is None for v in vals[n])} for n in names}
        print(json.dumps({k: v for k, v in out.items() if k not in ("rewards",)}, indent=1), json.dumps(summary))
        return

    ref = json.load(open(os.path.join(OUT, f"parity_ref_{a.task}.json")))
    ok = True
    if fx_sha != ref["fixture_sha256"]:
        print("FIXTURE MISMATCH"); sys.exit(1)
    if a.mode == "d1":
        from trl.data_utils import maybe_apply_chat_template
        texts = [maybe_apply_chat_template({"prompt": p}, tok)["prompt"] for p in prompts]
    else:
        texts = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts]
    ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    dig = prompt_ids_digest(ids)
    print("prompt ids:", dig, "ref:", ref["prompt_ids"])
    ok &= dig == ref["prompt_ids"]

    import tasklayer
    family = "d1" if a.mode == "d1" else "dtm"
    if a.task not in tasklayer.OFFICIAL_MAX[family]:
        print(f"no {family} reward maximum for {a.task}; prompt-id parity only"); sys.exit(0 if ok else 1)
    fns, factor = tasklayer.reward_functions(a.task, family, none_to_nan=(family == "dtm"))
    conv = [[{"role": "assistant", "content": c}] for c in comps]
    extra = {k: kw[k] for k in keys}
    for fn in fns:
        got = fn(prompts=[None] * len(conv), completions=conv, step=0, run_name="x", **extra)
        exp_raw = ref["rewards"][fn.__name__]
        mism = 0
        for g, e in zip(got, exp_raw):
            if e is None:
                good = (g is None) if family == "d1" else (isinstance(g, float) and math.isnan(g))
            else:
                good = (g == factor * e)
            mism += not good
        n_none = sum(e is None for e in exp_raw)
        print(f"reward {fn.__name__}: factor {factor}, {len(got)} values ({n_none} None), {mism} mismatches")
        ok &= mism == 0 and len(got) == len(exp_raw)
    print("PARITY", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
