"""code_tasks.py — coding arm (KodCode training; MBPP / HumanEval evaluation), ported from the EGSPO repo
(~/DiffusionReasoning/egspo-dllm-rl-private/egspo/reward_func.py + eval/{mbpp,human_eval}.py) and adapted to our
pipeline (List[str] completions; rewards on the AGRPO 4.0 scale: format 0.5 + execution 3.5 x fraction-of-tests-passed,
so LFPO/PACT's r = total/4 in [0,1] carries over). Execution sandbox: separate process per test function, 1 GB address
limit, 1 s timeout, blocked-module string filter, tmp working dir ($SLURM_TMPDIR or /tmp). Registered datasets:
`code_train` (KodCode-Light-RL-10K, EGSPO's 90 % split), `mbpp_test` (sanitized), `humaneval_test`."""
import multiprocessing
import os
import re
import resource
from typing import List

from datasets import load_dataset

from data import register_dataset

CODE_SYSTEM_PROMPT = r"""You will be given a coding problem.
Think through the problem step by step, enclosing your reasoning process in <think> tags.
Then provide the complete Python solution inside <answer> tags as a fenced code block:
<think>
your reasoning
</think>
<answer>
```python
your code
```
</answer>"""

_CODE_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
BLOCKED_MODULES = [" os", " sys", " subprocess", " shutil", " socket", " psutil", " ctypes", " pathlib", " builtins", "__import__"]


def _exec_cwd():
    d = os.path.join(os.environ.get("SLURM_TMPDIR", "/tmp"), f"code_exec_{os.getpid()}")
    os.makedirs(d, exist_ok=True)
    return d


def is_safe_code(code_str: str) -> bool:
    return not any(b in code_str for b in BLOCKED_MODULES)


def _run_one(test_func_name, code_str, result_dict, cwd_path, rank):
    cwd_path = os.path.join(cwd_path, str(rank))
    os.makedirs(cwd_path, exist_ok=True)

    def target():
        try:
            resource.setrlimit(resource.RLIMIT_AS, (1_000_000_000, 1_000_000_000))
            os.chdir(cwd_path)
            ns = {}
            exec(code_str, ns)                                   # noqa: S102 — sandboxed candidate execution (RL reward)
            ns[test_func_name]()
            result_dict[test_func_name] = True
        except Exception:
            result_dict[test_func_name] = False

    proc = multiprocessing.Process(target=target)
    proc.start(); proc.join(timeout=1.0)
    if proc.is_alive():
        proc.terminate(); result_dict[test_func_name] = False


def _split_asserts(test_code: str, base="test_case") -> str:
    out, k = [], 1
    for line in test_code.strip().splitlines():
        line = line.strip()
        if line.startswith("assert"):
            out.append(f"def {base}_{k}():\n    {line}"); k += 1
    return "\n\n".join(out)


def run_tests(solution: str, tests: str) -> float:
    """Fraction of test functions that pass, EGSPO-style. `tests` = pytest-ish code importing from `solution` or bare asserts."""
    if not solution or not is_safe_code(solution) or not is_safe_code(tests):
        return 0.0
    imp = re.search(r"from solution import (\w+)", tests)
    func = imp.group(1) if imp else (m.group(1) if (m := re.search(r"assert\s+(\w+)\s*\(", tests)) else None)
    dm = re.search(r"def (\w+)\(", solution)
    if func is None or dm is None:
        return 0.0
    if dm.group(1) != func:
        solution = re.sub(rf"\bdef {dm.group(1)}\b", f"def {func}", solution)
    test_funcs = re.findall(r"def (\w+)\(\):", tests)
    if len(test_funcs) <= 1:
        tests = _split_asserts(tests); test_funcs = re.findall(r"def (\w+)\(\):", tests)
    if not test_funcs:
        return 0.0
    test_code = re.sub(r"from solution import \w+", lambda _: solution, tests) if imp else solution + "\n" + tests
    mgr = multiprocessing.Manager(); results = mgr.dict(); cwd = _exec_cwd()
    procs = []
    for rank, fn in enumerate(test_funcs):
        p = multiprocessing.Process(target=_run_one, args=(fn, test_code, results, cwd, rank)); p.start(); procs.append((p, fn))
    for p, fn in procs:
        p.join(timeout=2.0)
        if p.is_alive():
            p.terminate(); results[fn] = False
    return sum(bool(results.get(fn)) for fn in test_funcs) / len(test_funcs)


def extract_code(comp: str):
    m = _CODE_BLOCK.search(comp)
    code = m.group(1) if m else ""
    am = _ANSWER.search(comp)
    in_answer = bool(am and code and (f"```python\n{code}```" in am.group(1)))
    return code, in_answer


# ---- rewards (our List[str] signature; scale sums to 4.0 like every other task)
def code_format_reward(completions: List[str], **kw):
    return [0.5 * extract_code(c)[1] for c in completions]


def code_correctness_reward(completions: List[str], answer: List[dict], **kw):
    out = []
    for comp, ans in zip(completions, answer):
        code, _ = extract_code(comp)
        out.append(3.5 * run_tests(code, ans["tests"] if isinstance(ans, dict) else str(ans)))
    return out


# ---- datasets
@register_dataset("code_train")
def load_code_train():
    ds = load_dataset("KodCode/KodCode-Light-RL-10K", split="train")
    ds = ds.train_test_split(test_size=0.1, seed=42)["train"]      # EGSPO's split (10 % held out there for other use)
    return ds.map(lambda x: {
        "prompt": [
            {"role": "system", "content": CODE_SYSTEM_PROMPT},
            {"role": "user", "content": x["question"]},
        ],
        "answer": {"solution": x["solution"], "tests": x["test"]},
    }, load_from_cache_file=False)


@register_dataset("mbpp_test")
def load_mbpp_test():
    ds = load_dataset("mbpp", "sanitized", split="test")
    return ds.map(lambda x: {
        "prompt": [
            {"role": "system", "content": CODE_SYSTEM_PROMPT},
            {"role": "user", "content": f"{x['prompt']}\nYour code should pass these tests:\n" + "\n".join(x["test_list"])},
        ],
        "answer": {"tests": "\n".join(x["test_list"]), "setup": x.get("test_setup_code") or ""},
    }, load_from_cache_file=False)


@register_dataset("humaneval_test")
def load_humaneval_test():
    ds = load_dataset("openai/openai_humaneval", split="test")
    return ds.map(lambda x: {
        "prompt": [
            {"role": "system", "content": CODE_SYSTEM_PROMPT},
            {"role": "user", "content": "Complete the following function (repeat the full function definition in your answer):\n```python\n" + x["prompt"] + "```"},
        ],
        "answer": {"tests": x["test"], "entry_point": x["entry_point"]},
    }, load_from_cache_file=False)


# ---- eval grading (called from eval.grade_completion)
def grade_mbpp(comp: str, example: dict) -> bool:
    code, _ = extract_code(comp)
    ans = example["answer"]
    tests = (ans.get("setup", "") + "\n" if ans.get("setup") else "") + ans["tests"]
    if not code or not is_safe_code(code):
        return False
    # bare asserts referencing the target function directly; run all, pass iff all pass
    return run_tests(code, tests) >= 1.0


def grade_humaneval(comp: str, example: dict) -> bool:
    code, _ = extract_code(comp)
    ans = example["answer"]
    if not code or not is_safe_code(code):
        return False
    entry = ans["entry_point"]
    dm = re.search(r"def (\w+)\(", code)
    if dm and dm.group(1) != entry and f"def {entry}(" not in code:
        code = re.sub(rf"\bdef {dm.group(1)}\b", f"def {entry}", code, count=1)
    harness = code + "\n" + ans["tests"] + f"\n\ndef test_case_1():\n    check({entry})\n"
    return run_tests_direct(harness)


def run_tests_direct(full_code: str) -> bool:
    """Execute a self-contained test harness (defines test_case_1) in the sandbox; True iff it passes."""
    if not is_safe_code(full_code):
        return False
    mgr = multiprocessing.Manager(); results = mgr.dict()
    _run_one("test_case_1", full_code, results, _exec_cwd(), 0)
    return bool(results.get("test_case_1"))
