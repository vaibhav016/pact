"""Coding arm (code_tasks.py): reward semantics and graders on synthetic programs (no HF datasets needed)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pact"))
import code_tasks as C

TESTS = "from solution import add\n\ndef test_a():\n    assert add(1,2) == 3\n\ndef test_b():\n    assert add(0,0) == 0"
GOOD = "<think>x</think>\n<answer>\n```python\ndef add(a, b):\n    return a + b\n```\n</answer>"
HALF = "<answer>\n```python\ndef add(a, b):\n    return a - b\n```\n</answer>"
NOFENCE = "<answer>def add(a,b): return a+b</answer>"


def test_rewards_and_partial_credit():
    assert C.code_format_reward([GOOD, HALF, NOFENCE]) == [0.5, 0.5, 0.0]
    r = C.code_correctness_reward([GOOD, HALF, NOFENCE], [{"tests": TESTS}] * 3)
    assert r[0] == 3.5 and abs(r[1] - 1.75) < 1e-9 and r[2] == 0.0


def test_function_rename_and_bare_asserts():
    comp = "<answer>\n```python\ndef my_sum(a, b):\n    return a + b\n```\n</answer>"          # wrong name -> renamed
    assert C.code_correctness_reward([comp], [{"tests": TESTS}]) == [3.5]
    bare = "assert add(2,2) == 4\nassert add(1,1) == 2"                                        # no defs -> split
    assert C.code_correctness_reward([comp], [{"tests": bare}]) == [3.5]


def test_sandbox_blocks_and_timeouts():
    evil = "<answer>\n```python\nimport os\ndef add(a,b):\n    return a+b\n```\n</answer>"
    assert C.code_correctness_reward([evil], [{"tests": TESTS}]) == [0.0]                       # blocked module
    loop = "<answer>\n```python\ndef add(a,b):\n    while True:\n        pass\n```\n</answer>"
    assert C.code_correctness_reward([loop], [{"tests": TESTS}]) == [0.0]                       # 1s timeout per test


def test_humaneval_grader_harness():
    ex = {"answer": {"tests": "def check(candidate):\n    assert candidate(2) == 4\n", "entry_point": "double"}}
    ok = "<answer>\n```python\ndef double(x):\n    return 2 * x\n```\n</answer>"
    ren = "<answer>\n```python\ndef dbl(x):\n    return 2 * x\n```\n</answer>"
    bad = "<answer>\n```python\ndef double(x):\n    return x\n```\n</answer>"
    assert C.grade_humaneval(ok, ex) and C.grade_humaneval(ren, ex) and not C.grade_humaneval(bad, ex)
