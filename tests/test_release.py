"""Release-level checks: configs parse into their dataclasses, research-era (dofb_*) configs translate to the identical
run, and -- when the research repository is available (PACT_SOURCE_ROOT) -- defaults and code match it."""
import dataclasses
import os
import subprocess
import sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pact"))

from legacy_keys import translate_argv  # noqa: E402

METHODS = {"pact": ("pact_config", "PACTConfig"), "agrpo": ("agrpo_config", "AGRPOConfig"), "trafl": ("trafl_config", "TraFLConfig")}
TASKS = ["gsm8k", "math", "countdown", "sudoku"]


def _cuda():
    import torch
    return torch.cuda.is_available()


def _parse(cls_mod, cls_name, argv):
    from trl import ModelConfig, TrlParser
    mod = __import__(cls_mod)
    parser = TrlParser((getattr(mod, cls_name), ModelConfig))
    old = sys.argv
    try:
        sys.argv = ["prog"] + argv + (["--bf16", "false"] if not _cuda() else [])   # CPU test: TrainingArguments rejects bf16
        return parser.parse_args_and_config()
    finally:
        sys.argv = old


@pytest.mark.parametrize("method", sorted(METHODS))
@pytest.mark.parametrize("task", TASKS)
def test_config_parses(method, task, tmp_path):
    path = os.path.join(ROOT, "configs", method, f"{task}.yaml")
    cfg, model_cfg = _parse(*METHODS[method], ["--config", path, "--output_dir", str(tmp_path)])
    raw = yaml.safe_load(open(path))
    for k, v in raw.items():
        obj = cfg if hasattr(cfg, k) else model_cfg
        assert hasattr(obj, k), f"{method}/{task}: unknown key {k}"
    assert cfg.max_steps == 900 and cfg.seed == 333 and cfg.max_completion_length in (256, 384)


@pytest.mark.parametrize("task", TASKS)
def test_research_era_keys_give_identical_run(task, tmp_path):
    new = os.path.join(ROOT, "configs", "pact", f"{task}.yaml")
    old = tmp_path / "old.yaml"
    old.write_text(open(new).read().replace("pact_", "dofb_"))
    a, _ = _parse("pact_config", "PACTConfig", ["--config", new, "--output_dir", str(tmp_path)])
    argv = translate_argv(["prog", "--config", str(old), "--output_dir", str(tmp_path)])[1:]
    b, _ = _parse("pact_config", "PACTConfig", argv)
    da, db = dataclasses.asdict(a), dataclasses.asdict(b)
    diff = {k for k in da if da[k] != db[k] and k not in ("logging_dir",)}
    assert not diff, diff


def test_legacy_cli_flags():
    argv = translate_argv(["prog", "--dofb_beta", "0.2", "--learning_rate", "1e-5"])
    assert argv == ["prog", "--pact_beta", "0.2", "--learning_rate", "1e-5"]


def test_legacy_conflict_is_an_error(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("dofb_beta: 0.1\npact_beta: 0.2\n")
    with pytest.raises(ValueError):
        translate_argv(["prog", "--config", str(p)])


SRC = os.environ.get("PACT_SOURCE_ROOT")


@pytest.mark.skipif(not SRC, reason="PACT_SOURCE_ROOT (research repository) not set")
def test_dataclass_defaults_match_research_code():
    import importlib.util
    spec_l = importlib.util.spec_from_file_location("research_lfpo_config", os.path.join(SRC, "agrpo", "lfpo_config.py"))
    sys.path.insert(0, os.path.join(SRC, "agrpo"))
    try:
        spec = importlib.util.spec_from_file_location("research_dofb_config", os.path.join(SRC, "agrpo", "dofb_config.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    import pact_config
    old = {f.name.replace("dofb_", "pact_"): f.default for f in dataclasses.fields(mod.DOFBConfig)}
    new = {f.name: f.default for f in dataclasses.fields(pact_config.PACTConfig)}
    assert old.keys() == new.keys()
    diff = {k for k in old if repr(old[k]) != repr(new[k])}
    assert not diff, diff


@pytest.mark.skipif(not SRC, reason="PACT_SOURCE_ROOT (research repository) not set")
def test_verify_against_source():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "verify_against_source.py"), "--source-root", SRC],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]


def test_verifier_catches_a_statement_moved_out_of_its_block():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import verify_against_source as v
    a = "def f(x):\n    if x:\n        y = 1\n        return y\n    return 0\n"
    b = "def f(x):\n    if x:\n        y = 1\n    return y\n    return 0\n"
    assert v.py_code_lines(a, depth=True) != v.py_code_lines(b, depth=True)
    assert v.ast_problems(a, b, [], [], "x.py")
    c = 'def f(x):\n    """doc"""\n    # comment\n    if x:\n        y = 1\n        return y\n    return 0\n'
    assert not v.ast_problems(a, c, [], [], "x.py")
