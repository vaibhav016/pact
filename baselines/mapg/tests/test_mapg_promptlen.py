"""CPU test (venv_d1): the D-PROMPTLEN start-up assert in repro/map/train.py (audit V3 #3).
For each task: with the config's resolved max_prompt_length the assert passes and reports the longest prompt = the PACT
meta maximum (314 / 1927 / 190 / 1069); with (longest - 1) it raises ValueError.
    python test_mapg_promptlen.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(B, "common"))
sys.path.insert(0, os.path.join(B, "mapg", "repro"))
DATA = os.environ.get("BASELINE_DATA_DIR", os.path.join(os.environ.get("PACT_WORK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")), "baseline_data"))
from test_mapg_dryrun import resolve  # noqa: E402


def main():
    import model_load
    import tasklayer
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_load.snapshot_path(), trust_remote_code=True)
    tok.pad_token = tok.eos_token
    ok = True
    for task in ("gsm8k", "math", "countdown", "sudoku"):
        cfg = resolve(task, False)[2]
        from map.train import assert_no_prompt_truncation
        ds, meta = tasklayer.load_train_rows(task)
        longest = assert_no_prompt_truncation(ds, tok, cfg.max_prompt_length)
        try:
            assert_no_prompt_truncation(ds, tok, longest - 1)
            raised = False
        except ValueError:
            raised = True
        good = longest == meta["prompt_tokens_chat_template"]["max"] and longest <= cfg.max_prompt_length and raised
        ok &= good
        print(f"[promptlen] {task}: {'PASS' if good else 'FAIL'} longest {longest} (meta {meta['prompt_tokens_chat_template']['max']}) "
              f"<= max_prompt_length {cfg.max_prompt_length}; limit {longest - 1} raises: {raised}", flush=True)
        for m in [m for m in sys.modules if m == "map" or m.startswith("map.")]:
            del sys.modules[m]
    print("MAPG PROMPTLEN", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
