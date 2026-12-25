"""[BASELINE-REPRO] D1b-MATH768 (user 2026-10-09): DTM's MATH rows = PACT's MATH rows minus the prompts longer than 768 tokens.

DTM left-pads every prompt to max_prompt_length with no attention mask (D-PAD), so PACT's single 1,927-token MATH prompt would
pad all 7,496 prompts to 1,927 (mean pad ~1,757) and make a buffer build longer than a 2 h chunk. The user decided to drop
the long tail for DTM only. The shared $DATA/math_train.jsonl is untouched; this writes a separate file:
  $DATA/math_dtm768_train.jsonl      PACT's rows in PACT's order, minus every row whose prompt is > 768 tokens
  $DATA/math_dtm768_train.meta.json  num_rows, jsonl_sha256 (what common/tasklayer.load_train_rows checks), source sha256,
                                     threshold, dropped row indices, token stats under DTM's own tokenization
Token count = DTM's: apply_chat_template(tokenize=False, add_generation_prompt=True) then tok(add_special_tokens=False)
(lightning_module._prepare_prompts), identical to PACT's ids on every row (parity_prompts_rewards.py --mode dtm).

  DTM stack:  python baselines/dtm/tools/materialize_math_dtm768.py [--max-tokens 768]   (after materialize_data.py --task math)
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
import model_load  # noqa: E402

DATA = os.environ.get("BASELINE_DATA_DIR", os.path.join(HERE, "..", "..", "..", "data", "baseline_data"))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=768)
    a = ap.parse_args()
    src, src_meta = os.path.join(DATA, "math_train.jsonl"), json.load(open(os.path.join(DATA, "math_train.meta.json")))
    assert sha(src) == src_meta["jsonl_sha256"], "math_train.jsonl does not match its meta"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_load.snapshot_path(), trust_remote_code=True)
    lines = open(src).read().splitlines()
    assert len(lines) == src_meta["num_rows"]
    keep, drop, lens = [], [], []
    for i, line in enumerate(lines):
        r = json.loads(line)
        n = len(tok(tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True),
                    add_special_tokens=False)["input_ids"])
        (keep if n <= a.max_tokens else drop).append(i)
        if n <= a.max_tokens:
            lens.append(n)
    name = f"math_dtm{a.max_tokens}"
    out = os.path.join(DATA, f"{name}_train.jsonl")
    with open(out, "w") as f:
        for i in keep:
            f.write(lines[i] + "\n")
    meta = {"task": name, "derived_from": "math_train.jsonl", "source_jsonl_sha256": src_meta["jsonl_sha256"],
            "source_num_rows": len(lines), "rule": f"drop rows whose DTM-tokenized prompt is > {a.max_tokens} tokens",
            "decision": "user 2026-10-09 (DTM only; DEVIATIONS D1b-MATH768)", "num_rows": len(keep), "dropped": len(drop),
            "dropped_row_indices": drop, "columns": src_meta["columns"], "jsonl_sha256": sha(out),
            "llada_snapshot": src_meta.get("llada_snapshot"),
            "prompt_tokens_dtm_tokenization": {"max": max(lens), "min": min(lens), "mean": sum(lens) / len(lens)}}
    json.dump(meta, open(os.path.join(DATA, f"{name}_train.meta.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "dropped_row_indices"}, indent=1))


if __name__ == "__main__":
    main()
