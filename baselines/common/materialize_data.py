"""Materialize PACT's training rows for the baseline trainers (run in the PACT environment, requirements.txt).

Uses the released PACT task layer (<release root>/pact) and reproduces exactly what pact/utils.get_dataset() hands to
PACT's trainer for the PACT run of that task:
    DATASETS[dataset]()  ->  (no prompt-length filter: PACT configs do not set filter_max_prompt_length)
                         ->  .shuffle(seed=333)  (shuffle_dataset: true, seed: 333 in configs/pact/<task>.yaml)
Writes  $OUT/<task>_train.jsonl  (one JSON row per example, all columns, PACT order),
        $OUT/<task>_train.meta.json  (row count, sha256 of the JSONL, source-file hashes, chat-template prompt token stats).

    python baselines/common/materialize_data.py --task gsm8k      # output: $BASELINE_DATA_DIR (default <release>/data/baseline_data)
The expected jsonl_sha256 of every task (the rows the paper's baseline runs trained on) is in EXPECTED_JSONL_SHA256 below;
a mismatch is reported (it means a dataset on the Hub changed).
"""
import argparse
import hashlib
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE_ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
TASKLAYER = os.path.join(HERE, "..", "..", "pact")
PACT_CONFIGS = os.path.join(RELEASE_ROOT, "configs", "pact")
# task -> (PACT dataset alias, PACT config that trained on it)
TASKS = {
    "gsm8k": ("gsm_train", "gsm8k.yaml"),
    "math": ("math_train", "math.yaml"),
    "countdown": ("countdown_train", "countdown.yaml"),
    "sudoku": ("sudoku_train", "sudoku.yaml"),
}
# sha256 of <task>_train.jsonl as materialized for the paper's runs (2026-09-13/14, research repository)
EXPECTED_JSONL_SHA256 = {
    "gsm8k": "14189c911da0455db33a8138a5055a7b0cca21f014f4b24e5b5bb3e09417d7b4",
    "math": "97842ba3ee0de517ac623832dd184bbb2e9f7df69c54e1bfefd9d40eb0ab2ebe",
    "countdown": "e59dbfaddb2f39f015e043761bce45fb8c13cc1b290197ad94671f126d0f054d",
    "sudoku": "b6d7cfb186121debca43dbb54d0ca4986274d4a8bd7d4a88b3926ee4ff400edf",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def yaml_field(path, key):
    for line in open(path):
        if line.startswith(key + ":"):
            return line.split(":", 1)[1].split("#")[0].strip()
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--out", default=os.environ.get("BASELINE_DATA_DIR", os.path.join(RELEASE_ROOT, "data", "baseline_data")))
    args = ap.parse_args()
    alias, pact_cfg = TASKS[args.task]
    cfg_path = os.path.join(PACT_CONFIGS, pact_cfg)

    # The PACT config is the authority for what get_dataset() did in the PACT run.
    dataset_field = yaml_field(cfg_path, "dataset")
    seed = int(yaml_field(cfg_path, "seed"))
    shuffle = yaml_field(cfg_path, "shuffle_dataset") == "true"
    filt = yaml_field(cfg_path, "filter_max_prompt_length")
    assert dataset_field == alias, (dataset_field, alias)
    assert filt is None, f"PACT config sets filter_max_prompt_length={filt}; handle it explicitly"

    os.chdir(TASKLAYER)  # data.py opens its CSV/JSONL files by relative path
    sys.path.insert(0, TASKLAYER)
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    import utils as pact_utils  # the released PACT task layer

    snap = snapshot_download("GSAI-ML/LLaDA-8B-Instruct", revision="08b83a6feb34df1a6011b80c3c00c7563e963b07", local_files_only=True)
    tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=True)
    ns = types.SimpleNamespace(dataset=alias, filter_max_prompt_length=None, shuffle_dataset=shuffle, seed=seed)
    ds = pact_utils.get_dataset(ns, tok)

    os.makedirs(args.out, exist_ok=True)
    jpath = os.path.join(args.out, f"{args.task}_train.jsonl")
    lens = []
    with open(jpath, "w") as f:
        for row in ds:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            p = row["prompt"]
            lens.append(len(tok.apply_chat_template(p, add_generation_prompt=True)) if isinstance(p, list) else len(tok(p)["input_ids"]))
    meta = {
        "task": args.task, "pact_dataset_alias": alias, "pact_config": pact_cfg, "seed": seed, "shuffle_dataset": shuffle,
        "filter_max_prompt_length": None, "num_rows": len(lens), "columns": ds.column_names,
        "jsonl_sha256": sha256_file(jpath), "llada_snapshot": os.path.basename(snap),
        "prompt_tokens_chat_template": {"max": max(lens), "min": min(lens), "mean": sum(lens) / len(lens)},
        "source_sha256": {n: sha256_file(os.path.join(TASKLAYER, n)) for n in ("data.py", "utils.py", "rewards.py")},
    }
    with open(os.path.join(args.out, f"{args.task}_train.meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))
    ok = meta["jsonl_sha256"] == EXPECTED_JSONL_SHA256[args.task]
    print(f"[materialize] {args.task}: jsonl_sha256 {'MATCHES' if ok else 'DIFFERS FROM'} the rows the paper's baseline runs used")


if __name__ == "__main__":
    main()
