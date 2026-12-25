#!/usr/bin/env python3
"""Download LLaDA-8B-Instruct at the exact revision used for every run in the paper, and verify it.

  python scripts/download_model.py               # download into the Hugging Face cache (HF_HOME), print the snapshot dir
  python scripts/download_model.py --print-path  # offline: print the cached snapshot dir (used by scripts/train.sh)

The trainers load `model_name_or_path`; scripts/train.sh and scripts/eval_checkpoints.sh pass the snapshot directory
printed here, so a newer upstream revision can never be picked up silently. The baselines resolve the same snapshot
through baselines/common/model_load.py.
"""
import argparse
import hashlib
import os
import sys

MODEL_ID = "GSAI-ML/LLaDA-8B-Instruct"
REVISION = "08b83a6feb34df1a6011b80c3c00c7563e963b07"
MODELING_SHA256 = "98bac7e53fef0bb7ca01e3716c11a7f710d183e10dbb9783b88db9dbba2e3766"  # modeling_llada.py at REVISION


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--print-path", action="store_true", help="do not download; print the cached snapshot path")
    args = ap.parse_args()
    from huggingface_hub import snapshot_download
    path = snapshot_download(MODEL_ID, revision=REVISION, local_files_only=args.print_path)
    if os.path.basename(os.path.normpath(path)) != REVISION:
        sys.exit(f"snapshot {path} is not revision {REVISION}")
    with open(os.path.join(path, "modeling_llada.py"), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    if sha != MODELING_SHA256:
        sys.exit(f"modeling_llada.py sha256 {sha} != expected {MODELING_SHA256}")
    if not args.print_path:
        print(f"[download_model] {MODEL_ID}@{REVISION} verified", file=sys.stderr)
    print(path)


if __name__ == "__main__":
    main()
