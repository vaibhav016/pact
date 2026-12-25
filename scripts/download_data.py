#!/usr/bin/env python3
"""Materialise every dataset used in the paper and check it is the data we trained and evaluated on.

  python scripts/download_data.py               # PACT / AGRPO / TraFL data (fills the HF datasets cache + pact/*.csv)
  python scripts/download_data.py --baselines   # also write the baselines' row files (baselines/common/materialize_data.py)

What is downloaded (exactly what pact/data.py loads; nothing else is read at train or eval time):

  dataset alias     source                                                         split   rows
  gsm_train         HF `gsm8k` config `main`                                       train   7473
  gsm_test          HF `madrylab/gsm8k-platinum` config `main`                     test    1209
  math_train        HF `qwedsacf/competition_math` (train = all 12,500 problems)    train   7496
                    minus HF `HuggingFaceH4/MATH-500` test problems (decontamination),
                    intersected with the official MATH train split from
                    HF `EleutherAI/hendrycks_math` (7 subject configs, train) -> 7500,
                    minus 4 problems without a \\boxed{} answer -> 7496.
                    (Set-identical to `ankner/math-500` train, which d1/SPG/wd1 use.)
  math_test         HF `HuggingFaceH4/MATH-500`                                    test     500
  countdown_train   HF `Jiayi-Pan/Countdown-Tasks-3to4`, first 20,000 rows, 3-number train   9949
                    problems only, minus the test problems
  countdown_test    pact/countdown_cd3_test.jsonl (SPG's / d1's 3-number test set,   -      256
                    shipped in this repo)
  sudoku_train      pact/train_sudoku_split_new.csv, first 20,000 rows; fetched     -     20000
                    here from facebookresearch/SPG @ bc8f521c (dataset/)
  sudoku_test       pact/test_sudoku_split_new.csv (AGRPO's 4x4 test split,          -      256
                    shipped in this repo)

The script checks the row count and a sha256 of the prompts of every alias against the values the paper's runs used.
Hugging Face datasets are not revision-pinned by the trainers; if an upstream dataset is ever re-versioned the hash
check fails loudly instead of training on different data.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACT = os.path.join(ROOT, "pact")

SPG_COMMIT = "bc8f521c9f16ce8c69f397d7ca7f5ffc57f9f248"
FILES = {
    "train_sudoku_split_new.csv": (f"https://raw.githubusercontent.com/facebookresearch/SPG/{SPG_COMMIT}/dataset/train_sudoku_split_new.csv",
                                   "3a6561c71748e8212f40c4905cf635e6be8a1699d97e0269b7e8edcd0bfd9ec1"),
}
SHIPPED = {
    "countdown_cd3_test.jsonl": "4956e933e23d7456306611c6b5a42f684cdb6f8151ed706dd0393fa577c03231",
    "test_sudoku_split_new.csv": "b005fbe9a334714e6b4a87fc71deb0dfdabfa249ec39fe37d442be828e2441e5",
}
# rows and sha256(json.dumps([row["prompt"] for row in ds], sort_keys=True)) of the datasets as the paper's runs saw them
EXPECTED = {
    "gsm_train": (7473, "e4a6ea105829166f8b651d2b56e9c2b3a2d3b5e7d5a22f25cc2be5c50a545178"),
    "gsm_test": (1209, "ac89bd1c8daf976b038f6b1c811b0c8d684a331eaa4aa61f8ada04641d53e4d7"),
    "math_train": (7496, "9cea8fd716e8a44580fdffc8b6e8adfcd52dfb9329e5925246acaf13b7f4984b"),
    "math_test": (500, "5d19d2977bb3f5a48741db64958ef4ab3c4f5709ce07ccfb28d6e740983a33b2"),
    "countdown_train": (9949, "d950b3a64bb900b7ec938ac035badf392491f69f1e9fee9751e0a86efbbcb178"),
    "countdown_test": (256, "3778d3ea95d1305498aca0ecb3b1a419b8210b274b244d64fb6e0ca029cf9487"),
    "sudoku_train": (20000, "27a1d4e04a10fa9724bf2020fe9de56d2858e0f128bf99f3152ffe7514208be3"),
    "sudoku_test": (256, "f7f9e39bbe47adef4eeccc6e10b9fc84db11ba9ab9e666b04bf0ca22653aba42"),
}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name, url, sha):
    dst = os.path.join(PACT, name)
    if os.path.exists(dst) and sha256_file(dst) == sha:
        print(f"[data] {name}: present, sha256 ok")
        return
    print(f"[data] {name}: downloading {url}")
    tmp = dst + ".part"
    urllib.request.urlretrieve(url, tmp)
    got = sha256_file(tmp)
    if got != sha:
        os.remove(tmp)
        sys.exit(f"[data] {name}: sha256 {got} != expected {sha}")
    os.replace(tmp, dst)
    print(f"[data] {name}: ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baselines", action="store_true", help="also materialise the baselines' training rows")
    ap.add_argument("--only", nargs="*", default=None, help="subset of dataset aliases to build/check")
    args = ap.parse_args()
    for k in ("HF_DATASETS_OFFLINE", "HF_HUB_OFFLINE"):
        if os.environ.get(k) == "1":
            print(f"[data] note: {k}=1 -- only already-cached data can be used")
    for name, (url, sha) in FILES.items():
        fetch(name, url, sha)
    for name, sha in SHIPPED.items():
        got = sha256_file(os.path.join(PACT, name))
        if got != sha:
            sys.exit(f"[data] shipped file pact/{name} has sha256 {got}, expected {sha}")
    os.chdir(PACT)                    # pact/data.py opens its local files relative to the working directory
    sys.path.insert(0, PACT)
    import data
    bad = 0
    for alias, (n_exp, h_exp) in EXPECTED.items():
        if args.only and alias not in args.only:
            continue
        ds = data.DATASETS[alias]()
        h = hashlib.sha256(json.dumps([ds[i]["prompt"] for i in range(len(ds))], sort_keys=True).encode()).hexdigest()
        ok = len(ds) == n_exp and h == h_exp
        bad += not ok
        print(f"[data] {alias:16s} rows {len(ds):6d} (expected {n_exp})  prompts sha256 {'ok' if h == h_exp else 'MISMATCH ' + h}")
    if bad:
        sys.exit(f"[data] {bad} dataset(s) differ from the paper's data")
    if args.baselines:
        for task in ("gsm8k", "math", "countdown", "sudoku"):
            subprocess.run([sys.executable, os.path.join(ROOT, "baselines", "common", "materialize_data.py"), "--task", task], check=True)
        subprocess.run([sys.executable, os.path.join(ROOT, "baselines", "dtm", "tools", "materialize_math_dtm768.py")], check=True)
    print("[data] all datasets verified")


if __name__ == "__main__":
    main()
