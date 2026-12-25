#!/bin/bash
# check_patches.sh — rebuild baselines/<m>/repro from the pinned upstream commit + repro.patch and compare with the shipped
# repro/ (needs git + network). Files deliberately not shipped (large unused assets, see docs/BASELINES.md) are ignored.
#   bash baselines/tools/check_patches.sh [d1 wd1 spg dmpo dtm mapg rspo dam]
B="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; W="$(mktemp -d)"; bad=0
for m in ${@:-d1 wd1 spg dmpo dtm mapg rspo dam}; do
  read -r url commit < <(python3 -c "import json; d=json.load(open('$B/$m/UPSTREAM.json')); print(d['url'], d['commit'])")
  p=1; case "$m" in rspo|dam) p=2;; esac            # RSPO/DAM patches are written against d1/upstream
  git clone -q "$url" "$W/$m" && git -C "$W/$m" checkout -q "$commit" && rm -rf "$W/$m/.git" || { echo "[$m] fetch failed"; bad=$((bad+1)); continue; }
  (cd "$W/$m" && patch -p$p -s -f --no-backup-if-mismatch < "$B/$m/repro.patch") || { echo "[$m] patch failed"; bad=$((bad+1)); continue; }
  D=$(diff -rq -x __pycache__ -x .gitignore "$W/$m" "$B/$m/repro" | grep -vE "^Only in $W/$m.*(media|eval_baselines|dataset|data|assets|scripts)|4x4_sudoku_unique|train_sudoku_split_new|\.png")
  if [ -z "$D" ]; then echo "[$m] repro == upstream@${commit:0:8} + repro.patch"; else echo "[$m] DIFFERS:"; echo "$D"; bad=$((bad+1)); fi
done
rm -rf "$W"; echo "methods with differences: $bad"; [ "$bad" = 0 ]
