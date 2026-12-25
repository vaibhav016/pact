#!/bin/bash
# fetch_upstream.sh — clone each method's pinned upstream commit into baselines/<m>/upstream/ (read-only reference tree).
# Only needed for the tests that compare repro against upstream (common/tests/test_spg_eubo_logspace.py,
# d1/tests/check_grad_sync.py, dtm/tests/cpu_e2e_resume.py, mapg/tests/test_mapg_tiny.py, mapg/tests/test_mapg_parity.py).
# RSPO and DAM have no upstream of their own (built on d1).
#   bash baselines/tools/fetch_upstream.sh [d1 wd1 spg dmpo dtm mapg]
B="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for m in ${@:-d1 wd1 spg dmpo dtm mapg}; do
  [ -d "$B/$m/upstream" ] && { echo "[$m] upstream/ exists"; continue; }
  read -r url commit < <(python3 -c "import json; d=json.load(open('$B/$m/UPSTREAM.json')); print(d['url'], d['commit'])")
  git clone -q "$url" "$B/$m/upstream" && git -C "$B/$m/upstream" checkout -q "$commit" && rm -rf "$B/$m/upstream/.git" \
    && echo "[$m] upstream @ ${commit:0:8}" || echo "[$m] FAILED"
done
