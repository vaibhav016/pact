"""Regenerate tools/source_map_baselines.json (the baselines part of the verification manifest).

Every shipped file under baselines/ is mapped to its research-repository source. Unchanged files are "bytes"; edited
.py/.sh/.patch files are "code" with every differing (comment-stripped) line assigned to one documented allowlist id
(docs/BASELINES.md "Verification allowlist (baselines)"); edited .yaml files are "yaml"; docs and new launchers are "launch".
A line that no rule explains is left OUT of the allowlist, so tools/verify_against_source.py reports it.
    python baselines/tools/build_source_map.py --source-root /path/to/research/repo
"""
import argparse, difflib, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(HERE)
ROOT = os.path.dirname(B)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import verify_against_source as v  # noqa: E402

NEW = {"run_baseline.sh", "slurm_example.sbatch", "requirements-d1.txt", "requirements-dtm.txt", "tools/build_source_map.py",
       "tools/check_configs.sh", "tools/check_patches.sh", "tools/fetch_upstream.sh", ".gitignore", "rspo/UPSTREAM.json", "dam/UPSTREAM.json"}

RULES = [  # (id, predicate on a normalised diff line)
    ("B3", lambda l: "snapshot_download (" in l),
    ("B2", lambda l: any(k in l for k in ("tasklayer_fir", '"pact"', "PACT_CONFIGS", '"gsm8k.yaml"', "train9_dofb", '"..", "..", "pact"', "cfg_path ="))),
    ("B6", lambda l: "EXPECTED_JSONL_SHA256" in l or "MATCHES" in l or l.startswith("meta = {")),
    ("B1", lambda l: any(k in l for k in ("SCRATCH", "/scratch/", "PACT_WORK_DIR", "RELEASE_ROOT", "HOME/lfpo", "~/lfpo",
                                           "BASH_SOURCE", "SPG_GSM8K_CKPT", "BASELINE_DATA_DIR"))),
    ("B5", lambda l: re.match(r"(PROBE_VERDICT=|case \"\$\{SMOKE|NODES=|GPUS_PER_NODE=|N_CHUNKS=|VENV_ACTIVATE=|STACK=)", l)
                     or "nodes=2 devices=4" in l or "nodes=${NNODES" in l
                     or 'meta [ "NODES" ]' in l or "NNODES" in l or "$GPUS_PER_NODE" in l
                     or ('nproc' in l and 'int ( meta [ "OFFICIAL_GPUS" ] )' in l)),
    ("B7", lambda l: "activate_d1.sh" in l or "main_env" in l or "PACT_ENV_ACTIVATE" in l),
    ("B9", lambda l: "shlex . split ( m . group" in l or "TEST_OVR" in l or "resume_test_dtm.sbatch" in l or l.startswith("return [ 'tm.steps_per_h=20'")),
    ("B4", lambda l: l.startswith('echo "toy sudoku: not run')),
    ("B8", lambda l: l.startswith("+") and "#" in l),           # comment text inside repro.patch '+' lines
]


def comment_only_pairs(rm, add):
    """Shell/text lines whose code part (before ' #') is unchanged: only a trailing comment was edited or dropped."""
    code = lambda l: l.split(" #", 1)[0].strip()
    rc = {code(x) for x in rm}; ac = {code(x) for x in add}
    return {x for x in rm if code(x) in ac}, {x for x in add if code(x) in rc}


def docstring(l):
    return l.startswith('"""') or l.startswith("r\"\"\"")


def entry_for(rel, src_root):
    src_rel = rel
    if rel.endswith("/UPSTREAM.json"):
        src_rel = rel[: -len("UPSTREAM.json")] + "upstream/UPSTREAM.json"
    spath = os.path.join(src_root, "baselines", src_rel)
    rpath = os.path.join(B, rel)
    e = {"release": f"baselines/{rel}", "source": f"baselines/{src_rel}", "rename": False}
    if rel in NEW:
        e.update(mode="launch", source="(new file)"); return e, []
    if open(spath, "rb").read() == open(rpath, "rb").read():
        e["mode"] = "bytes"; return e, []
    if rel == "dam/repro.patch":   # regenerated: the research copy predates fix D13 (dam/DEVIATIONS.md); repro/ is what ran
        e.update(mode="launch", kind="regenerated: diff -ruN d1/upstream dam/repro (research copy predates D13)"); return e, []
    if rel.endswith(".md"):
        e.update(mode="launch", kind="doc (cleaned of cluster/job/account detail)"); return e, []
    if rel.endswith((".yaml", ".yml")):
        e["mode"] = "yaml"; return e, []
    e["mode"] = "code"
    a = v.code_lines(rpath, open(spath).read()); b = v.code_lines(rpath, open(rpath).read())
    rm, add = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if tag != "equal":
            rm += a[i1:i2]; add += b[j1:j2]
    groups, unexplained = {}, []
    crm, cadd = comment_only_pairs(rm, add) if not rpath.endswith(".py") else (set(), set())
    for side, lines in (("remove", rm), ("add", add)):
        for l in lines:
            gid = None
            if (side == "remove" and l in crm) or (side == "add" and l in cadd) or docstring(l):
                gid = "B4"
            else:
                for rid, pred in RULES:
                    if pred(l):
                        gid = rid; break
            if gid is None:
                unexplained.append(f"{side}: {l}"); continue
            groups.setdefault(gid, {"id": gid, "remove": [], "add": []})[side].append(l)
    e["allow"] = [groups[k] for k in sorted(groups)]
    return e, unexplained


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", required=True)
    args = ap.parse_args()
    files = sorted(os.path.relpath(os.path.join(d, f), B) for d, _, fs in os.walk(B) for f in fs if "__pycache__" not in d and not re.search(r"/(upstream|outputs)(/|$)", d))
    entries, bad = [], 0
    for rel in files:
        e, unexplained = entry_for(rel, args.source_root)
        entries.append(e)
        for u in unexplained:
            bad += 1; print(f"UNEXPLAINED {rel}: {u[:200]}")
    with open(os.path.join(ROOT, "tools", "source_map_baselines.json"), "w") as f:
        json.dump(entries, f, indent=1)
    from collections import Counter
    print(Counter(e["mode"] for e in entries), "unexplained lines:", bad)


if __name__ == "__main__":
    main()
