#!/usr/bin/env python3
"""verify_against_source.py -- prove that the released code is the code that produced the paper's results.

For every entry of the source maps (tools/source_map*.json) this script compares the released file with the original
research-repository file it was packaged from and prints every difference that is not
  (a) the mechanical rename map (RENAME below, applied to the SOURCE file), or
  (b) a comment / blank-line / whitespace-only change (Python: token stream without COMMENT/NL tokens), or
  (c) an allowlisted change: an entry of the file's "allow" list, documented with a justification in VERIFICATION.md.

Why the rename is applied forwards (to the source) rather than inversely (to the release): the word "PACT" already occurs
in comments of the research code, so the inverse map pact->dofb is not a function on the released text, while the forward
map dofb->pact is. Applying the forward map to the source and comparing with the release proves the same statement
("release == rename(source)") without ambiguity.

Modes per entry:
  code   Python: tokenize both files, drop COMMENT/NL/ENCODING tokens, compare the remaining token streams line by line.
         Shell and other text: drop full-line comments and blank lines, strip trailing whitespace, compare lines.
  yaml   parse both files; compare the key/value mappings. Keys listed in "allow_keys" may differ (documented values).
  bytes  byte-identical (data files, licenses, unchanged upstream files).
  launch rewritten launch script: not compared (listed so the report is complete).

Each allow entry: {"id": "A3", "remove": [code lines that may disappear], "add": [code lines that may appear]};
lines that would expose private paths of the research environment are stored as "remove_sha256"/"add_sha256"
(sha256 of the normalised line, see --redact) so the proof can be re-run without publishing them.
Lines are compared after whitespace normalisation (runs of blanks -> one blank, ends stripped) and, for Python, after
comment removal. A difference passes only if every removed and every added line is covered by an allow entry of that
file. Exit status 0 iff no unexplained difference remains and every source file exists.

Usage:
  python tools/verify_against_source.py --source-root /path/to/research/repo [--map tools/source_map.json ...] [-v]
"""
import argparse
import ast
import difflib
import glob
import hashlib
import io
import json
import os
import re
import sys
import textwrap
import tokenize

HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE_ROOT = os.path.dirname(HERE)

# Mechanical rename: research name -> release name. Order matters (longest / most specific first).
RENAME = [
    ("DOFB", "PACT"),
    ("Dofb", "Pact"),
    ("dofb", "pact"),
]


def apply_rename(text):
    for a, b in RENAME:
        text = text.replace(a, b)
    return text


def norm(line):
    return re.sub(r"\s+", " ", line).strip()


def py_code_lines(text, depth=False):
    """Return the code of a Python file as a list of normalised logical-line strings, comments and blank lines removed.
    With depth=True each line is prefixed by its block depth ("<n>| "), so moving a statement into or out of a block is
    a difference."""
    out, cur, level = [], [], 0
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return [norm(l) for l in text.splitlines() if norm(l) and not norm(l).startswith("#")]
    for tok in toks:
        tt, s = tok.type, tok.string
        if tt == tokenize.INDENT:
            level += 1
            continue
        if tt == tokenize.DEDENT:
            level -= 1
            continue
        if tt in (tokenize.COMMENT, tokenize.NL, tokenize.ENCODING, tokenize.ENDMARKER):
            continue
        if tt == tokenize.NEWLINE:
            if cur:
                out.append((f"{level}| " if depth else "") + norm(" ".join(cur)))
            cur = []
            continue
        cur.append(s)
    if cur:
        out.append((f"{level}| " if depth else "") + norm(" ".join(cur)))
    return out


def strip_depth(x):
    m = re.match(r"^-?\d+\| (.*)$", x)
    return m.group(1) if m else x


def _strip_docstrings_and_allowed(tree, src_lines, allowed, path):
    """Drop docstrings, and every statement whose first source line is an allowlisted line, from an AST (in place)."""
    def first_line_allowed(st):
        seg = textwrap.dedent("\n".join(src_lines[st.lineno - 1:getattr(st, "end_lineno", st.lineno)])) + "\n"
        logical = py_code_lines(seg)
        n = logical[0] if logical else ""
        return n in allowed or line_sha(n) in allowed
    def walk(node):
        for field in ("body", "orelse", "finalbody", "handlers"):
            stmts = getattr(node, field, None)
            if not isinstance(stmts, list):
                continue
            keep = []
            for i, st in enumerate(stmts):
                if not isinstance(st, ast.AST):
                    keep.append(st); continue
                if (i == 0 and field == "body" and isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                        and isinstance(st, ast.Expr) and isinstance(getattr(st, "value", None), ast.Constant)
                        and isinstance(st.value.value, str)):
                    continue
                if isinstance(st, ast.stmt) and first_line_allowed(st):
                    continue
                walk(st)
                keep.append(st)
            setattr(node, field, keep)
    walk(tree)
    return tree


def ast_problems(stext, rtext, allow_rm, allow_add, path):
    """Compare the two files' ASTs (docstrings removed; allowlisted statements removed from the side they belong to)."""
    try:
        a = ast.parse(stext); b = ast.parse(rtext)
    except SyntaxError as ex:
        return [f"AST: cannot parse ({ex})"]
    a = _strip_docstrings_and_allowed(a, stext.splitlines(), set(allow_rm), path)
    b = _strip_docstrings_and_allowed(b, rtext.splitlines(), set(allow_add), path)
    da, db = ast.dump(a, include_attributes=False), ast.dump(b, include_attributes=False)
    if da == db:
        return []
    sm = difflib.SequenceMatcher(a=da, b=db, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            return [f"AST differs near: source ...{da[max(0, i1 - 120):i2 + 120]}... / release ...{db[max(0, j1 - 120):j2 + 120]}..."]
    return ["AST differs"]


def text_code_lines(text):
    out = []
    for l in text.splitlines():
        n = norm(l)
        if not n or n.startswith("#"):
            continue
        out.append(n)
    return out


def code_lines(path, text):
    return py_code_lines(text, depth=True) if path.endswith(".py") else text_code_lines(text)


def allow_norm(x, path):
    """Normalise an allowlisted line exactly as the compared code lines are normalised."""
    if path.endswith(".py"):
        return norm(" ".join(py_code_lines(x + "\n"))) or norm(x)
    return norm(x)


def line_sha(x):
    return "sha256:" + hashlib.sha256(x.encode("utf-8", "surrogateescape")).hexdigest()


def allowed_lines(e, path):
    """Allowed removed/added lines of an entry: plain text ("remove"/"add") or, for lines that would leak private
    detail of the research environment (paths, account names), their sha256 ("remove_sha256"/"add_sha256", each
    "sha256:<hex>" of the normalised line)."""
    rm, add = [], []
    for a in e.get("allow", []):
        rm += [allow_norm(x, path) for x in a.get("remove", [])] + list(a.get("remove_sha256", []))
        add += [allow_norm(x, path) for x in a.get("add", [])] + list(a.get("add_sha256", []))
    return rm, add


SENSITIVE = re.compile(os.environ.get("PACT_REDACT_REGEX", r"/scratch|/home/|\$HOME|~/|\$SCRATCH"), re.I)


def redact_map(path):
    """Rewrite a source map in place: every allowlisted line that matches SENSITIVE is replaced by its hash."""
    with open(path) as f:
        entries = json.load(f)
    n = 0
    for e in entries:
        rpath = e["release"]
        for a in e.get("allow", []):
            for key in ("remove", "add"):
                keep, hashed = [], list(a.get(key + "_sha256", []))
                for x in a.get(key, []):
                    if SENSITIVE.search(x):
                        hashed.append(line_sha(allow_norm(x, rpath))); n += 1
                    else:
                        keep.append(x)
                a[key] = keep
                if hashed:
                    a[key + "_sha256"] = hashed
    with open(path, "w") as f:
        json.dump(entries, f, indent=1)
    return n


def yaml_load(text):
    import yaml
    return yaml.safe_load(text) or {}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def check_entry(e, source_root, verbose):
    rel, src = e["release"], e["source"]
    rpath = os.path.join(RELEASE_ROOT, rel)
    spath = src if os.path.isabs(src) else os.path.join(source_root, src)
    mode = e.get("mode", "code")
    if not os.path.exists(rpath):
        return "MISSING-RELEASE", [f"release file {rel} does not exist"], 0
    if mode == "launch":
        return "LAUNCH", [], 0
    if not os.path.exists(spath):
        return "MISSING-SOURCE", [f"source file {spath} does not exist"], 0
    if mode == "bytes":
        if sha256(rpath) == sha256(spath):
            return "IDENTICAL", [], 0
        return "DIFF", [f"bytes differ: {rel} vs {src}"], 0
    with open(spath, encoding="utf-8", errors="surrogateescape") as f:
        stext = f.read()
    with open(rpath, encoding="utf-8", errors="surrogateescape") as f:
        rtext = f.read()
    if e.get("rename", False):
        stext = apply_rename(stext)
    if mode == "yaml":
        a, b = yaml_load(stext), yaml_load(rtext)
        allow_keys = e.get("allow_keys", {})
        problems = []
        for k in sorted(set(a) | set(b)):
            if a.get(k, "<absent>") != b.get(k, "<absent>"):
                if k in allow_keys:
                    continue
                problems.append(f"key {k!r}: source={a.get(k, '<absent>')!r} release={b.get(k, '<absent>')!r}")
        n_allowed = sum(1 for k in allow_keys if a.get(k, "<absent>") != b.get(k, "<absent>"))
        if problems:
            return "DIFF", problems, n_allowed
        return ("ALLOWLISTED" if n_allowed else "IDENTICAL"), [], n_allowed
    # code mode
    sl, rl = code_lines(spath, stext), code_lines(rpath, rtext)
    allow_rm, allow_add = allowed_lines(e, rpath)
    astp = ast_problems(stext, rtext, allow_rm, allow_add, rpath) if rpath.endswith(".py") else []
    if sl == rl:
        if astp:
            return "DIFF", astp, 0
        return ("IDENTICAL" if stext == rtext else "COMMENTS-ONLY"), [], 0
    problems, n_allowed = [], 0
    sm = difflib.SequenceMatcher(a=sl, b=rl, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        for x in sl[i1:i2]:
            if strip_depth(x) in allow_rm or line_sha(strip_depth(x)) in allow_rm:
                n_allowed += 1
            else:
                problems.append(f"- {x}")
        for x in rl[j1:j2]:
            if strip_depth(x) in allow_add or line_sha(strip_depth(x)) in allow_add:
                n_allowed += 1
            else:
                problems.append(f"+ {x}")
    problems += astp
    if problems:
        return "DIFF", problems, n_allowed
    return "ALLOWLISTED", [], n_allowed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-root", default=os.environ.get("PACT_SOURCE_ROOT", ""),
                    help="root of the original research repository (env PACT_SOURCE_ROOT)")
    ap.add_argument("--map", action="append", default=None, help="source map JSON (default: tools/source_map*.json)")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--redact", action="store_true", help="rewrite the maps so allowlisted lines with private detail are stored as sha256 only")
    args = ap.parse_args()
    if args.redact:
        for m in args.map or sorted(glob.glob(os.path.join(HERE, "source_map*.json"))):
            print(f"[redact] {m}: {redact_map(m)} line(s) hashed")
    if not args.source_root or not os.path.isdir(args.source_root):
        sys.exit("--source-root (or PACT_SOURCE_ROOT) must point at the research repository this release was packaged from")
    maps = args.map or sorted(glob.glob(os.path.join(HERE, "source_map*.json")))
    entries = []
    for m in maps:
        with open(m) as f:
            entries += json.load(f)
    counts, bad = {}, 0
    for e in entries:
        status, problems, n_allowed = check_entry(e, args.source_root, args.verbose)
        counts[status] = counts.get(status, 0) + 1
        ids = ",".join(a["id"] for a in e.get("allow", [])) or ",".join(sorted(e.get("allow_keys", {})))
        if problems or status.startswith("MISSING"):
            bad += 1
            print(f"[FAIL] {e['release']}  <-  {e['source']}  ({status})")
            for p in problems[:200]:
                print(f"         {p}")
        elif args.verbose or status == "ALLOWLISTED":
            extra = f"  [{n_allowed} allowlisted line(s)/key(s): {ids}]" if status == "ALLOWLISTED" else ""
            print(f"[ok]   {status:13s} {e['release']}{extra}")
    print("\nsummary: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + f"  |  files with unexplained differences: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
