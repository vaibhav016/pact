"""legacy_keys.py -- accept configs written for the research code, where PACT was called DOFB.

The release renamed the method's config keys mechanically, dofb_<name> -> pact_<name> (e.g. dofb_beta -> pact_beta,
dofb_tau_order -> pact_tau_order); every default is unchanged. translate_argv() rewrites an old YAML passed with --config
(and old --dofb_* command-line flags) to the new names, so a research-era config trains the same run. It does nothing
when no old key is present.
"""
import os
import sys
import tempfile

OLD, NEW = "dofb_", "pact_"


def _translate_mapping(cfg, source):
    out, renamed = {}, []
    for k, v in cfg.items():
        nk = NEW + k[len(OLD):] if isinstance(k, str) and k.startswith(OLD) else k
        if nk != k:
            renamed.append((k, nk))
        if nk in out and out[nk] != v:
            raise ValueError(f"{source}: both {k!r} and {nk!r} are set, to different values ({v!r} vs {out[nk]!r})")
        out[nk] = v
    return out, renamed


def translate_argv(argv):
    argv = list(argv)
    for i, a in enumerate(argv):
        if a.startswith("--" + OLD):
            argv[i] = "--" + NEW + a[2 + len(OLD):]
    path_idx = None
    for i, a in enumerate(argv):
        if a == "--config" and i + 1 < len(argv):
            path_idx = i + 1
        elif a.startswith("--config="):
            path_idx = i
    if path_idx is None:
        return argv
    raw = argv[path_idx]
    path = raw.split("=", 1)[1] if raw.startswith("--config=") else raw
    import yaml
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    new_cfg, renamed = _translate_mapping(cfg, path)
    if not renamed:
        return argv
    fd, tmp = tempfile.mkstemp(prefix="pact_cfg_", suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        yaml.safe_dump(new_cfg, f, sort_keys=False)
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"[legacy_keys] {path}: renamed {len(renamed)} research-era key(s) dofb_* -> pact_* ({tmp})", file=sys.stderr, flush=True)
    argv[path_idx] = ("--config=" + tmp) if raw.startswith("--config=") else tmp
    return argv
