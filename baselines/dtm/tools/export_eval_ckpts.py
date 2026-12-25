"""[BASELINE-REPRO] Turn a DTM run's eval-cadence Lightning checkpoints into the checkpoint-<global_step>/ PEFT directories that
PACT's evaluation (scripts/eval_checkpoints.sh -> pact/eval.py) scans for, and prune what is no longer needed. CPU only.

  python export_eval_ckpts.py --ckpts <run>/ckpts --out <run> [--prune] [--keep-resume 2]

* eval checkpoints = ModelCheckpoint files (`checkpoint-<a>-<counter>[-vN].ckpt`, every ckpt_freq optimizer steps; the name is not unique across a resume, so the global_step stored inside each file is what is used): student
  adapter under `model_adapter.*` -> <out>/checkpoint-<global_step>/ via common/ckpt_to_peft_dtm.py (adapter_config.json +
  adapter_model.safetensors + DTM_CKPT_SOURCE.json). If a crashed chunk was re-run, the newest file for a step wins.
* <run>/export-final (train.py D7-EXPORT, written when the run completes) is copied to checkpoint-<its global_step> when no
  eval checkpoint exists for that step (Sudoku ends at a_end, step 5120, which is not a multiple of ckpt_freq).
* --prune: delete each eval .ckpt once its PEFT directory is written and re-read; keep only the newest --keep-resume
  deadline resume checkpoints (dtm-resume-step*.ckpt + their per-rank sidecars). Phase-boundary checkpoints and last.ckpt are
  never deleted.
"""
import argparse
import glob
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
import ckpt_to_peft_dtm  # noqa: E402

EVAL_RE = re.compile(r"^checkpoint-[0-9.]+-[0-9.]+(-v\d+)?\.ckpt$")  # upstream name: checkpoint-{a:.2f}-{counter}; the counter is a logged float ("1.0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prune", action="store_true")
    ap.add_argument("--keep-resume", type=int, default=2)
    ap.add_argument("--ckpt-freq", type=int, required=True, help="eval cadence in optimizer steps (configs/<task>.sh CKPT_FREQ)")
    a = ap.parse_args()

    by_step = {}
    for p in sorted(glob.glob(os.path.join(a.ckpts, "*.ckpt"))):
        if not EVAL_RE.match(os.path.basename(p)):
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if ck.get("dtm_checkpoint_type") != "mid_phase_eval_only":
            continue
        gs = int(ck["global_step"])
        del ck
        if gs % a.ckpt_freq != 0:   # ModelCheckpoint(every_n_train_steps) only fires on the grid; anything else is refused
            print(f"[export] WARNING: {os.path.basename(p)} is at step {gs}, off the {a.ckpt_freq}-step grid: not exported",
                  flush=True)
            continue
        if gs not in by_step or os.path.getmtime(p) > os.path.getmtime(by_step[gs]):
            by_step[gs] = p
    written = []
    for gs, p in sorted(by_step.items()):
        dest = os.path.join(a.out, f"checkpoint-{gs}")
        # A step is skipped only if its PEFT dir was converted from THIS file: same path, mtime and size (audit V3 N6). A
        # re-run of a crashed chunk rewrites the same file name, so the path alone would keep the crashed branch's adapter.
        src = {"source_ckpt": os.path.abspath(p), "mtime": os.path.getmtime(p), "size": os.path.getsize(p)}
        src_meta = os.path.join(dest, "EXPORT_SOURCE.json")
        if os.path.exists(src_meta) and json.load(open(src_meta)) == src and \
                os.path.exists(os.path.join(dest, "adapter_model.safetensors")):
            pass
        else:
            tmp = dest + ".tmp"
            shutil.rmtree(tmp, ignore_errors=True)
            ckpt_to_peft_dtm.convert(p, tmp)
            json.dump(src, open(os.path.join(tmp, "EXPORT_SOURCE.json"), "w"))
            shutil.rmtree(dest, ignore_errors=True)
            os.replace(tmp, dest)
            written.append(gs)
        n = len(load_file(os.path.join(dest, "adapter_model.safetensors")))
        if n == 0:
            raise SystemExit(f"{dest}: empty adapter")
        if a.prune:
            os.remove(p)
    # export-final is the run's last adapter; it is exported only for a COMPLETE run and only at COMPLETE's step (audit V4
    # F1: an export-final from a deadline-stopped chunk became an off-grid checkpoint). Sudoku ends at a_end (5,120), off the
    # 200-step grid; GSM8K / MATH / Countdown end at 7,200, which the grid already has.
    final = os.path.join(a.out, "export-final")
    complete = os.path.join(a.ckpts, "COMPLETE.json")
    final_step = int(json.load(open(complete))["global_step"]) if os.path.exists(complete) else None
    if os.path.exists(os.path.join(final, "DTM_EXPORT.json")) and final_step is None:
        print("[export] export-final present but the run is not COMPLETE: not exported", flush=True)
    if os.path.exists(os.path.join(final, "DTM_EXPORT.json")) and final_step is not None:
        gs = int(json.load(open(os.path.join(final, "DTM_EXPORT.json")))["global_step"])
        if gs != final_step:
            raise SystemExit(f"export-final is at step {gs} but COMPLETE.json says {final_step}")
        dest = os.path.join(a.out, f"checkpoint-{gs}")
        fsrc = {"source_ckpt": os.path.abspath(final), "mtime": os.path.getmtime(os.path.join(final, "adapter_model.safetensors"))}
        fmeta = os.path.join(dest, "EXPORT_SOURCE.json")
        stale = os.path.exists(fmeta) and json.load(open(fmeta)).get("source_ckpt") == fsrc["source_ckpt"] and \
            json.load(open(fmeta)) != fsrc
        if not os.path.exists(os.path.join(dest, "adapter_model.safetensors")) or stale:
            shutil.rmtree(dest, ignore_errors=True)
            shutil.copytree(final, dest)
            json.dump(fsrc, open(fmeta, "w"))
            written.append(gs)
    if a.prune and a.keep_resume >= 1:
        res = sorted(glob.glob(os.path.join(a.ckpts, "dtm-resume-step*.ckpt")),
                     key=lambda q: int(re.search(r"step(\d+)\.ckpt$", q).group(1)))
        for q in res[:-a.keep_resume]:
            for f in [q] + glob.glob(q + ".rank*.pt"):
                os.remove(f)
            print(f"[export] pruned resume checkpoint {os.path.basename(q)}", flush=True)
    have = sorted(int(d.rsplit("-", 1)[1]) for d in glob.glob(os.path.join(a.out, "checkpoint-*"))
                  if re.search(r"checkpoint-\d+$", d))
    # Grid audit: every checkpoint-<step> the eval chain will see must be on the grid or the COMPLETE final step. Anything
    # else (e.g. written by an older exporter) is moved out of the eval chain's scan, not deleted.
    for gs in [g for g in have if g % a.ckpt_freq != 0 and g != final_step]:
        dst = os.path.join(a.out, "offgrid-checkpoints", f"step-{gs}")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.rmtree(dst, ignore_errors=True)
        os.replace(os.path.join(a.out, f"checkpoint-{gs}"), dst)
        print(f"[export] WARNING: checkpoint-{gs} is off the grid and not the final step: moved to {dst}", flush=True)
        have.remove(gs)
    print(f"[export] wrote {written or 'nothing new'}; checkpoint-* now: {len(have)} ({have[:3]}..{have[-3:]})", flush=True)


if __name__ == "__main__":
    main()
