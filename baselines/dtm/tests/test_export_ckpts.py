"""CPU test of tools/export_eval_ckpts.py on the eval checkpoints written by the CPU e2e run (tests/cpu_e2e_resume.py):
every ModelCheckpoint .ckpt becomes checkpoint-<global_step>/ (adapter_config.json + adapter_model.safetensors), PEFT loads
it onto a LLaDA model with the same tensors as the checkpoint's student adapter, --prune deletes the converted .ckpt and
keeps only the newest resume checkpoints, and a second run is a no-op.

  venv_dtm:  python test_export_ckpts.py --run <e2e root>/stop9      (a copy is made; the e2e output is not modified)
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DTM = os.path.dirname(HERE)
B = os.path.dirname(DTM)
sys.path.insert(0, os.path.join(B, "common"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    import model_load
    sys.path.insert(0, HERE)
    from cpu_e2e_resume import tiny_llada

    work = a.run.rstrip("/") + "-exporttest"
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(a.run, work)
    ck = os.path.join(work, "ckpts")
    # start from the state of a deadline-stopped chunk: the finished run's COMPLETE.json and export-final are set aside
    saved_complete, saved_final = os.path.join(work, "COMPLETE.saved"), os.path.join(work, "export-final.saved")
    os.replace(os.path.join(ck, "COMPLETE.json"), saved_complete)
    os.replace(os.path.join(work, "export-final"), saved_final)
    evals = sorted(p for p in glob.glob(os.path.join(ck, "checkpoint-*.ckpt")))
    steps = {}
    for p in evals:
        c = torch.load(p, map_location="cpu", weights_only=False)
        steps[int(c["global_step"])] = {k[len("model_adapter."):]: v for k, v in c["state_dict"].items()
                                        if k.startswith("model_adapter.")}
        assert c.get("dtm_checkpoint_type") == "mid_phase_eval_only" and "dtm_midphase_resume" not in c, p
    # make an extra (older) resume checkpoint so pruning has something to remove
    res = sorted(glob.glob(os.path.join(ck, "dtm-resume-step*.ckpt")))
    assert res, "no resume checkpoint in the e2e run"
    fake = os.path.join(ck, "dtm-resume-step1.ckpt")
    shutil.copy(res[0], fake)
    for sc in glob.glob(res[0] + ".rank*.pt"):
        shutil.copy(sc, fake + sc[len(res[0]):])
    keep_copy = {p: p + ".orig" for p in evals}
    for p, q in keep_copy.items():
        shutil.copy(p, q)
    cmd = [sys.executable, os.path.join(DTM, "tools", "export_eval_ckpts.py"), "--ckpts", ck, "--out", work, "--prune",
           "--keep-resume", "1", "--ckpt-freq", "5"]
    print(subprocess.check_output(cmd, text=True).strip())
    ok = True
    snap = model_load.snapshot_path()
    for gs, sd in sorted(steps.items()):
        d = os.path.join(work, f"checkpoint-{gs}")
        w = load_file(os.path.join(d, "adapter_model.safetensors"))
        same = set(w) == set(sd) and all(torch.equal(w[k], sd[k].float()) for k in sd)
        model = PeftModel.from_pretrained(tiny_llada(snap), d)
        from peft import get_peft_model_state_dict
        loaded = get_peft_model_state_dict(model)
        same_loaded = all(torch.equal(loaded[k].float(), sd[k].float()) for k in sd)
        cfg = json.load(open(os.path.join(d, "adapter_config.json")))
        print(f"checkpoint-{gs}: {len(w)} tensors, equal to the .ckpt student={same}, PEFT-loaded equal={same_loaded}, "
              f"r={cfg['r']} alpha={cfg['lora_alpha']} targets={sorted(cfg['target_modules'])}")
        ok &= same and same_loaded and cfg["r"] == 128 and cfg["lora_alpha"] == 64
    left = sorted(os.path.basename(p) for p in glob.glob(os.path.join(ck, "*.ckpt")))
    print("ckpts left after --prune:", left)
    ok &= not any(n.startswith("checkpoint-") and n != "last.ckpt" for n in left)
    ok &= "dtm-resume-step1.ckpt" not in left and not glob.glob(fake + ".rank*.pt")
    again = subprocess.check_output(cmd, text=True).strip()
    print("second run:", again)
    ok &= "nothing new" in again
    # N6: a re-run of a crashed chunk writes a NEW .ckpt under the SAME name for the same step -> must be re-exported
    import time
    p0 = sorted(keep_copy)[0]
    c = torch.load(keep_copy[p0], map_location="cpu", weights_only=False)
    gs0 = int(c["global_step"])
    k0 = next(k for k in c["state_dict"] if k.startswith("model_adapter."))
    c["state_dict"][k0] = c["state_dict"][k0] + 1.0
    time.sleep(1.1)
    torch.save(c, p0)
    third = subprocess.check_output(cmd, text=True).strip()
    w = load_file(os.path.join(work, f"checkpoint-{gs0}", "adapter_model.safetensors"))
    reexp = torch.equal(w[k0[len("model_adapter."):]], c["state_dict"][k0].float())
    print(f"re-run of step {gs0} under the same file name: {third.splitlines()[-1]} -> new tensors exported={reexp}")
    ok &= reexp
    for q in keep_copy.values():
        if os.path.exists(q):
            os.remove(q)
    # audit V4 F1: export-final only for a COMPLETE run, at COMPLETE's step; nothing off the grid reaches the eval scan
    have = lambda: sorted(int(x.rsplit("-", 1)[1]) for x in glob.glob(os.path.join(work, "checkpoint-*")) if x.rsplit("-", 1)[1].isdigit())  # noqa: E731
    fin = os.path.join(work, "export-final")
    shutil.copytree(saved_final, fin)
    json.dump({"global_step": 9}, open(os.path.join(fin, "DTM_EXPORT.json"), "w"))     # as the old per-chunk export at 9 did
    out = subprocess.check_output(cmd, text=True).strip()
    r1 = have()
    print(f"export-final at 9, no COMPLETE.json -> checkpoint-* {r1} | {out.splitlines()[0]}")
    ok &= r1 == sorted(steps)
    shutil.rmtree(fin)
    os.replace(saved_final, fin)                                    # the finished run's real export-final (step 14)
    os.replace(saved_complete, os.path.join(ck, "COMPLETE.json"))
    shutil.copytree(os.path.join(work, f"checkpoint-{gs0}"), os.path.join(work, "checkpoint-7"))   # a stray off-grid dir
    out = subprocess.check_output(cmd, text=True).strip()
    r2 = have()
    print(f"COMPLETE at 14 + export-final at 14 + stray checkpoint-7 -> checkpoint-* {r2} (grid {sorted(steps)} + final 14); "
          f"stray moved={os.path.isdir(os.path.join(work, 'offgrid-checkpoints', 'step-7'))}")
    ok &= r2 == sorted(steps) + [14] and os.path.isdir(os.path.join(work, "offgrid-checkpoints", "step-7"))
    print("[export-test]", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
