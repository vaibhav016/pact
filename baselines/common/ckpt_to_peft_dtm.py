# [BASELINE-REPRO] Convert a DTM Lightning .ckpt into a plain PEFT adapter directory that PACT's eval.py loads.
#
# DTM saves the trained student adapter inside the Lightning checkpoint's `state_dict` under the `model_adapter.` prefix
# (dtm/lightning_module.py state_dict()); phase-boundary checkpoints put the EMA snapshot there. PACT's eval reads a PEFT
# directory (adapter_config.json + adapter_model.safetensors), which is what train.py's D7-EXPORT writes for the FINAL
# adapter. This does the same for ANY checkpoint (every eval-cadence checkpoint, or a phase-boundary one), CPU-only, without
# loading the 8B base: it re-keys the student weights and writes a LoraConfig matching the run's hyperparameters.
#
#   python ckpt_to_peft_dtm.py <checkpoint.ckpt> <out_dir> [--snapshot <path>]
import argparse
import json
import os
import sys

import torch
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_load  # noqa: E402

PREFIX = "model_adapter."


def convert(ckpt_path, out_dir, snapshot=None):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    weights = {k[len(PREFIX):]: v.to(torch.float32).contiguous() for k, v in sd.items() if k.startswith(PREFIX)}
    if not weights:
        raise SystemExit(f"no '{PREFIX}*' keys in {ckpt_path} (keys: {list(sd)[:4]}...) — not a DTM adapter checkpoint")
    hp = ckpt.get("hyper_parameters", {})
    from peft import LoraConfig, TaskType
    task = hp.get("peft_task_type", "CAUSAL_LM")
    cfg = LoraConfig(
        r=int(hp.get("lora_r", 128)),
        lora_alpha=int(hp.get("lora_alpha", 64)),
        lora_dropout=float(hp.get("lora_dropout", 0.0)),
        target_modules=list(hp.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"])),
        task_type=TaskType[task] if isinstance(task, str) and task in TaskType.__members__ else task,
        bias="none",
    )
    cfg.base_model_name_or_path = snapshot or model_load.snapshot_path()
    os.makedirs(out_dir, exist_ok=True)
    cfg.save_pretrained(out_dir)                                  # adapter_config.json
    save_file(weights, os.path.join(out_dir, "adapter_model.safetensors"))
    meta = {"source_ckpt": os.path.abspath(ckpt_path), "n_tensors": len(weights),
            "dtm_checkpoint_type": ckpt.get("dtm_checkpoint_type"), "tilt_a": ckpt.get("tilt_a"),
            "global_step": ckpt.get("global_step", ckpt.get("loops", {}) and None)}
    with open(os.path.join(out_dir, "DTM_CKPT_SOURCE.json"), "w") as f:
        json.dump(meta, f)
    print(f"[ckpt_to_peft] {ckpt_path} -> {out_dir}: {len(weights)} tensors, type={meta['dtm_checkpoint_type']}, "
          f"a={meta['tilt_a']}", flush=True)
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out_dir")
    ap.add_argument("--snapshot", default=None)
    a = ap.parse_args()
    convert(a.ckpt, a.out_dir, a.snapshot)
