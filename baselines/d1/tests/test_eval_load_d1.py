"""Eval-loadability (PACT's main venv): a d1 checkpoint written by the real repro entry (toy run A) loads the way PACT's
agrpo/eval.py:152-153 loads every checkpoint -- PeftModel.from_pretrained(<LLaDA>, <checkpoint dir>) -- with every LoRA
tensor applied, and its tensor names follow the same scheme as a real 8B baseline checkpoint already evaluated by PACT's
chain (SPG GSM8K checkpoint-100, same LoRA target list), so the 8B adapters of a full run load the same way.
  python test_eval_load_d1.py --ckpt $PACT_WORK_DIR/d1_tests/toy_gsm8k/A/checkpoint-15
"""
import argparse
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toy_llada import tiny_llada  # noqa: E402

REAL = os.environ.get("SPG_GSM8K_CKPT", "")  # optional: a real SPG GSM8K checkpoint dir


def scheme(keys):
    return sorted({re.sub(r"\.blocks\.\d+\.", ".blocks.N.", k) for k in keys})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    a = ap.parse_args()
    from peft import PeftModel
    from safetensors.torch import load_file
    import peft
    import transformers
    ok = True
    base, _ = tiny_llada(seed=0)
    m = PeftModel.from_pretrained(base, a.ckpt)  # = agrpo/eval.py:153
    saved = load_file(os.path.join(a.ckpt, "adapter_model.safetensors"))
    sd = m.state_dict()
    applied = 0
    for k, v in saved.items():
        k2 = k.replace(".weight", ".default.weight")
        if k2 in sd and torch.equal(sd[k2].to(v.dtype), v):
            applied += 1
    good = applied == len(saved) and len(saved) > 0
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} PeftModel.from_pretrained (peft {peft.__version__}, transformers {transformers.__version__}): "
          f"{applied}/{len(saved)} saved LoRA tensors applied exactly")
    cfg = json.load(open(os.path.join(a.ckpt, "adapter_config.json")))
    adapted = sorted({k.split(".")[-3] for k in saved})
    print(f"INFO adapter_config target_modules {sorted(cfg['target_modules'])}; modules actually adapted {adapted} "
          f"(official quirk: o_proj/gate_proj/down_proj do not exist in LLaDA); r={cfg['r']} alpha={cfg['lora_alpha']}")
    good = adapted == ["k_proj", "q_proj", "up_proj", "v_proj"]
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} adapted modules = q_proj, k_proj, v_proj, up_proj (as in SPG/wd1/DMPO runs)")
    if os.path.exists(REAL):
        real = load_file(os.path.join(REAL, "adapter_model.safetensors"))
        same = scheme(saved) == scheme(real)
        ok &= same
        print(f"{'PASS' if same else 'FAIL'} tensor-name scheme identical to the real 8B SPG checkpoint {REAL} "
              f"({len(scheme(saved))} name patterns)")
    print("EVAL LOAD", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
