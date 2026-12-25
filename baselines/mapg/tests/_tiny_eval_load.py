"""Worker for test_mapg_tiny.py, run in PACT's MAIN venv: load the tiny MAPG adapter exactly as agrpo/eval.py:153 loads a
checkpoint (PeftModel.from_pretrained(model, <checkpoint dir>)) onto the same tiny base, and compare logits with the training
venv's. Prints max |diff| and the PEFT/transformers versions."""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))


def main():
    out = sys.argv[1]
    import model_load
    import peft
    import transformers
    from transformers import AutoConfig, AutoModel
    from peft import PeftModel
    from safetensors.torch import load_file
    snap = model_load.snapshot_path()
    cfg = AutoConfig.from_pretrained(snap, trust_remote_code=True)
    cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.mlp_hidden_size, cfg.init_device = 2, 64, 4, 4, 128, "cpu"
    base = AutoModel.from_config(cfg, trust_remote_code=True)
    base = base.float()
    base.load_state_dict(load_file(os.path.join(out, "base_tiny.safetensors")), strict=True)
    model = PeftModel.from_pretrained(base, os.path.join(out, "adapter"))  # agrpo/eval.py:153
    model.eval()
    ref = torch.load(os.path.join(out, "adapter_ref_logits.pt"))
    with torch.no_grad():
        logits = model(ref["x"]).logits
    d = (logits.float() - ref["logits"].float()).abs().max().item()
    n_lora = sum(1 for n, _ in model.named_parameters() if "lora_" in n)
    print(f"[eval-load] transformers {transformers.__version__} peft {peft.__version__}: {n_lora} LoRA tensors loaded; "
          f"max |logit diff| vs training venv {d:.3e} (logit scale {ref['logits'].abs().max().item():.3e})")
    print("EVAL LOAD", "PASS" if d < 1e-4 and n_lora > 0 else "FAIL")
    sys.exit(0 if d < 1e-4 and n_lora > 0 else 1)


if __name__ == "__main__":
    main()
