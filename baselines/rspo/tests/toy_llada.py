"""Tiny LLaDA for CPU tests: the PINNED modeling_llada.py / configuration_llada.py of snapshot 08b83a6f (loaded through
transformers' trust_remote_code from the cached snapshot), with only the size fields shrunk. Vocabulary, mask id (126336),
EOS (126081), block type, RoPE, RMSNorm and module names (q_proj/k_proj/v_proj/attn_out/ff_proj/up_proj/ff_out) are the
real model's, so the real tokenizer, d1's generate/forward_process and the official LoRA target list all apply unchanged."""
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "common")))
import model_load  # noqa: E402

TINY = dict(d_model=32, n_heads=2, n_kv_heads=2, n_layers=2, mlp_hidden_size=64, init_device="cpu")


def tiny_llada(seed=0, dtype=torch.float32):
    from transformers import AutoConfig, AutoModel
    snap = model_load.snapshot_path()
    cfg = AutoConfig.from_pretrained(snap, trust_remote_code=True)
    for k, v in TINY.items():
        setattr(cfg, k, v)
    torch.manual_seed(seed)
    model = AutoModel.from_config(cfg, trust_remote_code=True, torch_dtype=dtype)
    return model.to(dtype), snap


if __name__ == "__main__":
    m, snap = tiny_llada()
    n = sum(p.numel() for p in m.parameters())
    print(type(m).__module__, type(m).__name__, f"{n/1e6:.2f}M params", snap)
    print(sorted({name.split(".")[-1] for name, _ in m.named_modules()}))
    x = torch.randint(0, 126000, (2, 7))
    print(m(x).logits.shape, torch.isfinite(m(x).logits).all().item())
