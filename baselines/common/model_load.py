"""LLaDA-8B-Instruct loading for the baselines: the same cached snapshot and the same load call as PACT.

PACT (pact/utils.py get_model_and_tokenizer, with configs/pact/*.yaml: dtype bfloat16, attn sdpa, load_in_4bit false):
    AutoModel.from_pretrained(<snapshot dir>, trust_remote_code=True, dtype=bfloat16, quantization_config=None)
transformers 4.49 (the baselines' pinned version) spells dtype `torch_dtype`. No quantization (user decision 2026-09-13:
the repos hard-code 4-bit NF4; removed). `model_cls` lets DMPO keep its official vendored Fast-dLLM LLaDA class.
"""
import hashlib
import os

import torch

MODEL_ID = "GSAI-ML/LLaDA-8B-Instruct"
EXPECTED_SNAPSHOT = "08b83a6feb34df1a6011b80c3c00c7563e963b07"  # the snapshot every run of the paper used
EXPECTED_MODELING_SHA256 = "98bac7e53fef0bb7ca01e3716c11a7f710d183e10dbb9783b88db9dbba2e3766"


def snapshot_path():
    from huggingface_hub import snapshot_download
    path = snapshot_download(MODEL_ID, revision=EXPECTED_SNAPSHOT, local_files_only=True)
    if os.path.basename(os.path.normpath(path)) != EXPECTED_SNAPSHOT:
        raise RuntimeError(f"LLaDA snapshot {path} is not the pinned {EXPECTED_SNAPSHOT}")
    with open(os.path.join(path, "modeling_llada.py"), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    if sha != EXPECTED_MODELING_SHA256:
        raise RuntimeError(f"modeling_llada.py sha256 {sha} != pinned {EXPECTED_MODELING_SHA256}")
    return path


def verify_bf16_unquantized(model, name="model"):
    n_params, bad_dtype = 0, []
    for pname, p in model.named_parameters():
        n_params += p.numel()
        if p.is_floating_point() and p.dtype != torch.bfloat16:
            bad_dtype.append((pname, str(p.dtype)))
    quant = [f"{n}:{type(m).__name__}" for n, m in model.named_modules()
             if any(s in type(m).__module__.lower() for s in ("bitsandbytes", "bnb")) or "4bit" in type(m).__name__.lower()]
    if bad_dtype:
        raise RuntimeError(f"{name}: non-bf16 parameters: {bad_dtype[:5]} (+{len(bad_dtype) - 5 if len(bad_dtype) > 5 else 0})")
    if quant:
        raise RuntimeError(f"{name}: quantized modules present: {quant[:5]}")
    if getattr(getattr(model, "config", None), "quantization_config", None) is not None:
        raise RuntimeError(f"{name}: config carries a quantization_config")
    if not (7.9e9 < n_params < 8.2e9):
        raise RuntimeError(f"{name}: {n_params} parameters, expected ~8.02e9 (LLaDA-8B)")
    return n_params


def load_llada_bf16(model_cls=None, **extra):
    from transformers import AutoModel
    path = snapshot_path()
    cls = model_cls or AutoModel
    model = cls.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16, **extra)
    n = verify_bf16_unquantized(model, cls.__name__)
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"[model_load] {cls.__module__}.{cls.__name__} from {path} | bf16 | no quantization | {n / 1e9:.3f}B params", flush=True)
    return model, path


def load_tokenizer(path=None):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path or snapshot_path(), trust_remote_code=True)
