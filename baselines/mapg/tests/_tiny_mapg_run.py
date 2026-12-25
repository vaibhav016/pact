"""Worker for test_mapg_tiny.py (venv_d1, CPU). One MAPG rollout + one compute_loss/backward on a tiny 2-layer LLaDA built
from the PINNED snapshot's modeling_llada.py, through the given code root's own map/config.py and map/trainer.py.

  python _tiny_mapg_run.py --root <mapg/upstream|mapg/repro> --out <dir> --mode single            (one process, G=2 local)
  torchrun --nproc_per_node 2 _tiny_mapg_run.py --root <repro> --out <dir> --mode ddp           (gloo, per-device 1, G=2)
  python _tiny_mapg_run.py --root <repro> --out <dir> --mode replay --rank r                     (rank r's DDP inputs, no DDP)

Real code paths used: TrlParser(DiffuGRPOConfig) on map/configs/gsm8k.yaml (sizes shrunk on the CLI), DiffuGRPOTrainer.generate,
_generate_and_score_completions (accelerate gather, RLOO, StepMerge old log-probs, K-segment sampling), compute_loss
(StepMerge token + position GSPO losses) on a PEFT LoRA model with MAPG's exact LoraConfig (r 128, alpha 64, dropout 0.05,
MAPG's target list). The reward is a deterministic toy (text length mod 7) so advantages are nonzero on gibberish.
"""
import argparse
import json
import os
import sys
import types
from collections import defaultdict

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(B, "common"))
DATA = os.environ.get("BASELINE_DATA_DIR", os.path.join(os.environ.get("PACT_WORK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")), "baseline_data"))


def toy_reward(prompts=None, completions=None, **kw):
    return [float(len(c[0]["content"]) % 7) / 7.0 for c in completions]


def tiny_llada():
    import model_load
    from transformers import AutoConfig, AutoModel
    snap = model_load.snapshot_path()
    cfg = AutoConfig.from_pretrained(snap, trust_remote_code=True)
    cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.mlp_hidden_size, cfg.init_device = 2, 64, 4, 4, 128, "cpu"
    torch.manual_seed(0)
    return AutoModel.from_config(cfg, trust_remote_code=True, torch_dtype=torch.float32), snap


def build(root, world, rank, noclip=False):
    sys.path.insert(0, root)
    from trl import TrlParser, ModelConfig
    from map.config import DiffuGRPOConfig
    from map.trainer import DiffuGRPOTrainer
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer
    from accelerate import Accelerator
    args, mcfg = TrlParser((DiffuGRPOConfig, ModelConfig)).parse_args_and_config(args=[
        "--config", os.path.join(root, "map", "configs", "gsm8k.yaml"), "--use_cpu", "true", "--bf16", "false",
        "--compute_dtype", "float32", "--output_dir", "/tmp/mapg_tiny_out", "--max_completion_length", "16",
        "--block_length", "8", "--diffusion_steps", "8", "--num_stepmerge_blocks", "4", "--stepmerge_sample_k_blocks", "2",
        "--num_generations", "2", "--max_prompt_length", "314", "--seed", "333"] +
        (["--clip_eps_low", "10", "--clip_eps_high", "10", "--position_clip_eps_low", "10", "--position_clip_eps_high", "10"]
         if noclip else []))
    model, snap = tiny_llada()
    tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=True)
    tok.pad_token = tok.eos_token
    model.config.use_cache = False
    peft_config = LoraConfig(r=mcfg.lora_r, lora_alpha=mcfg.lora_alpha,
                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
                             task_type="CAUSAL_LM", lora_dropout=mcfg.lora_dropout, use_dora=args.dora)
    torch.manual_seed(1)
    model = get_peft_model(model, peft_config)
    with torch.no_grad():  # nonzero LoRA B so that the policy differs from the base and every LoRA tensor gets a gradient
        g = torch.Generator().manual_seed(2)
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 1e-2)
    acc = Accelerator(cpu=True)
    t = object.__new__(DiffuGRPOTrainer)
    t.args, t.processing_class, t.accelerator = args, tok, acc
    t.model = t.model_wrapped = model
    t.is_deepspeed_enabled = False
    t.reward_funcs, t.reward_processing_classes = [toy_reward], [None]
    t.reward_weights = torch.ones(1)
    t.num_generations, t.num_iterations, t.max_prompt_length, t.beta = args.num_generations, args.num_iterations, args.max_prompt_length, 0.0
    t._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    t.log_completions = False
    t.state = types.SimpleNamespace(global_step=0)
    t.control = types.SimpleNamespace(should_evaluate=False)
    t._step = 0
    t._position_loss_args = types.SimpleNamespace(loss_type=args.position_loss_type, clip_eps=args.position_clip_eps,
                                                  clip_eps_low=args.position_clip_eps_low, clip_eps_high=args.position_clip_eps_high,
                                                  averaging_mode=args.position_averaging_mode)
    rows = [json.loads(l) for _, l in zip(range(4), open(os.path.join(DATA, "gsm8k_train.jsonl")))]
    return t, model, args, rows


def grads(model):
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", required=True, choices=["single", "ddp", "replay"])
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--noclip", action="store_true", help="clip eps 10/10 so no sequence is clipped (sync test sensitivity)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0")) if a.mode == "ddp" else a.rank
    t, model, args, rows = build(a.root, world, rank, a.noclip)
    row = rows[0]  # one prompt; G=2 completions (two local samples in 'single', one per rank in 'ddp')
    if a.mode == "replay":
        inputs = torch.load(os.path.join(a.out, f"ddp_inputs_rank{rank}.pt"), weights_only=False)
    else:
        local = [dict(row) for _ in range(2 if a.mode == "single" else 1)]
        torch.manual_seed(1000 + rank)  # TRL: set_seed(seed, device_specific=True) -> per-rank noise
        with torch.no_grad():
            inputs = t._generate_and_score_completions(local)
    model.train()
    if a.mode == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP
        wrapped = DDP(model)
    else:
        wrapped = model
    torch.manual_seed(2000 + rank)  # LoRA-dropout masks: identical between the DDP rank and its replay
    loss = t.compute_loss(wrapped, inputs)
    loss.backward()
    g = grads(model)
    tag = {"single": "single", "ddp": f"ddp_rank{rank}", "replay": f"replay_rank{rank}"}[a.mode]
    if a.mode == "ddp":
        torch.save(inputs, os.path.join(a.out, f"ddp_inputs_rank{rank}.pt"))
    if a.mode == "single":
        model.save_pretrained(os.path.join(a.out, "adapter"))  # what HF Trainer._save writes for a PEFT model
        base = model.get_base_model()
        x = torch.tensor([[1, 5, 9, 126336, 126336, 42, 7, 126336]])
        model.eval()
        with torch.no_grad():
            ref_logits = model(x).logits
        torch.save({"x": x, "logits": ref_logits}, os.path.join(a.out, "adapter_ref_logits.pt"))
        from safetensors.torch import save_file
        save_file({k: v.contiguous() for k, v in model.unload().state_dict().items()}, os.path.join(a.out, "base_tiny.safetensors"))
        _ = base
    torch.save({"loss": loss.detach(), "grads": g, "inputs": {k: v for k, v in inputs.items()},
                "metrics": {k: list(v) for k, v in t._metrics["train"].items()}}, os.path.join(a.out, f"{tag}.pt"))
    print(f"[tiny] {tag}: loss {loss.item():.10e}, {len(g)} grad tensors, |g| {sum(v.abs().sum().item() for v in g.values()):.6e}, "
          f"advantages {inputs['advantages'].tolist()}, sampled blocks {inputs['sampled_block_indices'][:2]}", flush=True)


if __name__ == "__main__":
    main()
