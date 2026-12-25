"""Train the GSM8K or MATH adapter: python -m map.train --config map/configs/gsm8k.yaml."""

import os
import sys

import torch
from accelerate import PartialState
from peft import LoraConfig
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
from trl import ModelConfig, TrlParser

from .config import DiffuGRPOConfig
from .data_utils import get_gsm8k_questions, get_math_questions, set_random_seed
from .reward_func import (
    boxed_and_answer_tags_format_reward,
    correctness_reward_func,
    correctness_reward_func_math,
    int_reward_func,
    soft_format_reward_func,
    strict_format_reward_func,
    xmlcount_reward_func,
)
from .trainer import DiffuGRPOTrainer

# [BASELINE-REPRO] PACT task layer, PACT model loading, runtime guards (baselines/common). Deviations: ../../DEVIATIONS.md
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "common")))
import tasklayer  # noqa: E402
import model_load  # noqa: E402
from callbacks_hf import ParamSyncGuard, RoundGuard, RoundAlignedDeadline, SamplerEpochReplay  # noqa: E402

PREPARED_TASKS = ("gsm8k", "math", "countdown", "sudoku")  # [BASELINE-REPRO] tasks whose PACT rows/rewards are wired


def assert_no_prompt_truncation(dataset, tokenizer, max_prompt_length):
    """[BASELINE-REPRO] D-PROMPTLEN: raise unless every row's prompt fits in max_prompt_length tokens."""
    from trl.data_utils import maybe_apply_chat_template
    longest = max(len(tokenizer(maybe_apply_chat_template({"prompt": p}, tokenizer)["prompt"], add_special_tokens=False)["input_ids"])
                  for p in dataset["prompt"])
    if max_prompt_length is not None and longest > max_prompt_length:
        raise ValueError(f"[BASELINE-REPRO] longest prompt {longest} tokens > max_prompt_length {max_prompt_length}: "
                         "it would be left-truncated (D-PROMPTLEN)")
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"[BASELINE-REPRO] longest prompt {longest} tokens <= max_prompt_length {max_prompt_length}", flush=True)
    return longest


def main(grpo_config, model_config):
    if not torch.cuda.is_available():
        raise RuntimeError("Training the NF4 LLaDA model requires a CUDA GPU.")
    # [BASELINE-REPRO] D2-BF16: the official load_in_4bit=true requirement is inverted (no quantization); use_peft stays required.
    if model_config.load_in_4bit or not model_config.use_peft:
        raise ValueError("[BASELINE-REPRO] this reproduction requires load_in_4bit=false (D2-BF16) and use_peft=true.")
    set_random_seed(grpo_config.seed)
    # [BASELINE-REPRO] D1-TASKLAYER: the official GSM8K/MATH loaders and reward functions are replaced by PACT's rows and
    # PACT's reward components x the d1-family official-maximum factor (MAPG's reward_func.py = d1's for GSM8K and MATH;
    # Countdown/Sudoku follow d1/SPG, paper App. B). The official shuffle(seed) below is kept.
    task = grpo_config.dataset
    if task not in PREPARED_TASKS:
        raise NotImplementedError(f"[BASELINE-REPRO] dataset {task!r} not prepared: {PREPARED_TASKS}")
    dataset, data_meta = tasklayer.load_train_rows(task)
    reward_functions, reward_factor = tasklayer.reward_functions(task, "d1")
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"[BASELINE-REPRO] PACT rows: {data_meta['num_rows']} (jsonl sha256 {data_meta['jsonl_sha256']}); "
              f"rewards: {tasklayer.describe(task, 'd1')}", flush=True)
    # [BASELINE-REPRO] D-PROMPTLEN: fail fast if any PACT prompt would be left-truncated by trainer.py:701-703; lengths are
    # measured exactly as the trainer tokenizes (maybe_apply_chat_template + add_special_tokens=False, trainer.py:688-697).
    assert_no_prompt_truncation(dataset, AutoTokenizer.from_pretrained(model_load.snapshot_path(), trust_remote_code=True),
                                grpo_config.max_prompt_length)
    dataset = dataset.shuffle(seed=grpo_config.seed)

    compute_dtype = getattr(torch, grpo_config.compute_dtype)
    grpo_config.fp16 = compute_dtype == torch.float16
    grpo_config.bf16 = compute_dtype == torch.bfloat16
    # [BASELINE-REPRO] D2-BF16: the NF4 BitsAndBytesConfig is removed; the pinned snapshot 08b83a6f is loaded as PACT loads
    # it (bf16, no quantization, common/model_load.py asserts) with the official device_map and attention kwargs.
    if compute_dtype != torch.bfloat16:
        raise ValueError("[BASELINE-REPRO] compute_dtype must be bfloat16 (PACT's precision)")
    model_kwargs = {}
    if model_config.attn_implementation is not None:
        model_kwargs["attn_implementation"] = model_config.attn_implementation
    model, snapshot = model_load.load_llada_bf16(device_map={"": PartialState().local_process_index}, **model_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    model.config.use_cache = False
    # [BASELINE-REPRO] D9-ACTCKPT: LLaDA's own activation checkpointing (the call PACT makes), only on a memory-probe verdict.
    if os.environ.get("BASELINE_ACT_CKPT"):
        if os.environ["BASELINE_ACT_CKPT"] != "whole_layer":  # LLaDA compares enum values: a typo would silently mean off
            raise ValueError(f"BASELINE_ACT_CKPT must be 'whole_layer', got {os.environ['BASELINE_ACT_CKPT']!r}")
        model.model.set_activation_checkpointing(os.environ["BASELINE_ACT_CKPT"])
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[BASELINE-REPRO] activation checkpointing: {os.environ['BASELINE_ACT_CKPT']}", flush=True)
    peft_config = LoraConfig(
        r=model_config.lora_r,
        lora_alpha=model_config.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
        task_type="CAUSAL_LM",
        lora_dropout=model_config.lora_dropout,
        use_dora=grpo_config.dora,
    )
    # [BASELINE-REPRO] D3-GUARDS / D4-RESUME: logging/assertion callbacks, round-aligned deadline save, sampler epoch replay.
    callbacks = [ParamSyncGuard(), RoundGuard(mu=grpo_config.num_iterations),
                 RoundAlignedDeadline(mu=grpo_config.num_iterations), SamplerEpochReplay()]
    trainer = DiffuGRPOTrainer(
        model=model,
        args=grpo_config,
        peft_config=peft_config,
        processing_class=tokenizer,
        reward_funcs=reward_functions,
        train_dataset=dataset,
        callbacks=callbacks,
    )
    # [BASELINE-REPRO] D4-RESUME: ≤2 h Slurm chunks resume from the newest round-aligned checkpoint (set by the launcher).
    resume = grpo_config.resume_from_checkpoint or os.environ.get("BASELINE_RESUME_FROM") or None
    if resume and grpo_config.ignore_data_skip:
        raise ValueError("Resuming rollout reuse requires ignore_data_skip=false")
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(grpo_config.output_dir)


if __name__ == "__main__":
    grpo_config, model_config = TrlParser((DiffuGRPOConfig, ModelConfig)).parse_args_and_config()
    main(grpo_config, model_config)

# Modification notice: Adapted for Mask-Aware Policy Gradients.
