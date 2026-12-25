import os
import sys
import torch
import torch.distributed as dist
import wandb
from data_utils import (
    get_countdown_questions,
    get_gsm8k_questions,
    get_math_questions,
    get_sudoku_questions,
    set_random_seed,
)
from peft import LoraConfig
from reward_func import (
    boxed_and_answer_tags_format_reward,
    correctness_reward_func,
    correctness_reward_func_math,
    countdown_reward_func,
    int_reward_func,
    soft_format_reward_func,
    strict_format_reward_func,
    sudoku_reward_func,
    xmlcount_reward_func,
)

# Custom imports
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
from trl import ModelConfig, TrlParser

from wd1.eval.countdown import CTDDataset
from wd1.eval.gsm8k import GSM8KDataset
from wd1.eval.math500 import MATH500Dataset
from wd1.eval.sudoku import SudokuDataset
from wd1.trainers.diffu_grpo_config import DiffuGRPOConfig
from wd1.trainers.diffu_grpo_trainer import DiffuGRPOTrainer
from wd1.trainers.eval_callback import AccuracyEvalCallback
from wd1.trainers.rev_grpo_ref_pol_trainer import RevDiffuRefPolGRPOTrainer
from wd1.trainers.rev_grpo_trainer import RevDiffuGRPOTrainer
from wd1.trainers.rev_grpo_trainer_psr import RevPSRDiffuGRPOTrainer

# Custom imports

# [BASELINE-REPRO] PACT task layer, PACT model loading, runtime guards (baselines/common). Deviations: ../../DEVIATIONS.md
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "common")))
import tasklayer  # noqa: E402
import model_load  # noqa: E402
from callbacks_hf import ParamSyncGuard, RoundGuard, RoundAlignedDeadline, SamplerEpochReplay  # noqa: E402

PREPARED_TASKS = ("gsm8k", "math", "countdown", "sudoku")  # [BASELINE-REPRO] tasks whose PACT rows/rewards are wired and audited
# [BASELINE-REPRO] official --dataset value -> PACT task (SPG names its solution-split Sudoku "sudoku_new")
TASK_OF = {"gsm8k": "gsm8k", "math": "math", "countdown": "countdown", "sudoku": "sudoku", "sudoku_new": "sudoku"}

DATASET_MAP = {
    "gsm8k": GSM8KDataset,
    "math": MATH500Dataset,
    "countdown": CTDDataset,
    "sudoku": SudokuDataset,
}

SUB_SAMPLE_MAP = {
    "gsm8k": 250,
    "math": 250,
    "countdown": -1,
    "sudoku": -1,
}


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def main(grpo_config, model_config):
    # Set seed for reproducibility
    set_random_seed(grpo_config.seed)

    # [BASELINE-REPRO] D1-TASKLAYER: the official dataset/reward selection, shuffle(seed) and "last 500" split are replaced
    # by PACT's rows (already in PACT's seed-333 order) and PACT's reward components x official-max factor.
    val_dataset = None
    task = TASK_OF.get(grpo_config.dataset)
    if task not in PREPARED_TASKS:
        raise NotImplementedError(f"[BASELINE-REPRO] dataset {grpo_config.dataset!r} not prepared yet: {PREPARED_TASKS}")
    train_set, data_meta = tasklayer.load_train_rows(task)
    reward_functions, reward_factor = tasklayer.reward_functions(task, "d1")
    if is_main_process():
        print(f"[BASELINE-REPRO] PACT rows: {data_meta['num_rows']} (jsonl sha256 {data_meta['jsonl_sha256']}); "
              f"rewards: {tasklayer.describe(task, 'd1')}", flush=True)

    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # [BASELINE-REPRO] D2-BF16: official 4-bit NF4 BitsAndBytesConfig removed; the pinned LLaDA-8B-Instruct snapshot is loaded
    # exactly as PACT loads it (bf16, no quantization), then moved to the device as in the official script.
    model, snapshot = model_load.load_llada_bf16()
    model = model.to(device)

    tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    model.config.use_cache = False

    # [BASELINE-REPRO] D9-ACTCKPT (user 2026-09-14: only where a memory test shows the official batch does not fit in bf16):
    # LLaDA's own activation checkpointing, exactly as PACT enables it (agrpo/train.py: model.model.set_activation_checkpointing).
    # Recomputes activations in backward; same arithmetic, lower memory, slower. Off unless BASELINE_ACT_CKPT is set.
    if os.environ.get("BASELINE_ACT_CKPT"):
        if os.environ["BASELINE_ACT_CKPT"] != "whole_layer":  # LLaDA compares enum values: a typo would silently mean off
            raise ValueError(f"BASELINE_ACT_CKPT must be 'whole_layer', got {os.environ['BASELINE_ACT_CKPT']!r}")
        model.model.set_activation_checkpointing(os.environ["BASELINE_ACT_CKPT"])
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[BASELINE-REPRO] activation checkpointing: {os.environ['BASELINE_ACT_CKPT']}", flush=True)

    # [BASELINE-REPRO] D5-NO-INTRAIN-EVAL: the official validation set (d1 prompts on the d1 test split) and
    # AccuracyEvalCallback are dropped (greedy, logging only); all evaluation uses PACT's pipeline. eval_strategy=no via args.

    # Configure LoRA for parameter-efficient fine-tuning
    peft_config = LoraConfig(
        r=model_config.lora_r,
        lora_alpha=model_config.lora_alpha,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "up_proj",
            "down_proj",
            "gate_proj",
        ],
        task_type="CAUSAL_LM",
        lora_dropout=model_config.lora_dropout,
    )
    if is_main_process():
        print("Trainer type is: ", grpo_config.trainer_type)

    # Initialize and run trainer
    # [BASELINE-REPRO] D3-GUARDS: logging/assertion callbacks (no effect on the update); D4: round-aligned deadline save and
    # the sampler's per-epoch permutation replay across resumes (infra, see callbacks_hf.py).
    guards = [ParamSyncGuard(), RoundGuard(mu=grpo_config.num_iterations),
              RoundAlignedDeadline(mu=grpo_config.num_iterations), SamplerEpochReplay()]
    if grpo_config.trainer_type != "wll_d1_neg":
        raise NotImplementedError("[BASELINE-REPRO] only the wd1 objective (trainer_type wll_d1_neg) is prepared")
    if grpo_config.trainer_type == "wll_d1_neg":
        # NSR + PSR + d1 objective
        trainer = RevDiffuGRPOTrainer(
            args=grpo_config,
            model=model,
            peft_config=peft_config,
            reward_funcs=reward_functions,
            train_dataset=train_set,
            eval_dataset=val_dataset,
            callbacks=guards,
        )
    elif grpo_config.trainer_type == "wll_d1_pos_only":
        trainer = RevPSRDiffuGRPOTrainer(
            args=grpo_config,
            model=model,
            peft_config=peft_config,
            reward_funcs=reward_functions,
            train_dataset=train_set,
            eval_dataset=val_dataset,
            callbacks=[
                AccuracyEvalCallback(
                    val_dataset,
                    tokenizer=tokenizer,
                    gen_length=grpo_config.max_completion_length,
                    temperature=0.0,
                    steps=grpo_config.diffusion_steps,
                    block_length=grpo_config.block_length,
                    batch_size=grpo_config.per_device_eval_batch_size,
                )
            ],
        )
    elif grpo_config.trainer_type == "d1":
        trainer = DiffuGRPOTrainer(
            args=grpo_config,
            model=model,
            peft_config=peft_config,
            reward_funcs=reward_functions,
            train_dataset=train_set,
            eval_dataset=val_dataset,
            callbacks=[
                AccuracyEvalCallback(
                    val_dataset,
                    tokenizer=tokenizer,
                    gen_length=grpo_config.max_completion_length,
                    temperature=0.0,
                    steps=grpo_config.diffusion_steps,
                    block_length=grpo_config.block_length,
                    batch_size=grpo_config.per_device_eval_batch_size,
                )
            ],
        )
    elif grpo_config.trainer_type == "wll_d1_neg_ref":
        # add reference policy regularisation for
        trainer = RevDiffuRefPolGRPOTrainer(
            args=grpo_config,
            model=model,
            peft_config=peft_config,
            reward_funcs=reward_functions,
            train_dataset=train_set,
            eval_dataset=val_dataset,
            callbacks=[
                AccuracyEvalCallback(
                    val_dataset,
                    tokenizer=tokenizer,
                    gen_length=grpo_config.max_completion_length,
                    temperature=0.0,
                    steps=grpo_config.diffusion_steps,
                    block_length=grpo_config.block_length,
                    batch_size=grpo_config.per_device_eval_batch_size,
                )
            ],
        )
    else:
        raise Exception("Not know trainer type")

    if is_main_process():
        wandb.init(project=grpo_config.wandb_project, name=grpo_config.run_name)

    # [BASELINE-REPRO] D4-RESUME: ≤2 h Slurm chunks resume from the newest round-aligned checkpoint (set by the launcher).
    trainer.train(resume_from_checkpoint=os.environ.get("BASELINE_RESUME_FROM") or None)


if __name__ == "__main__":
    parser = TrlParser((DiffuGRPOConfig, ModelConfig))
    grpo_config, model_config = parser.parse_args_and_config()
    main(grpo_config=grpo_config, model_config=model_config)
