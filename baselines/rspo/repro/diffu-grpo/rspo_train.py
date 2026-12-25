# [BASELINE-REPRO] RSPO entry: a copy of d1's diffu_grpo_train.py with the BASELINE-REPRO task-layer / bf16 / guard wiring
# of baselines/d1/repro (identical lines), and the RSPO trainer + config in place of DiffuGRPOTrainer/DiffuGRPOConfig.
import os
import sys
import torch
import wandb
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
from trl import TrlParser, ModelConfig
from peft import LoraConfig
import warnings

# Custom imports
from diffu_grpo_trainer import DiffuGRPOTrainer
from diffu_grpo_config import DiffuGRPOConfig
from rspo_trainer import RSPOTrainer  # [BASELINE-REPRO] RSPO, built from the paper (../../SPEC.md)
from rspo_config import RSPOConfig
from reward_func import (
    xmlcount_reward_func,
    soft_format_reward_func,
    strict_format_reward_func,
    int_reward_func,
    correctness_reward_func,
    countdown_reward_func,
    correctness_reward_func_math,
    sudoku_reward_func,
    boxed_and_answer_tags_format_reward,
    reward_len,
    coding_reward_func,
)
from data_utils import (
    get_gsm8k_questions,
    get_countdown_questions,
    get_sudoku_questions,
    set_random_seed,
    get_math_questions,
    get_code_questions,
)


# [BASELINE-REPRO] PACT task layer, PACT model loading, runtime guards (baselines/common). Deviations: ../../DEVIATIONS.md
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "common")))
import tasklayer  # noqa: E402
import model_load  # noqa: E402
from callbacks_hf import ParamSyncGuard, RoundGuard, RoundAlignedDeadline, SamplerEpochReplay  # noqa: E402

PREPARED_TASKS = ("gsm8k", "math", "countdown", "sudoku")  # [BASELINE-REPRO] tasks whose PACT rows/rewards are wired and audited
# [BASELINE-REPRO] official --dataset value -> PACT task (d1's "code" task has no PACT counterpart and is refused)
TASK_OF = {"gsm8k": "gsm8k", "math": "math", "countdown": "countdown", "sudoku": "sudoku"}


def main(grpo_config, model_config):

    # Set seed for reproducibility
    set_random_seed(grpo_config.seed)

    # [BASELINE-REPRO] D1-TASKLAYER: the official dataset/reward selection, shuffle(seed) and "last 500" split are replaced
    # by PACT's rows (already in PACT's seed-333 order) and PACT's reward components x official-max factor.
    task = TASK_OF.get(grpo_config.dataset)
    if task not in PREPARED_TASKS:
        raise NotImplementedError(f"[BASELINE-REPRO] dataset {grpo_config.dataset!r} not prepared yet: {PREPARED_TASKS}")
    train_set, data_meta = tasklayer.load_train_rows(task)
    import rspo_tasklayer  # [BASELINE-REPRO] USER 2026-10-09: rewards normalised to [0, 1] (factor 1 / PACT_MAX)
    family = rspo_tasklayer.register(tasklayer)
    reward_functions, reward_factor = tasklayer.reward_functions(task, family)
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"[BASELINE-REPRO] PACT rows: {data_meta['num_rows']} (jsonl sha256 {data_meta['jsonl_sha256']}); "
              f"rewards: {tasklayer.describe(task, family)}", flush=True)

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

    # Configure LoRA for parameter-efficient fine-tuning
    peft_config = LoraConfig(
        r=model_config.lora_r,
        lora_alpha=model_config.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
        task_type="CAUSAL_LM",
        lora_dropout=model_config.lora_dropout,
    )
    # [BASELINE-REPRO] D3-GUARDS: logging/assertion callbacks (no effect on the update); D4: round-aligned deadline save and
    # the sampler's per-epoch permutation replay across resumes (infra, see callbacks_hf.py).
    callbacks = [ParamSyncGuard(), RoundGuard(mu=grpo_config.num_iterations),
                 RoundAlignedDeadline(mu=grpo_config.num_iterations), SamplerEpochReplay()]
    # Initialize and run trainer
    trainer = RSPOTrainer(  # [BASELINE-REPRO] RSPO objective (d1's DiffuGRPOTrainer subclassed)
        args=grpo_config,
        model=model,
        peft_config=peft_config,
        reward_funcs=reward_functions,
        train_dataset=train_set,
        callbacks=callbacks,
    )

    if grpo_config.save_steps % grpo_config.num_iterations != 0:
        warnings.warn(
            f"save_steps ({grpo_config.save_steps}) is not divisible by num_iterations ({grpo_config.num_iterations}). If resuming training from a checkpoint, you might need to manually specify the checkpoint where the training step is divisible by {grpo_config.num_iterations}."
        )

    # [BASELINE-REPRO] D4-RESUME: ≤2 h Slurm chunks resume from the newest round-aligned checkpoint (set by the launcher).
    trainer.train(resume_from_checkpoint=os.environ.get("BASELINE_RESUME_FROM") or None)


if __name__ == "__main__":
    parser = TrlParser((RSPOConfig, ModelConfig))
    grpo_config, model_config = parser.parse_args_and_config()
    main(grpo_config=grpo_config, model_config=model_config)
