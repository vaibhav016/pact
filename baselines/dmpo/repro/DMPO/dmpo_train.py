import os, sys
import torch
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from fast_samplers.fast_dllm.modeling_llada import LLaDAModelLM as AutoModelFastdLLM
from fast_samplers.wino.modeling_llada import LLaDAModelLM as AutoModelWino
from trl import TrlParser, ModelConfig
from peft import LoraConfig

# Custom imports
from dmpo_trainer import DMPOTrainer
from DMPO_config import DMPOConfig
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
)
from data_utils import (
    get_gsm8k_questions,
    get_countdown_questions,
    get_sudoku_questions,
    set_random_seed,
    get_math_questions,
)

# [BASELINE-REPRO] PACT task layer, PACT model loading, runtime guards (baselines/common). Deviations: ../../DEVIATIONS.md
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "common")))
import tasklayer  # noqa: E402
import model_load  # noqa: E402
from callbacks_hf import ParamSyncGuard, RoundGuard, RoundAlignedDeadline, SamplerEpochReplay  # noqa: E402

PREPARED_TASKS = ("gsm8k", "math", "countdown", "sudoku")  # [BASELINE-REPRO] tasks whose PACT rows/rewards are wired and audited
# [BASELINE-REPRO] official --dataset value -> PACT task (SPG names its solution-split Sudoku "sudoku_new")
TASK_OF = {"gsm8k": "gsm8k", "math": "math", "countdown": "countdown", "sudoku": "sudoku", "sudoku_new": "sudoku"}


def main(dmpo_config, model_config):

    if dmpo_config.model_type not in ["llada", "dream"]:
        raise ValueError("model_type must be 'llada' or 'dream'.")
    if dmpo_config.model_type == "llada" and dmpo_config.use_fast_sampler == "fast_dream":
        raise ValueError("LLaDA does not support use_fast_sampler='fast_dream'.")

    # Set seed for reproducibility
    set_random_seed(dmpo_config.seed)

    # [BASELINE-REPRO] D1-TASKLAYER: the official dataset/reward selection, shuffle(seed) and "last 500" split are replaced
    # by PACT's rows (already in PACT's seed-333 order) and PACT's reward components x official-max factor.
    task = TASK_OF.get(dmpo_config.dataset)
    if task not in PREPARED_TASKS:
        raise NotImplementedError(f"[BASELINE-REPRO] dataset {dmpo_config.dataset!r} not prepared yet: {PREPARED_TASKS}")
    train_set, data_meta = tasklayer.load_train_rows(task)
    reward_functions, reward_factor = tasklayer.reward_functions(task, "d1")
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"[BASELINE-REPRO] PACT rows: {data_meta['num_rows']} (jsonl sha256 {data_meta['jsonl_sha256']}); "
              f"rewards: {tasklayer.describe(task, 'd1')}", flush=True)

    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model and tokenizer
    if dmpo_config.model_type == "dream":
        if dmpo_config.use_fast_sampler == "fast_dream":
            from fast_samplers.fast_dream.modeling_dream import DreamModel

            ModelClass = DreamModel
        elif dmpo_config.use_fast_sampler == "no":
            ModelClass = AutoModel
        else:
            raise ValueError("Dream requires use_fast_sampler='no' or 'fast_dream'.")
    else:
        ModelClass = {
            "fast_dllm": AutoModelFastdLLM,
            "wino": AutoModelWino,
            }.get(dmpo_config.use_fast_sampler, AutoModel)
    
    # [BASELINE-REPRO] D2-BF16: official 4-bit NF4 BitsAndBytesConfig removed; the pinned LLaDA-8B-Instruct snapshot is loaded
    # with the official model class (vendored Fast-dLLM LLaDAModelLM for use_fast_sampler=fast_dllm) in bf16, no quantization,
    # then moved to the device as in the official script. The SFT-model option is not used (DMPO-LLaDA row has no SFT).
    if dmpo_config.model_type != "llada" or dmpo_config.use_sft_model:
        raise NotImplementedError("[BASELINE-REPRO] only model_type=llada without SFT is prepared")
    model, snapshot = model_load.load_llada_bf16(model_cls=ModelClass)
    model = model.to(device)

    tokenizer = AutoTokenizer.from_pretrained(
        snapshot,
        trust_remote_code=True,
    )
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

    # Replace the unchanged LLaDA default with Dream's model-specific mask token.
    if dmpo_config.model_type == "dream" and dmpo_config.mask_id == 126336:
        dmpo_config.mask_id = getattr(model.config, "mask_token_id", None)
        if dmpo_config.mask_id is None:
            dmpo_config.mask_id = 151666

    # Configure LoRA for parameter-efficient fine-tuning
    peft_config = LoraConfig(
        r=model_config.lora_r,
        lora_alpha=model_config.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
        task_type="CAUSAL_LM",
        lora_dropout=model_config.lora_dropout,
    )

    # Initialize and run trainer
    # [BASELINE-REPRO] D3-GUARDS: logging/assertion callbacks only (no effect on the update).
    trainer = DMPOTrainer(
        args=dmpo_config,
        model=model,
        peft_config=peft_config,
        processing_class=tokenizer,
        reward_funcs=reward_functions,
        train_dataset=train_set,
        callbacks=[ParamSyncGuard(), RoundGuard(mu=dmpo_config.num_iterations),
                   RoundAlignedDeadline(mu=dmpo_config.num_iterations), SamplerEpochReplay()],
    )

    trainer.train(resume_from_checkpoint=dmpo_config.resume_from_checkpoint)


if __name__ == "__main__":
    parser = TrlParser((DMPOConfig, ModelConfig))
    dmpo_config, model_config = parser.parse_args_and_config()
    main(dmpo_config=dmpo_config, model_config=model_config)
