import json
import os
import sys

import hydra
import pytorch_lightning as pl
import torch
import wandb
from lightning_fabric.plugins import TorchCheckpointIO
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.utilities import rank_zero_only
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

from .data_utils import get_countdown_questions, get_sudoku_questions, set_random_seed
from .lightning_module import DTMModule
from .resumable import DTMResumableModule, DTMDeadline  # [BASELINE-REPRO] D10-RESUME: mid-phase resume (subclass; no edit to lightning_module)
from .guards import DTMMemLog, DTMParamSyncGuard  # [BASELINE-REPRO] logging-only guards (D-GUARDS)
from .reward_func import countdown_reward_func, sudoku_reward_func

# [BASELINE-REPRO] PACT task layer + PACT model loading (baselines/common). Deviations: ../../DEVIATIONS.md
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "common")))
import tasklayer  # noqa: E402
import model_load  # noqa: E402

PREPARED_TASKS = ("gsm8k", "math", "countdown", "sudoku")  # [BASELINE-REPRO] tasks whose PACT rows/rewards are wired
# [BASELINE-REPRO] D1-TASKLAYER (MATH): DTM ships no MATH reward code; its paper (arXiv 2604.18739v3 App. D.1, p.21) gives
# correctness +1.0 (else -1.0) + format up to 0.375 -> maximum 1.375 [PROVISIONAL, like GSM8K's 2.5]. common/tasklayer.py
# carries it (OFFICIAL_MAX["dtm"]["math"], since 2026-10-08); this guard only refuses a different value.
assert tasklayer.OFFICIAL_MAX["dtm"].get("math") == 1.375, tasklayer.OFFICIAL_MAX["dtm"]


class _PickleSafeCheckpointIO(TorchCheckpointIO):
    """Lightning's default loader passes weights_only=True; LoRA + custom state dict needs the full pickle."""

    def load_checkpoint(self, path, map_location=None, weights_only=None):
        # [BASELINE-REPRO] D11-CKPTIO: the pinned lightning 2.5.1 TorchCheckpointIO.load_checkpoint takes no `weights_only`,
        # so upstream's call raised TypeError on EVERY resume (found by dtm/tests/cpu_e2e_resume.py, 2026-10-08). 2.5.1 already
        # loads with weights_only=False (lightning_fabric.utilities.cloud_io._load default), which is upstream's intent.
        try:
            return super().load_checkpoint(path, map_location=map_location, weights_only=False)
        except TypeError:
            return super().load_checkpoint(path, map_location=map_location)


def _build_dataset(cfg: DictConfig):
    # [BASELINE-REPRO] D1-TASKLAYER: PACT's rows (already in PACT's seed-333 order) and PACT's reward components x
    # official-max factor replace the official data/rewards, shuffle(seed) and "last 500" split. GSM8K is the declared
    # extension (DTM's code ships only countdown/sudoku). No online validation (PACT's pipeline evaluates checkpoints).
    if cfg.dataset not in PREPARED_TASKS:
        raise NotImplementedError(f"[BASELINE-REPRO] dataset {cfg.dataset!r} not prepared yet: {PREPARED_TASKS}")
    # D1b-MATH768: a config may name its own row file (math_ext.yaml: train_rows: math_dtm768 = PACT's MATH rows minus the
    # 39 prompts > 768 tokens, user 2026-10-09); the reward is still the task's (cfg.dataset).
    rows_name = cfg.get("train_rows") or cfg.dataset
    train_set, data_meta = tasklayer.load_train_rows(rows_name)
    reward_funcs, factor = tasklayer.reward_functions(cfg.dataset, "dtm", none_to_nan=True)
    if rank_zero_only.rank == 0:
        print(f"[BASELINE-REPRO] PACT rows ({rows_name}): {data_meta['num_rows']} (jsonl sha256 {data_meta['jsonl_sha256']}); "
              f"rewards: {tasklayer.describe(cfg.dataset, 'dtm')}", flush=True)
    if abs(factor * tasklayer.PACT_MAX[cfg.dataset] - float(cfg.max_rwd)) > 1e-9:
        raise ValueError(f"max_rwd {cfg.max_rwd} != rescaled PACT max {factor * tasklayer.PACT_MAX[cfg.dataset]}")
    return train_set, [], reward_funcs
    # [BASELINE-REPRO] official branches below are unreachable (kept for the audit diff)
    if cfg.dataset == "countdown":
        train_set = get_countdown_questions("train")
        cur_path = os.path.dirname(os.path.abspath(__file__))
        test_jsonl = os.path.normpath(os.path.join(cur_path, "..", "data", "countdown_cd3_test.jsonl"))
        with open(test_jsonl, "r") as f:
            validation_set = [json.loads(line) for line in f]
        reward_funcs = [countdown_reward_func]
    elif cfg.dataset == "sudoku":
        train_set = get_sudoku_questions(few_shot=cfg.few_shot)
        validation_set = []  # eval split is reserved for the standalone eval/eval.py script
        reward_funcs = [sudoku_reward_func]
    else:
        raise ValueError(f"Unsupported dataset {cfg.dataset!r}; expected one of {{countdown, sudoku}}")

    train_set = train_set.shuffle(seed=cfg.seed)
    train_set = train_set.select(range(0, max(0, len(train_set) - 500)))
    return train_set, validation_set, reward_funcs


def _assert_no_prompt_truncation(cfg, train_set, tokenizer):
    """[BASELINE-REPRO] D-PROMPTLEN: DTM right-truncates prompts at max_prompt_length without a warning
    (lightning_module._prepare_prompts: truncation=True). Tokenize every training row exactly as _prepare_prompts does and
    refuse to train if any row is longer, so no prompt is ever cut."""
    lens = []
    for sp in train_set["prompt"]:
        text = sp if isinstance(sp, str) else tokenizer.apply_chat_template(sp, tokenize=False, add_generation_prompt=True)
        lens.append(len(tokenizer(text, add_special_tokens=False)["input_ids"]))
    longest, limit = max(lens), int(cfg.max_prompt_length)
    if rank_zero_only.rank == 0:
        print(f"[BASELINE-REPRO] prompt tokens: max {longest}, mean {sum(lens) / len(lens):.1f}, max_prompt_length {limit} "
              f"(every prompt is left-padded to it; mean pad {limit - sum(lens) / len(lens):.1f})", flush=True)
    if longest > limit:
        raise ValueError(f"[BASELINE-REPRO] {sum(l > limit for l in lens)} prompts exceed max_prompt_length {limit} "
                         f"(longest {longest}); DTM would truncate them")


def train(cfg: DictConfig):
    set_random_seed(cfg.seed)

    if "wandb" in cfg and rank_zero_only.rank == 0:
        init_kwargs = dict(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            name=cfg.wandb.name,
            config=OmegaConf.to_container(cfg, resolve=True),
        )
        if cfg.get("resume_path"):
            init_kwargs["resume"] = "allow"
        wandb.init(**init_kwargs)
        wandb_logger = WandbLogger(project=wandb.run.project, name=wandb.run.name, log_model=False)
    else:
        wandb_logger = None

    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    train_set, validation_set, reward_funcs = _build_dataset(cfg)

    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", 0)))
    torch.cuda.set_device(local_rank)

    # [BASELINE-REPRO] D2-BF16: official 4-bit NF4 removed; pinned LLaDA-8B-Instruct snapshot in bf16, no quantization,
    # placed on the local device exactly as the official call (device_map={"": current_device}).
    base_model, snapshot = model_load.load_llada_bf16(device_map={"": torch.cuda.current_device()})
    tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    base_model.config.use_cache = False
    _assert_no_prompt_truncation(cfg, train_set, tokenizer)
    # [BASELINE-REPRO] D9-ACTCKPT: LLaDA whole_layer activation checkpointing only where the memory probe needs it (configs
    # set BASELINE_ACT_CKPT from PROBE_VERDICT). DTM's own forward (_llada_hidden_no_logits) honours the model's strategy.
    if os.environ.get("BASELINE_ACT_CKPT"):
        if os.environ["BASELINE_ACT_CKPT"] != "whole_layer":
            raise ValueError(f"BASELINE_ACT_CKPT must be 'whole_layer', got {os.environ['BASELINE_ACT_CKPT']!r}")
        base_model.model.set_activation_checkpointing(os.environ["BASELINE_ACT_CKPT"])
        if rank_zero_only.rank == 0:
            print(f"[BASELINE-REPRO] activation checkpointing: {os.environ['BASELINE_ACT_CKPT']}", flush=True)

    # [BASELINE-REPRO] D10-RESUME: DTMResumableModule subclasses DTMModule and adds ONLY mid-phase checkpoint/resume
    # plumbing (no training-math override), so a run can be chunked into <=2 h Slurm jobs. lightning_module.py is untouched.
    model = DTMResumableModule(
        base_model=base_model,
        tokenizer=tokenizer,
        train_set=train_set,
        validation_set=validation_set,
        reward_funcs=reward_funcs,
        **cfg,
    )
    # [BASELINE-REPRO] D8-TEACHER-DTYPE: upstream loads an NF4 base, whose uint8 weights leave PEFT's add_adapter("teacher")
    # in float32 (the student is float32 via get_peft_model's adapter autocast). On our bf16 base add_adapter casts the
    # teacher to bf16; restore upstream's float32 teacher so rollouts and EMA syncs see the same adapter precision.
    n_cast = 0
    for pname, param in model.model.named_parameters():
        if ".teacher" in pname and param.dtype != torch.float32:
            param.data = param.data.to(torch.float32)
            n_cast += 1
    if rank_zero_only.rank == 0:
        dt = sorted({str(q.dtype) for n_, q in model.model.named_parameters() if ".student" in n_ or ".teacher" in n_})
        print(f"[BASELINE-REPRO] teacher adapter params cast to float32: {n_cast}; adapter dtypes now {dt}", flush=True)

    checkpoint_callback = ModelCheckpoint(
        save_last=True,
        dirpath=cfg.checkpoint_dir,
        save_top_k=-1,
        every_n_train_steps=cfg.ckpt_freq,
        save_on_train_epoch_end=False,
        filename="checkpoint-{ckpt_a:.2f}-{ckpt_counter}",
        auto_insert_metric_name=False,
    )

    trainer = pl.Trainer(
        num_nodes=cfg.nodes,
        accelerator="gpu",
        devices=cfg.devices,
        strategy="ddp",
        precision="bf16-mixed",
        accumulate_grad_batches=1,
        log_every_n_steps=1,
        enable_checkpointing=True,
        default_root_dir=cfg.checkpoint_dir,
        enable_progress_bar=False,
        max_steps=int(cfg.get("max_steps_cap", -1)),  # [BASELINE-REPRO] D6-CAP: official -1 (stop at a_end); cap for smoke/budget
        max_epochs=10**12,
        plugins=[_PickleSafeCheckpointIO()],
        # [BASELINE-REPRO] D10-RESUME: DTMDeadline saves a mid-phase resume checkpoint and stops the chunk before the Slurm
        # deadline (or after DTM_TEST_STOP_STEP), at an optimizer-step boundary. ModelCheckpoint keeps the eval-only cadence.
        callbacks=[checkpoint_callback, DTMDeadline(cfg.checkpoint_dir), DTMParamSyncGuard(), DTMMemLog()],
        logger=wandb_logger,
    )

    # [BASELINE-REPRO] D12-RNG: the dummy loader yields one batch per "epoch", so Lightning creates a new iterator before every
    # micro-step, and each iterator draws its base seed from the GLOBAL torch RNG (the stream DTM's interpolant, Gumbel noise
    # and torch.randint use). A resumed run creates its first iterator before on_train_start restores the saved RNG, so the
    # stream was shifted by one draw after every resume (found by dtm/tests/cpu_e2e_resume.py). A dedicated generator keeps
    # the iterator off the global stream; the training randomness is unchanged in kind, and a resume continues it exactly.
    dummy_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.zeros(1)), batch_size=1, generator=torch.Generator()
    )
    resume_path = cfg.get("resume_path") or None
    if resume_path:
        trainer.fit(model, train_dataloaders=dummy_loader, ckpt_path=resume_path)
    else:
        trainer.fit(model, train_dataloaders=dummy_loader)

    _export_and_mark(cfg, trainer, model)


def _export_and_mark(cfg, trainer, model):
    """[BASELINE-REPRO] D7-EXPORT + D10-RESUME, only for a FINISHED run (max_steps_cap reached, or a_end reached as upstream
    ends it), never after a deadline stop (audit V4 F1: a per-chunk export became an off-grid checkpoint-<step> that the
    eval chain scored): rank 0 writes the student adapter as a plain PEFT directory that PACT's eval.py loads
    (adapter_model.safetensors + adapter_config.json; read-only on the weights) and ckpts/COMPLETE.json, which tells the
    chunked launcher the run is done."""
    if not trainer.is_global_zero or model.stopped_for_resume:
        return
    export_dir = cfg.get("export_adapter_dir")
    if export_dir:
        os.makedirs(export_dir, exist_ok=True)
        model.model.save_pretrained(export_dir, selected_adapters=["student"])
        sub = os.path.join(export_dir, "student")
        if os.path.isdir(sub):  # PEFT writes non-default adapters into a subfolder
            for fn in os.listdir(sub):
                os.replace(os.path.join(sub, fn), os.path.join(export_dir, fn))
            os.rmdir(sub)
        with open(os.path.join(export_dir, "DTM_EXPORT.json"), "w") as f:
            json.dump({"global_step": int(trainer.global_step), "a": float(model.a), "h": float(model.h),
                       "adapter": "student"}, f)
        print(f"[BASELINE-REPRO] exported student adapter to {export_dir} at global_step {trainer.global_step}", flush=True)
    with open(os.path.join(cfg.checkpoint_dir, "COMPLETE.json"), "w") as f:
        json.dump({"global_step": int(trainer.global_step), "a": float(model.a), "a_end": float(model.a_end),
                   "max_steps_cap": int(cfg.get("max_steps_cap", -1))}, f)
    print(f"[BASELINE-REPRO] run complete at global_step {trainer.global_step} (a={model.a})", flush=True)


@hydra.main(config_path="../configs", config_name="countdown", version_base=None)
def main(cfg: DictConfig):
    train(cfg)


if __name__ == "__main__":
    main()
