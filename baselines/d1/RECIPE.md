# d1 (diffu-GRPO) — recipe, every knob, per task

Source: `dllm-reasoning/d1` @ `faf85d6d` (2026-08-29), `upstream/` (read-only, `sha256sum -c TREE.sha256` passes).
Variant: **diffu-GRPO on LLaDA-8B-Instruct, RL only** (`diffu-grpo/slurm_scripts/<task>_base.sbatch`); the SFT stage and the
`*_sft.sbatch` runs (which start from `LLaDA-sft-s1k-merged`) are not reproduced. See the research STATUS log (not shipped) for which variant the
paper's Table 1 row is.

Resolution order (TrlParser over `DiffuGRPOConfig` + TRL `ModelConfig`): **CLI > YAML named by `--config` > dataclass
default (`diffu_grpo_config.py`, TRL/HF `TrainingArguments`)**. Values below were re-resolved by the real parser:
`tests/dryrun_resolve_d1.py` -> `tests/outputs/dryrun_<task>.json`. Paths are relative to `upstream/`.

## Per-task values (official command = `diffu-grpo/slurm_scripts/<task>_base.sbatch`)

| knob | GSM8K | MATH | Countdown | Sudoku | where |
|---|---|---|---|---|---|
| μ = `num_iterations` (inner updates per rollout round) | 12 | 12 | 8 | 8 | sbatch `NUM_ITER=` (gsm_base:24, math_base:24, countdown_base:24, sudoku_base:24) → `--num_iterations`; train.yaml:70 says 12 (overridden) |
| `--dataset` | gsm8k | math | countdown | sudoku | sbatch `DATASET=` |
| rollout temperature | 0.9 | 0.9 | 0.9 | **0.9** (see quirk Q1) | not in train.yaml → `diffu_grpo_config.py:193-194` default 0.9 |
| official `max_prompt_length` | 200 | 200 | 200 | 200 | train.yaml:61 |
| **ours** `max_prompt_length` (D-PROMPTLEN) | 314 | 1927 | 200 (kept) | 1069 | `configs/<task>.sh` REPRO_ARGS = longest PACT prompt (`tests/outputs/parity_rewards_d1.out`) |
| official training rows | 7,473 (openai/gsm8k train) | 7,500 (ankner/math-500 train) | Countdown-Tasks-3to4 3-number rows minus last 500 | 4x4_sudoku_unique_puzzles.csv (1,000,000) minus last 500 | `data_utils.py:67-133`, `diffu_grpo_train.py:66-70` |
| **ours** rows (D1-TASKLAYER) | 7,473 | 7,496 | 9,949 | 20,000 | `$BASELINE_DATA_DIR/<task>_train.jsonl` (sha256 in meta) |
| official reward (max) | xmlcount 0.5 + soft 0.5 + strict 0.5 + int 0.5 + correctness 2.0 = **4.0** | correctness 2.0 + boxed/answer-tag format 1.0 = **3.0** nominal (2.75 reachable, Q5) | `countdown_reward_func` 1.0 / 0.1 / 0 = **1.0** | `sudoku_reward_func` empty-cell fraction = **1.0** | `reward_func.py:26-95, 129-188, 199-245, 248-288`; `math500_utils.py:13-26` |
| **ours** reward factor × PACT components (max 4.0) | ×1 | ×3/4 | ×1/4 | ×1/4 | `common/tasklayer.py` `OFFICIAL_MAX["d1"]` (re-verified against d1's own reward_func.py, identical maxima to SPG/wd1/DMPO) |
| warmup | `--warmup_steps 6` (pinned = official) | ratio → 2 steps | ratio → 1 step | ratio → 1 step | train.yaml:32 `warmup_ratio 0.0001`; official GSM8K: 10 epochs × 5,605 steps = 56,050 → ceil(5.6) = 6 (computed with accelerate's BatchSamplerShard, `dryrun_gsm8k.json` `official_warmup`) |
| `max_steps` (ours, D-BUDGET) | 10,800 | 10,800 | 7,200 | 7,200 | `900 × μ` |
| `save_steps` (ours) | 300 | 300 | 200 | 200 | `25 × μ` (official 100, train.yaml:55) |

## Shared values (all four tasks)

| knob | value | where |
|---|---|---|
| GPUs / processes | 8 (1 node × 8 A100-80G) → ours 2 nodes × 4 H100 | sbatch `--nodes=1 --gres=gpu:8`; accelerate_a100.yaml `num_processes: 8` |
| distributed | DeepSpeed ZeRO-2, bf16 mixed precision (the yaml's `overlap_comm: true` is, like `gradient_clip`, not an accelerate key and is ignored: DeepSpeed's own default applies; communication only) | `slurm_scripts/accelerate_a100.yaml` |
| per-device train batch | 6 (= G: each micro-batch is one prompt × 6 completions) | train.yaml:41 |
| gradient accumulation | 2 | train.yaml:42 |
| G = `num_generations` | 6 | train.yaml:37 |
| prompts / round; completions / round | 16; 96 (6 × 8 × 2) | derived |
| `generation_batch_size` | 6 | train.yaml:64 |
| learning rate; schedule | 3e-6; `constant_with_warmup` | train.yaml:34-35 |
| AdamW β1, β2, weight decay | 0.9, 0.99, 0.1 | train.yaml:23-25 |
| gradient clipping | 0.2 (`max_grad_norm`). The accelerate yaml's `gradient_clip: 1` is not an accelerate key (accelerate reads `gradient_clipping`), so DeepSpeed gets HF's "auto" = 0.2 | train.yaml:26; accelerate `utils/launch.py:433`, `dataclasses.py:1115-1117` |
| KL β | 0.04 (k3 estimator vs the adapter-disabled base) | train.yaml:68; `diffu_grpo_trainer.py:102-106, 479-483` |
| clip ε | 0.5 (`epsilon` is declared twice in the dataclass, both default 0.2; YAML sets 0.5) | train.yaml:69; `diffu_grpo_config.py:309, 372` |
| advantage | `r − mean_group(r)` (no std normalization) | `diffu_grpo_trainer.py:540-546` |
| loss | token-level PPO-clip + β·KL, `sum(per_token_loss · completion_mask) / sum(completion_mask)` over the micro-batch | `diffu_grpo_trainer.py:115-122` |
| log-prob estimator | one masked forward per inner iteration: completion fully masked, each prompt token masked w.p. `p_mask_prompt` 0.15, `random_masking: True` → a fresh seed per iteration from `torch.randint(0, 2**12)` | train.yaml:66-67; `diffu_grpo_trainer.py:242-268, 454-459` |
| old / ref log-probs | computed once per round (generation time) for all μ masks, in ONE batched no-grad forward of μ × 6 sequences each | `diffu_grpo_trainer.py:461-483` |
| generation | 256 tokens, block 32, 128 diffusion steps (2 tokens/step), `low_confidence` remasking, Gumbel-max noise in `model.dtype` (bf16; the docstring says float64), cfg 0 | train.yaml:60-65; `diffu_grpo_trainer.py:151-240` |
| LoRA | r 128, α 64, dropout 0.05, targets `q,k,v,o,up,down,gate_proj` (LLaDA has only q/k/v/up of these → those four adapted, Q3) | train.yaml:10-12; `diffu_grpo_train.py:98-104` |
| reference-model sync | `sync_ref_model: True`, every 64 steps — a no-op with PEFT: TRL sets `ref_model = None` for a PEFT model and `SyncRefModelCallback.on_step_end` checks `ref_model is not None` | train.yaml:20-21; TRL @0f88c179 `grpo_trainer.py:324-327, 572-573`, `callbacks.py:126-132` |
| seed | official 42 → ours 333 | train.yaml:17 |
| epochs | `num_train_epochs: 10` (inactive here: `max_steps` > 0 wins) | train.yaml:38 |
| `save_total_limit` | 500 (≥ our 36 checkpoints; kept) | train.yaml:57 |
| `gradient_checkpointing` | false (HF's; LLaDA's own whole_layer checkpointing only on a probe verdict, D9) | train.yaml:45 |
| logging | `logging_steps 1`, `log_completions` False, `report_to` wandb (offline on our cluster) | train.yaml:33; HF default |
| model / precision | official: 4-bit NF4 (hard-coded BitsAndBytesConfig) + bf16 compute; `attn_implementation: flash_attention_2` and `load_in_4bit` in the YAML are never read by the entry script → ours: bf16, no quantization, PACT's loader (D2) | `diffu_grpo_train.py:77-91`; train.yaml:3-8 |

## Paper (arXiv 2504.12216, App. D.1, p. 17) vs code

All printed hyperparameter values agree with the code: LoRA r 128 / α 64, 8 × A100-80G, sequence length 256, batch 6 per GPU, accumulation
2, AdamW (0.9, 0.99), weight decay 0.1, LR 3e-6, clipping 0.2, 4-bit, p_mask 0.15. Not printed in the paper (code is the
only source): μ per task, β 0.04, ε 0.5, G 6, temperature, block 32 / 128 steps for training rollouts. The paper's budget
is 7,700 / 6,600 / 5,000 / 3,800 gradient steps (GSM8K / MATH / Countdown / Sudoku), i.e. 642 / 550 / 625 / 475 rounds at
the code's μ; ours is 900 rounds for every task (BUDGET.md).

The printed objective differs from the code in two places (paper ≠ code; **code kept**, it is what produced the numbers):
- **Loss normalization.** Eq. 3/4 average per sequence, (1/G) Σ_i (1/|o_i|) Σ_k; the code takes one token mean over the
  micro-batch's 6 completions, `(per_token_loss * completion_mask).sum() / completion_mask.sum()` (`diffu_grpo_trainer.py:122`).
- **KL.** The paper writes β·D_KL between the sequence-level mean-field estimates; the code uses the per-token k3 estimator
  `exp(ref − logp) − (ref − logp) − 1`, token-averaged with the same mask, β 0.04 (`diffu_grpo_trainer.py:102-106, 120-121`).

## Official quirks kept (never "fixed")

- **Q1 Sudoku temperature.** `sudoku_base.sbatch:34` (`--output_dir checkpoints/$RUN_NAME`) has no trailing backslash, so
  the srun command ends there and line 35 `--temperature 0.3` is a separate shell command that fails after training. The
  official Sudoku run sampled at the dataclass default 0.9. We pass nothing (0.9). SPG's re-run of d1
  (`spg/slurm_scripts/d1/sudoku_new_base_d1.sbatch`) passes 0.3 explicitly. the research STATUS log (not shipped).
- **Q2 mask-seed index.** `_prepare_inputs` increments `self._step` before `compute_loss` reads `self._step % μ`, so the
  first inner update of a round uses mask seed 1, …, the μ-th uses seed 0 (toy log: `[1, 2, 0, 1, 2, 0]` at μ=3, accum 2).
  A round-aligned resume keeps the sequence (`_step` is not checkpointed but `global_step·accum ≡ 0 mod μ` at a round
  start; verified in the resume test). Consequence with accumulation 2 (upstream behaviour, kept): micro-batch j reads
  buffer `j mod 2` (selected before the increment) and mask seed `(j+1) mod μ` (after it), so for even μ (12 and 8 here)
  buffer 0 only ever sees the odd seed indices and buffer 1 only the even ones — each group is trained on μ/2 distinct
  prompt masks, each used twice, not μ distinct masks as in Alg. 1. Old/ref log-probs exist for all μ seeds, so every
  ratio is still consistent. The same `_prepare_inputs`/`compute_loss` arithmetic is inherited by SPG/wd1/DMPO (not
  re-checked here).
- **Q3 LoRA targets** name `o_proj`, `gate_proj`, `down_proj`, which LLaDA lacks; PEFT adapts q/k/v/up only (adapter_config
  keeps the full list; `tests/outputs/test_eval_load_d1.out`).
- **Q4** `forward_process` calls accelerate `set_seed(mask_seed)` before every log-prob forward, re-seeding Python, NumPy and
  torch globally (also the LoRA-dropout masks of that forward and the Gumbel noise of the next generation).
- **Q5 MATH format reward**: `"\boxed"` in `math500_utils.py:24` is `"\x08oxed"` (backspace), so the format term reaches
  0.75 not 1.0 in the official code. Irrelevant to the reward we train with (PACT's components), relevant only to the
  official maximum used for the factor: user decision 2026-09-13 = nominal 3.0 (factor 3/4) for the whole d1 family.
- **Q6** old and reference log-probs are taken in train mode (LoRA dropout on), in one μ × 6-sequence forward.
- **Q7** the `WARNING: Attention masks are not currently used during generation` comment (`diffu_grpo_trainer.py:418-421`):
  harmless here because per_device = G = 6 puts one prompt in each micro-batch (no left padding), checked on every
  generation of the toy runs.

## Environment

d1 `env.yml` pins = `venv_d1` (built for SPG/wd1/DMPO, `venv_d1`), verified 2026-10-08 with
`importlib.metadata`: python 3.10.13, torch 2.6.0+cu124, transformers 4.49.0, accelerate 1.4.0, peft 0.15.1, TRL
0.16.0.dev0 @0f88c179 (direct_url commit matches env.yml), deepspeed 0.16.4, datasets 3.3.2, tiktoken 0.9.0, wandb 0.15.3,
numpy 1.25.0. bitsandbytes 0.45.3 (env.yml) deliberately absent (D2); flash-attn absent (never passed to the model).
setuptools 80.10.2 (<81, wandb 0.15.3 needs pkg_resources).
