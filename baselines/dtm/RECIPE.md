# DTM recipe per task (2026-10-08)

Resolution order (Hydra 1.3.2, as `run_baseline.sh` launches it): launcher overrides (`checkpoint_dir`,
`++export_adapter_dir`, `++max_steps_cap`, `ckpt_freq`, `hydra.run.dir`, `resume_path`) > `HYDRA_OVERRIDES` in
`dtm/configs/<task>.sh` > the YAML (`repro/configs/<CONFIG_NAME>`) > defaults in code (`getattr(..., default)` in
`dtm/lightning_module.py`, used only when a key is absent; no YAML here omits one, except `tm.itpl_block_length`).
Values below are what `tests/dryrun_budget_dtm.py` resolves. File:line refer to the YAML of that task: Countdown/Sudoku =
upstream `configs/countdown.yaml` / `configs/sudoku.yaml` (byte-identical in repro/), GSM8K/MATH = `repro/configs/gsm8k_ext.yaml` /
`math_ext.yaml`. Paper = arXiv 2604.18739v3 (App. D.2 p.23 hyperparameters, §4.3 p.8 temperature and h, App. D.1 pp.21-22
rewards). "cd.yaml" = taken from the official countdown.yaml because the paper does not print it for that task.

## Algorithm (c-DTM, SAR-aligned)

| knob | GSM8K (ext.) | MATH (ext.) | Countdown | Sudoku | source |
|---|---|---|---|---|---|
| tm.h (anneal step) | 1.0 :10 | 1.0 :11 | 6.0 :3 | 5.0 :3 | paper D.2 / §4.3 (Sudoku: §4.3 says 2.5, D.2 and yaml say 5 -> yaml) |
| tm.a_end | 100 :11 | 100 :12 | 100 :4 | 100 :4 | yaml; ext = cd.yaml |
| tm.steps_per_h (P) | 800 :12 | 400 :13 | 1200 :5 | 256 :5 | paper D.2 (Countdown D.2 prints 800 -> yaml 1200) |
| tm.control_variate c | 1.0 :13 | 1.0 :14 | 1.0 :6 | 1.0 :6 | §4.3 "c = 1 for all tasks" |
| tm.num_buffer_prompts N (per GPU) | 80 :16 | 60 :17 | 40 :9 | 80 :9 | paper D.2 (Countdown D.2 prints 80 -> yaml 40) |
| tm.num_buffer_refresh | 20 :17 | 15 :18 | 10 :10 | 20 :10 | "a quarter" of N |
| tm.buffer_refresh_steps R | 50 :18 | 50 :19 | 25 :11 | 32 :11 | paper D.2 |
| tm.num_completions_per_prompt C | 6 :21 | 8 :23 | 6 :14 | 1 :14 | paper D.2 |
| tm.num_batch_prompts (micro) | 12 :20 | 6 :21 [OPEN-3] | 12 :13 | 4 :13 | GSM8K cd.yaml; MATH memory split |
| tm.grad_accum_steps | 8 :23 | 12 :25 [OPEN-3] | 8 :16 | 16 :16 | per-GPU batch = micro x accum = 96 / 72 / 96 / 64 (paper D.2) |
| tm.buffer_chunk_size (gen. chunk) | 30 :19 | 30 :20 | 30 :12 | 16 :12 | memory knob; ext = cd.yaml |
| tm.use_sar_active_block_norm | true :26 | true :28 | true :19 | true :19 | App. C / D.3 |
| tm.itpl_block_length | = block_length 32 | 32 | 32 | 32 | code default `lightning_module.py:457` |
| tm.use_ema, ema_decay | true, 0.95 :29-30 | true, 0.95 :31-32 | true, 0.95 :22-23 | false, 0.0 :22-23 | yaml; ext = cd.yaml |
| reward weights | 1 per component | 1 | 1 | 1 | `lightning_module.py:448` (`torch.ones`) |
| reward clamp | each component >= 0 | same | same | same | `lightning_module.py:665` (D1a-CLAMP) |
| max_rwd (correct_frac logging + factor check) | 2.5 :80 | 1.375 :83 | 1.0 :70 | 2.0 :70 | D.1 / reward_func.py |
| reward factor on PACT components | 0.625 | 0.34375 | 0.25 | 0.5 | official max / PACT max 4.0 (DEVIATIONS D1) |

## Optimizer and schedule (per phase; reset at every phase boundary)

| knob | GSM8K | MATH | Countdown | Sudoku | source |
|---|---|---|---|---|---|
| optimizer | AdamW | AdamW | AdamW | AdamW | `lightning_module.py:203-211` |
| adam_beta1 / beta2 / eps | 0.9 / 0.99 / 1e-8 | same | same :26-28 | same :26-28 | paper D.2 |
| weight_decay | 0.1 :36 | 0.1 :38 | 0.1 :29 | 0.1 :29 | paper D.2 |
| learning_rate | 5e-5 :39 | 1e-5 :41 | 4e-6 :32 | 3e-6 :32 | paper D.2 |
| lr_min | 2.5e-5 :40 [OPEN-4] | 5e-6 :42 [OPEN-4] | 2e-6 :33 | 1e-6 :33 | ext: cd.yaml ratio 0.5 |
| lr_scheduler_type | linear | linear | linear :34 | linear :34 | warmup -> constant -> linear decay to lr_min, per phase (`:798-850`) |
| lr_warmup_ratio / lr_decay_ratio | 0.05 / 0.1 | 0.05 / 0.1 | 0.05 / 0.1 :35-36 | 0.05 / 0.1 :35-36 | of P: GSM8K 40 / 80 steps, MATH 20 / 40, Countdown 60 / 120, Sudoku 12 / 25 |
| max_grad_norm | 2.0 :38 | 1.0 :40 | 2.0 :31 | 1.0 :31 | paper D.2 (Sudoku D.2 prints 2.0 -> yaml 1.0) |
| precision | bf16-mixed (train), fp16 autocast (rollouts) | same | same | same | `train.py` Trainer, `lightning_module.py:906` |

## Sampling (rollouts by the frozen teacher)

| knob | GSM8K | MATH | Countdown | Sudoku | source |
|---|---|---|---|---|---|
| max_completion_length | 256 | 256 | 256 :42 | 256 :42 | §4.3 |
| block_length | 32 | 32 | 32 :39 | 32 :39 | §4.3 |
| diffusion_steps | 128 | 128 | 128 :41 | 128 :41 | §4.3 (2 tokens per step) |
| remasking_strategy | low_confidence | same | same :44 | same :44 | §4.3 |
| sampling_temperature | 1.0 :52 | 1.0 :55 | 1.0 :45 | 0.0 :45 | §4.3 |
| cfg_scale | 0.0 | 0.0 | 0.0 :40 | 0.0 :40 | yaml |
| max_prompt_length (pad target) | 314 :50 | 757 :52 (D1b) | **190** (override; yaml 172 :43) | 1132 :43 | D-PROMPTLEN (longest PACT prompt; Sudoku's PACT prompts are 1069) |

## Model and adapters

| knob | all tasks | source |
|---|---|---|
| base model | LLaDA-8B-Instruct snapshot 08b83a6f, bf16, no quantization | D2-BF16 (official: 4-bit NF4) |
| LoRA r / alpha / dropout | 128 / 64 / 0.05 | yaml :52-54 (countdown, sudoku); ext :59-61 / :62-64; paper D.2 |
| LoRA targets | q_proj, k_proj, v_proj, o_proj, up_proj, down_proj, gate_proj (LLaDA has q/k/v/up_proj only) | `lightning_module.py:55` |
| adapters | student (trained), teacher (frozen, float32, := EMA or student at each phase boundary) | `:61-68`, D8 |
| activation checkpointing | off unless the probe verdict says whole_layer | D9 |

## Budget, layout, data, logging

| knob | GSM8K | MATH | Countdown | Sudoku | source |
|---|---|---|---|---|---|
| max_steps_cap | 7200 | 7200 | 7200 | 7200 (run ends at a_end, step 5120) | D-BUDGET, `dtm/configs/<task>.sh` MAX_STEPS |
| ckpt_freq | 200 | 200 | 200 | 200 | D-SAVE (official 100) |
| world_size / layout | 8 (research runs: 2 nodes × 4) | same | same (official 4 x 2) | same (official 4 x 2) | yaml :73-75 + HYDRA_OVERRIDES |
| seed | 333 | 333 | 333 (override; yaml 42 :72) | 333 (override; yaml 42) | D-SEED |
| dataset rows | PACT GSM8K 7,473 | PACT MATH minus 39 prompts > 768 tokens = 7,457 (`train_rows: math_dtm768`, D1b) | PACT Countdown 9,949 | PACT Sudoku 20,000 (3-shot PACT prompt) | D1-TASKLAYER |
| few_shot | 0 (unused) | 0 (unused) | 0 (unused) | 3 (unused: PACT's prompt) | `train.py` `_build_dataset` ignores it |
| wandb | offline, project pact-baselines-dtm | same | same (override) | same (override) | D2-WANDB |
| eval (not part of training) | PACT eval_instruct_gsm8k.yaml | eval_instruct_math500.yaml | eval_instruct_countdown.yaml | eval_instruct_sudoku.yaml | configs/<task>.sh EVAL_CONFIG |
| what an eval checkpoint holds | EMA at phase-boundary steps (every 4th, P=800), raw student otherwise | EMA every 2nd (P=400) | EMA every 6th (P=1200) | raw student at every eval step; EMA only in the final export (5,120) | `lightning_module.py:412-418`; DEVIATIONS quirks |
