# MAPG recipe per task (Haran71/mask-aware-policy-gradients @5a10e472, 2026-10-04)

Resolution order (TrlParser): CLI (`configs/<task>.sh`: OFFICIAL_ARGS then REPRO_ARGS) > YAML named by `--config` >
`map/config.py` dataclass default (`DiffuGRPOConfig(GRPOConfig)`) > TRL @0f88c179 / transformers 4.49 default.
Official launch: `scripts/train_{gsm8k,math}.sh` = `accelerate launch --config_file map/configs/accelerate.yaml
--num_processes ${NUM_PROCESSES:-8} --module map.train --config map/configs/<task>.yaml` (no other CLI flag).
Every value below was re-resolved by `tests/test_mapg_dryrun.py` (output `tests/outputs/dryrun.txt`); the only fields the
CLI changes are the declared deviations (the test fails on any other change).

Paper = arXiv 2607.15200 (COLM 2026), local copy `Dofb_Paper/related_work/MAPG_mask_aware_policy_gradients_2607.15200.pdf`.
Line refs `y:N` = `map/configs/gsm8k.yaml` line N (math.yaml has the same line numbers; it differs only at y:1, 12, 30-31, 55).

## 1. Algorithm and optimizer (identical for all 4 tasks unless a column says otherwise)

| knob | GSM8K | MATH | Countdown (ext.) | Sudoku (ext.) | source | paper |
|---|---|---|---|---|---|---|
| yaml | gsm8k.yaml | math.yaml | gsm8k.yaml | gsm8k.yaml | configs/<task>.sh | — |
| learning_rate | 3e-6 | = | = | = | y:21 | App. A p.15 "3 × 10−6" |
| lr_scheduler_type | constant_with_warmup | = | = | = | y:22 | p.15 "constant schedule and a brief warmup" |
| warmup_ratio | 0.0001 | = | = | = | y:20 | p.15 |
| warmup_steps (effective) | **12 (pinned, D-WARMUP)** | 2 | 2 | 2 | CLI / HF ceil(0.0001·10800) | — |
| adam β1 / β2 / wd | 0.9 / 0.99 / 0.1 | = | = | = | y:16-18 | p.15 |
| max_grad_norm | 0.2 (applied: DeepSpeed `gradient_clipping` "auto" ← max_grad_norm, accelerate dataclasses.py:1115-1117, transformers integrations/deepspeed.py:160) | = | = | = | y:19 | p.15 |
| per_device_train_batch_size | 1 | = | = | = | y:25 | **p.15 says 3** (OPEN Q1) |
| gradient_accumulation_steps | 4 | = | = | = | y:27 | **p.15 says 2** (OPEN Q1) |
| processes | 8 | = | = | = | scripts/train_*.sh `NUM_PROCESSES:-8` | p.15/p.16 "8 H100" |
| num_generations G | 4 | = | = | = | y:23 | **p.15 says 6** (OPEN Q1) |
| advantage_estimator | rloo (leave-one-out mean, no std) | = | = | = | y:48; trainer.py:856-859 | Table 7a ablates RLOO/GRPO/GSPO as *algorithms*; shipped = RLOO baseline inside the GSPO loss |
| num_iterations μ | 12 | = | = | = | y:47 | p.15 "µ = 12" |
| beta (KL) | 0.0 | = | = | = | y:46 | p.15 "No KL" |
| sync_ref_model | false (config.py raises if true) | = | = | = | y:15; config.py:361 | **p.15 "synchronize the reference model every 64 steps"** (moot at β=0; OPEN Q5, informational) |
| loss_type | gspo (sequence-level ratio over the sampled tokens, `_gspo_partial`) | = | = | = | y:49; policy_losses.py:75-88, 272-317 | p.7, p.15 |
| clip_eps_low / high | 3e-4 / 4e-4 | = | = | = | y:50-51 | p.15 |
| averaging_mode | token_level (unused by gspo: gspo returns before averaging) | = | = | = | y:52; policy_losses.py:88 | — |
| use_stepmerge / N | true / 32 | = | = | = | y:53-54 | p.7 "N = 32" |
| stepmerge_sample_k_blocks K | **12** | **8** | 12 | 12 | y:55 | p.7 / App. E.3 p.18: "N = 32, K = 12 for our main results" (MATH ships 8: OPEN Q2) |
| stepmerge_blocks_per_microbatch | 1 | = | = | = | y:56 | — (memory knob) |
| use_position_likelihood | true | = | = | = | y:57 | Eq. 9-11 p.5-6 |
| position_likelihood_method / scope | softmax / segment | = | = | = | y:58-59 | Eq. 9 (Plackett–Luce) |
| position_likelihood_confidence / source | max_logit / gt | = | = | = | y:60, 63 | p.7 "unmasking score … maximum logit" |
| position_likelihood_temperature | 1.0 | = | = | = | y:61 | **App. E.4 p.18 τpos = 0.5** (OPEN Q3) |
| position_likelihood_lambda | 1.0 | = | = | = | y:62 | — |
| position_loss_type / clips | gspo / 3e-4 / 4e-4 | = | = | = | y:65-67 | p.7 "clipping the token and position importance ratios separately" |
| position_mask_token_clipped | false | = | = | = | y:64 | — |
| remasking | low_confidence | = | = | = | y:43 | — |
| decouple_position_token_sampling / stochastic_position_selection / position_sampling_temperature | false / false / 0.0 (rollouts: deterministic top-k on the probability of the Gumbel-sampled token) | = | = | = | y:69-72 ("These match the inspected launcher; paper stochastic sampling is not asserted.") | **p.15 "probabilistic remasking … 0.5 for remasking"; Eq. 9 samples U_t** (OPEN Q3) |
| temperature (token) | 0.9 | = | = | = | y:42 | p.15, E.4 "τtok = 0.9" |
| max_completion_length / block_length / diffusion_steps | 256 / 32 / 128 **in total** = 16 steps per block, 2 tokens per step (trainer.py:263 `steps_per_block = steps // num_blocks`) | = | = | = | y:37, 39-40 | p.7; p.15 says "128 diffusion steps per block", which contradicts the code and App. E.5 "|Ut| = 2" (code = 128 total; run unaffected) |
| generation_batch_size | 6 (≥ per-device 1: one generate call per micro-batch) | = | = | = | y:41 | — |
| random_masking / p_mask_prompt | true / 0.15 (only used by the non-StepMerge d1 estimator; unused here) | = | = | = | y:44-45 | — |
| cfg_scale | 0.0 | = | = | = | config.py:105 default | — |
| mask_id | 126336 | = | = | = | config.py:144 default | p.14 |
| LoRA r / α / dropout | 128 / 64 / 0.05 | = | = | = | y:8-10 | p.6, p.14 |
| LoRA target_modules | q,k,v,o,up,down,gate_proj — LLaDA has no o_proj/gate_proj/down_proj (its names are attn_out/ff_proj/ff_out), so PEFT adapts q_proj, k_proj, v_proj, up_proj only (official quirk, kept; same as SPG/wd1) | = | = | = | train.py:64 | p.14 says all attention + MLP projections |
| use_dora | false | = | = | = | config.py:41 | — |
| quantization | NF4 double-quant (train.py:41-46) → **removed, bf16 (D2-BF16)** | = | = | = | y:5 | p.6, p.14 "4-bit (NF4)" |
| attn_implementation | None (not set; LLaDA's own SDPA path) | = | = | = | ModelConfig default | p.6 says Flash Attention 2 (never passed by the code) |
| gradient_checkpointing (HF) | false | = | = | = | y:28 | — |
| LLaDA activation checkpointing | probe verdict (D9; not run yet) | probe | probe | probe | configs/<task>.sh ACT_CKPT | — |
| DeepSpeed | ZeRO-2, bf16, no offload | = | = | = | map/configs/accelerate.yaml | p.16 "DeepSpeed ZeRO-2" |
| seed | **333** (official 42) | = | = | = | CLI (D-SEED) / y:13 | — |
| max_prompt_length | **314** | **1927** | 200 (official; PACT max 190) | **1069** | CLI (D-PROMPTLEN) / y:38 = 200 | — |
| max_steps | **10800 = 900 × 12** | = | = | = | CLI (D-BUDGET); official `num_train_epochs: 10` (y:24) | p.16 "approximately 8,000 optimization steps" (GSM8K, MATH) |
| save_steps | **300 = 25 rounds** (official 100, not a multiple of μ) | = | = | = | CLI / y:34 | p.16 "every 100 steps" |
| save_total_limit / logging_steps / report_to | **1000** (official 100; D-BUDGET) / 1 / none | = | = | = | y:36, 33, 32 | — |
| ignore_data_skip | false (TRL/HF default; required by config.py:353 on resume) | = | = | = | default | — |

## 2. Task layer (D1-TASKLAYER; identical mechanism to SPG/wd1/DMPO)

| | GSM8K | MATH | Countdown | Sudoku |
|---|---|---|---|---|
| rows | PACT `gsm8k_train.jsonl` 7,473 (official openai/gsm8k train 7,473) | `math_train` 7,496 (official ankner/math-500 train 7,500) | `countdown_train` 9,949 | `sudoku_train` 20,000 (3-shot prompt, 1,069 tokens) |
| order | official `dataset.shuffle(seed=333)` (train.py:36, kept) then TRL RepeatRandomSampler(seed=333) | = | = | = |
| prompt | PACT system+user turns (`<think>`/`<answer>`); MAPG's own prompt (`<reasoning>`/`<answer>`, data_utils.py:18-26) not used | = | = | = |
| tokenization | TRL `maybe_apply_chat_template` + `tok(..., add_special_tokens=False)`, left pad (trainer.py:687-697) — ids identical to PACT's `apply_chat_template` on every row (parity test) | = | = | = |
| reward | PACT think 0.5 + answer 0.5 + correctness 3.0 (×1.0) | same components ×0.75 | countdown_format [-0.5,1] + correctness 0/3 (×0.25) | sudoku_format [0,1] + 3×cell fraction (×0.25) |
| MAPG official max | 4.0 nominal (xmlcount 0.5 + soft 0.5 + strict 0.5 + int 0.5 + correctness 2.0; reachable 3.5 because the soft regex has no DOTALL and excludes the strict layout) | 3.0 nominal (correctness 2.0 + 0.5 × boxed_in_answer 2.0; reachable 2.75, the d1 `"\boxed"` backspace escape) | none shipped → d1/SPG `countdown_reward_func` 1.0 (paper App. B p.16 follows d1/SPG) | none shipped → d1/SPG `sudoku_reward_func` 1.0 (cell fraction) |
| factor | 1.0 | 0.75 | 0.25 | 0.25 |

MAPG's GSM8K and MATH reward functions are the d1 family's (same five / two functions, same constants), so the
`tasklayer.reward_functions(task, "d1")` factors apply unchanged (`tests/test_mapg_parity.py` re-derives the maxima from
MAPG's own `map/reward_func.py`).

## 3. Batch geometry (per rollout round, all tasks)

8 processes × per-device 1 × accum 4 = **32 completions = 8 prompts × G 4**; each global micro-batch is 2 prompts × 4
completions, the 4 completions of a prompt on 4 different processes (rewards are `gather`ed before the RLOO baseline, and
TRL seeds each process with seed + rank, grpo_trainer.py:444). Rollouts are generated at `global_step % 12 == 0` and reused
for 12 optimizer steps (trainer.py:669-676). Each micro-step evaluates K StepMerge segments (12; MATH 8) of the 32,
sampled among the segments with ≥1 pre-EOS transition (trainer.py:929-986), with gradient; the old log-probs are computed
once per round over all 32 segments without gradient (trainer.py:768-782).
