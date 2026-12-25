# RSPO — declared deviations (built from the paper; 2026-10-08)

RSPO has **no public code** (checked 2026-10-08, SPEC.md header). The implementation is new files on d1's TRL stack:
`repro/` = a copy of `baselines/d1/upstream` (dllm-reasoning/d1@faf85d6d, TREE.sha256 there) plus
`repro/diffu-grpo/{rspo_config.py, rspo_trainer.py, rspo_train.py}`; no d1 file is modified (`repro.patch` =
`diff -ruN d1/upstream rspo/repro`, new files only). "Official" below means **the paper's printed values**; every
knob the paper does not print is a DEFAULT listed in SPEC.md §4 (agent-recommended, not user-decided).

Audit object: `repro.patch`. Labels: **USER 2026-10-08** = user decision; **DEFAULT** = agent-recommended, user may override.

| ID | What | Why | Effect class | Approved |
|---|---|---|---|---|
| D0-NOCODE | Algorithm 1 / Eq. 3.3 / Eq. B.1 implemented as `RSPOTrainer(DiffuGRPOTrainer)`: overrides `compute_loss` only; generation, rewards, advantages (r − group mean = RSPO's s_q = 1), sampler and `_prepare_inputs` are d1's, inherited unchanged | no official code; paper says TRL + d1/wd1 protocol | method implementation | plan (built-from-paper) |
| D-MU | `num_iterations 1`, max_steps = 900 | Alg. 1 samples every step | budget / algorithm | USER 2026-10-08 |
| D1-TASKLAYER | PACT's rows, prompts and reward components via `common/tasklayer.py`, **normalised to [0, 1] on every task: factor 1/PACT_MAX = 0.25** (family `rspo`, registered at runtime by `repro/diffu-grpo/rspo_tasklayer.py`; common/tasklayer.py not edited). Paper: d1's datasets and rewards, zero-shot prompts, its own Sudoku split by solution; its training-reward plots (Fig. 2/4) are on ≤ 1 axes. Parity re-run with the new factor: `tests/outputs/parity_rewards_<task>.out` | apples-to-apples task layer; with s_q = 1 the factor sets the target scale Ã/λ, so λ = 0.01 acts on the paper's plotted scale | task layer / target scale | USER 2026-10-09 (factor), USER 2026-10-08 (Sudoku = PACT 3-shot) |
| D2-BF16 | pinned LLaDA-8B-Instruct `08b83a6f` loaded by `common/model_load.py` (bf16, no quantization); the paper does not state quantization (d1's entry hard-codes 4-bit NF4) | same base model/precision as PACT | model load | user 2026-09-13 |
| D3-GUARDS | `ParamSyncGuard`, `RoundGuard(mu=1)` | detect lost gradient sync, off-round checkpoints | logging/assertion | plan |
| D4-RESUME | `trainer.train(resume_from_checkpoint=$BASELINE_RESUME_FROM)`, `RoundAlignedDeadline`, `SamplerEpochReplay` (truthful `__len__`); 900 rounds cross one epoch on GSM8K (467), MATH (468), Countdown (621) — the replay callback keeps the permutation after a resume (toy test B crosses an epoch) | ≤2 h Slurm chunks | infra | plan |
| D-SEED | `--seed 333` | user decision | seed value | user 2026-09-13 |
| D-BUDGET | 900 rounds (paper: "up to 1.5k" steps GSM8K/MATH, "up to 2k" Countdown/Sudoku) | same 900 rollout rounds as PACT | budget | user |
| D-SAVE | `--save_steps 25`, `--save_total_limit 100` (paper evaluates every 100 steps, picks the best average over lengths 256/512) | PACT's 25-round grid; eval by PACT's chain | cadence | user |
| D-PROMPTLEN | `--max_prompt_length` 314 / 1927 / 200 / 1069 (GSM8K/MATH/Countdown/Sudoku) = longest PACT prompt (Countdown: d1's 200 ≥ 190) | no truncation of PACT prompts | none | consequence of D1 |
| D9-ACTCKPT | LLaDA `whole_layer` checkpointing only on a `probe_smoke_d1.sbatch` verdict (not run yet; MATH's 16 × 2 × K=2 = 32 sequences of up to 2,183 tokens will almost surely need it) | fit in bf16 | memory only | user 2026-09-14 rule |
| D-R2..R4 | B.1 masks: t ~ U(0,1) → (1−1e-3)t+1e-3, Bernoulli(t) on completion tokens through the first EOS, resample if empty; prompt never masked; post-EOS always masked and never scored — **so the post-EOS context is shown to the model as [mask], not as the EOS padding it generated** (audit P N1; the LLaDA-style alternative puts the padding in the Bernoulli pool, L_c = 256) | paper silent (SPEC R2–R4) | estimator choice that changes the context | DEFAULT |
| D-R5 | per-device == G, asserted (6 × 2 for GSM8K/Countdown/Sudoku, 16 × 2 for MATH): each micro-batch is exactly one prompt group, so micro-batch centering = group centering (Lemma 1) and no left padding enters the forward (d1 calls the model without an attention mask; audit P N4) | paper prints only totals (96 / 256) | batching | USER 2026-10-09 |
| D-TRUNC | runtime assertion in `RSPOTrainer._generate_and_score_completions`: every prompt, tokenized as d1 tokenizes it, fits `max_prompt_length` (d1's left-slice would otherwise truncate silently; audit R N4) | brief: assert no truncation | assertion | USER 2026-10-09 |
| D-MEMFALLBACK | **plan only, not enabled**: if a probe fails even with whole_layer, run the K = 2 mask sets one at a time with a backward each (same gradient as Eq. 3.3; SPEC R19) | memory | none (not active) | USER 2026-10-09 |
| D-R6 | `lr_scheduler_type constant`, no warmup (d1: constant_with_warmup, ratio 1e-4) | paper: "constant learning-rate schedule" | LR schedule | DEFAULT |
| D-R7 | LoRA dropout 0.05 and d1's target list (effective q,k,v,up on LLaDA) from d1's train.yaml | unprinted | LoRA | DEFAULT |
| D-R11 | B.1 masks from a local `torch.Generator` seeded by (seed, global_step, rank, _step % accum); d1's `forward_process` (global `set_seed(mask_seed)`) is not used | RSPO has its own estimator; resume-invariant | RNG only | DEFAULT |
| D-R12 | `--beta 0.0`, `--sync_ref_model false` (reference = adapter-disabled base, fixed) | no KL term; App. F: no reference EMA | none vs paper | DEFAULT (consistent with paper) |
| D-EVAL | no in-training eval; PACT's `agrpo/eval.py` (greedy, block 32, steps len/2) at 256 and 512 on PACT's test sets; checkpoints = PEFT adapters | single eval layer | eval | user |

Inherited d1 quirks kept: `generate` uses `model.dtype` Gumbel noise and `torch.cuda.amp.autocast(enabled=fp16)` (d1
lines 164–208); TRL's `RepeatRandomSampler` per-epoch permutation; d1's `mask_seeds` draw from the global RNG each
generation (now unused by the loss, still consumed — keeps the RNG stream as d1's).
