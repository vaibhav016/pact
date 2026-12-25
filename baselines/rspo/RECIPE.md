# RSPO — recipe (every knob, value, source)

Resolution order (TrlParser): CLI in `configs/<task>.sh` (`OFFICIAL_ARGS` then `REPRO_ARGS`, later wins) > YAML
`repro/diffu-grpo/slurm_scripts/train.yaml` (= d1@faf85d6d) > `RSPOConfig` / `DiffuGRPOConfig` dataclass default > TRL /
transformers default. Resolved values below are copied from `tests/outputs/dryrun_<task>.json`
(`tests/dryrun_resolve_rspo.py`, run on our cluster 2026-10-08, venv_d1: trl 0.16.0.dev0, transformers 4.49.0, peft 0.15.1,
accelerate 1.4.0, torch 2.6.0). Paper refs: arXiv:2605.10218 v1. P = printed in the paper; U = USER 2026-10-08;
D = DEFAULT (SPEC §4, agent-recommended); d1 = inherited from d1's train.yaml / code.

| knob | GSM8K | MATH | Countdown | Sudoku | source |
|---|---|---|---|---|---|
| objective | Eq. 3.3, B.1 | = | = | = | P (p. 4–5, 15–16), `rspo_trainer.py` |
| λ (`rspo_lambda`) | 0.01 | = | = | = | P §5.1 p. 7, App. F; CLI |
| K (`rspo_K`) | 2 | = | = | = | P App. G p. 22; CLI |
| advantage | r − group mean (s_q = 1) | = | = | = | P App. F; d1 `diffu_grpo_trainer.py:540-546` |
| μ (`num_iterations`) | 1 | = | = | = | U; CLI |
| learning rate | 3e-6 | = | = | = | P App. G; CLI |
| schedule / warmup | constant / 0 | = | = | = | P "constant" + D (R6); CLI |
| AdamW β1, β2, eps | 0.9, 0.99, 1e-8 | = | = | = | P (β); eps HF default |
| weight decay | 0.01 | = | = | = | P App. G; CLI (d1 yaml 0.1 overridden) |
| grad clip | 0.2 | = | = | = | P; CLI (= d1 yaml) |
| G (`num_generations`) | 6 | 16 | 6 | 6 | P App. G; CLI |
| per-device × accum × GPUs | 6 × 2 × 8 = 96 | 16 × 2 × 8 = 256 | 96 | 96 | P totals; per_device == G (USER 2026-10-09, asserted); CLI |
| prompts per step (= round) | 16 | 16 | 16 | 16 | derived |
| generation_batch_size | 6 | 8 | 6 | 6 | D (chunking only); CLI |
| rollout gen length / block / steps | 256 / 32 / 128 | = | = | = | P §5.1, App. G; CLI |
| remasking | low_confidence | = | = | = | P ("highest confidence"); d1 yaml |
| rollout temperature | 0.9 | 0.9 | 0.9 | 0.3 | P App. G p. 23; CLI |
| cfg_scale | 0.0 | = | = | = | d1 default |
| β (KL) / sync_ref_model | 0.0 / false | = | = | = | D (R12); CLI |
| ELBO mask time | t~U, (1−1e-3)t+1e-3, completion only, resample empty | = | = | = | D (R2–R4); `rspo_t_eps` |
| LoRA r / α / dropout | 128 / 64 / 0.05 | = | = | = | P (r, α); D/d1 (dropout, yaml) |
| LoRA targets | q,k,v,o,up,down,gate (effective q,k,v,up) | = | = | = | d1 entry |
| model / dtype | LLaDA-8B-Instruct 08b83a6f, bf16, no quant | = | = | = | user; `common/model_load.py` |
| max_prompt_length | 314 | 1927 | 200 | 1069 | longest PACT prompt; CLI |
| seed | 333 | = | = | = | user; CLI |
| max_steps / save_steps | 900 / 25 | = | = | = | user (900 rounds); CLI |
| save_total_limit | 100 | = | = | = | CLI |
| activation checkpointing | per probe (not run) | per probe | per probe | per probe | D9 |
| reward (× factor) | PACT ×0.25 (max 1.0) | PACT ×0.25 (1.0) | PACT ×0.25 ([−0.125, 1.0]) | PACT ×0.25 (1.0) | USER 2026-10-09: normalised to [0, 1] (factor 1/PACT_MAX), family `rspo` from `repro/diffu-grpo/rspo_tasklayer.py` |
| prompts | PACT (zero-shot) | PACT | PACT | PACT 3-shot (U) | user |
| DeepSpeed | ZeRO-2 (d1 `accelerate_a100.yaml`), 2 nodes × 4 | = | = | = | d1 |
| ignored d1 knobs | `epsilon 0.5`, `p_mask_prompt 0.15`, `random_masking` (no loss effect) | | | | inert |

Entry: `repro/diffu-grpo/rspo_train.py` = `baselines/d1/repro/diffu-grpo/diffu_grpo_train.py` (copied 2026-10-08 22:5x)
with RSPOTrainer/RSPOConfig substituted (3 changed lines + header; `diff` in repro.patch).
