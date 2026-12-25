# DAM — recipe (every knob, value, source)

Resolution order (TrlParser): CLI in `configs/<task>.sh` > d1's `slurm_scripts/train.yaml` > `DAMConfig` /
`DiffuGRPOConfig` default > TRL / transformers default. Resolved values from `tests/outputs/dryrun_<task>.json`
(`tests/dryrun_resolve_dam.py`, our cluster, venv_d1, 2026-10-08). P = printed in the paper (arXiv:2602.07132 v2);
U = USER 2026-10-08; D = DEFAULT (SPEC §4); d1 = inherited from d1's yaml/code.

| knob | GSM8K | MATH | Countdown | Sudoku | source |
|---|---|---|---|---|---|
| objective | Eq. 11 + 14, adjoint Eq. 13, ratios Eq. 41 | = | = | = | P; `dam_trainer.py` |
| K (`dam_K`) | 12 | = | = | = | P App. C.2 |
| L (`num_iterations`) | 1 | = | = | = | U |
| states per GPU micro-batch / accum / GPUs | 1 / 2 / 8 | = | = | = | U (+ P accum 2, 8 GPUs) |
| rollouts (= states) per round | 16 | = | = | = | derived |
| continuations per step | 192 | = | = | = | derived |
| learning rate | 3e-6 | = | = | = | P |
| schedule / warmup | constant_with_warmup / ratio 1e-4 (1 step) | = | = | = | D8 / d1 yaml |
| AdamW β1, β2 / wd / clip | 0.9, 0.99 / 0.1 / 0.2 | = | = | = | P |
| LoRA r / α / dropout / targets | 128 / 64 / 0.05 / d1 list | = | = | = | P (r, α); d1 (dropout, targets) |
| rollout gen length / block / steps | 256 / 32 / 128 | = | = | = | D6; P decoding (App. C.2) |
| rollout temperature | 0.9 | 0.9 | 0.9 | 0.3 | D9 (d1) |
| continuation temperature | 1.0 | = | = | = | D9 |
| continuation schedule | blocks left to right; uniformly random positions inside a block (`dam_cont_order random`); first step 1 token, then 2/step | = | = | = | USER 2026-10-09 (positions) / D10 |
| X_t | keep each completion token w.p. t, t ~ U[0,1] (resample if nothing masked) | = | = | = | P Alg. 1 line 5; D4 (linear κ) |
| (Y, Z) | all K (`dam_use_all_k true`), mean over k | = | = | = | USER 2026-10-09 |
| λ^base weight | off | = | = | = | D4 |
| β (KL) / sync_ref_model | 0 / false | = | = | = | D15 |
| num_generations | 2 (nominal) | = | = | = | D3 |
| reward | PACT ×1.0 (max 4) | ×0.75 (3) | ×0.25 ([−0.125, 1]) | ×0.25 (1) | user; tasklayer d1 family (maxima match d1; correctness/format split does not — tilt differs, SPEC §2) |
| prompts | PACT | PACT | PACT | PACT 3-shot | U |
| max_prompt_length | 314 | 1927 | 200 | 1069 | longest PACT prompt |
| seed / max_steps / save_steps | 333 / 900 / 25 | = | = | = | user/U |
| model | LLaDA-8B-Instruct 08b83a6f bf16 | = | = | = | user |
| DeepSpeed | ZeRO-2, d1 `accelerate_a100.yaml`, 2 nodes × 4 | = | = | = | d1 |
| inert d1 knobs | epsilon, p_mask_prompt, random_masking, cfg_scale 0 | | | | — |

Entry: `repro/diffu-grpo/dam_train.py` = `baselines/d1/repro/diffu-grpo/diffu_grpo_train.py` (copied 2026-10-08) with
DAMTrainer/DAMConfig substituted.
