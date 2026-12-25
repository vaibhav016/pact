# d1 / diffu-GRPO (dllm-reasoning/d1 @faf85d6d, RL-only `*_base.sbatch`) — declared deviations (prepared 2026-10-08)

Audit object: `repro.patch` (= `diff -ruN --exclude=TREE.sha256 --exclude=UPSTREAM.json upstream repro`). The patch touches
ONE file, the entry script `diffu-grpo/diffu_grpo_train.py`. Byte-identical to upstream (sha256): `diffu_grpo_trainer.py`,
`diffu_grpo_config.py`, `reward_func.py`, `data_utils.py`, `math500_utils.py`, `slurm_scripts/train.yaml`,
`slurm_scripts/accelerate_a100.yaml` and every other file. Reward FACTOR per task (max total matched to d1's own code):
GSM8K 1.0, MATH 0.75, Countdown 0.25, Sudoku 0.25 (RECIPE.md). Same task layer, loader, guards and launcher as SPG / wd1 /
DMPO (`baselines/common`, unchanged).

| ID | What | Why | Effect class | Approved |
|---|---|---|---|---|
| D1-TASKLAYER | Official dataset loaders, reward functions, `shuffle(seed)` and "last 500" split (`diffu_grpo_train.py:39-72`) replaced by PACT's rows (`$BASELINE_DATA_DIR/<task>_train.jsonl`: GSM8K 7,473 / MATH 7,496 / Countdown 9,949 / Sudoku 20,000, sha256 checked against the meta file at load) and PACT's reward components × FACTOR (`common/tasklayer.py`, family `d1`). PACT's system+user prompts (`<think>`/`<answer>`, Countdown `expr = target`, Sudoku with 3 worked examples) replace d1's `<reasoning>` prompts. Row order is immaterial: TRL's RepeatRandomSampler re-permutes indices with the run seed. `--dataset` maps 1:1 to the PACT task (`TASK_OF`); `code` and anything else is refused. `CD_SIGN_CREDIT` must be 0 (the wrapper raises). Parity 2026-10-08 (venv_d1 trainer tokenization path vs PACT's `apply_chat_template`): prompt ids identical on all rows of all four tasks; rewards = FACTOR × PACT value with 0 mismatches on 2,428 / 2,505 / 2,567 / 2,566 completions (`tests/outputs/parity_rewards_d1.out`) | apples-to-apples task layer with PACT/AGRPO | task layer | user 2026-09-13 |
| D2-BF16 | Hard-coded 4-bit NF4 `BitsAndBytesConfig` removed (`diffu_grpo_train.py:77-91`); pinned snapshot `08b83a6f` loaded as PACT loads it (bf16, no quantization) via `common/model_load.py` (asserts bf16, no quantized modules, modeling sha, ~8.02B params); tokenizer from the same snapshot; `--load_in_4bit false` passed for clarity (the YAML flag was never read). bitsandbytes is not installed in venv_d1 Because the reference policy is the same base with the adapter disabled (`diffu_grpo_trainer.py:479-483`), D2 also changes π_ref: bf16 here, NF4 in the official runs | same base model and precision as PACT | model load | user 2026-09-13 |
| D3-GUARDS | Callbacks `ParamSyncGuard` (cross-rank trainable-parameter checksum + peak GPU memory, raises on spread) and `RoundGuard` (max_steps/save_steps multiples of μ; checkpoints on round boundaries; full run must be 900 rounds) | detect silent sync loss and off-round checkpoints | logging/assertion | plan |
| D4-RESUME | `trainer.train(resume_from_checkpoint=$BASELINE_RESUME_FROM)` for ≤2 h Slurm chunks (launcher resumes only from a complete, round-aligned checkpoint); `RoundAlignedDeadline` saves and stops before the job limit only at a round boundary; `SamplerEpochReplay` (truthful `RepeatRandomSampler.__len__` + per-epoch permutation replay) because GSM8K (467 rounds/epoch), MATH (468) and Countdown (621) cross into epoch 2 within 900 rounds. With d1's geometry TRL's `__len__` over-counts steps per epoch on all three (5,605 vs 5,604; 5,622 vs 5,616; 4,974 vs 4,968), so without the fix even an uninterrupted run would replay epoch 0's permutation in epoch 1. `tests/outputs/test_sampler_epochs_d1.out`: 0 mismatches vs the official order at every start point incl. epoch boundaries ±2 rounds, ranks 0 and 7 (pre-fix logic: 11/11 mismatch on GSM8K, MATH, Countdown) | cluster rule | infra | plan |
| D-SEED | `--seed 333` (official 42, train.yaml:17) | user decision | seed value | user 2026-09-13 |
| D-BUDGET | `--max_steps 900·μ` = 900 rollout rounds (10,800 / 10,800 / 7,200 / 7,200); `--save_steps 25·μ` (official 100). Official runs: `num_train_epochs 10`, paper-reported 7,700 / 6,600 / 5,000 / 3,800 steps | same 900 rollout rounds as PACT/AGRPO | budget | user 2026-09-13 |
| D-WARMUP | GSM8K: `--warmup_steps 6` pins the official warmup length (HF `ceil(0.0001 × 10 epochs × 5,605 steps/epoch)` = 6 on the official 7,473 rows with TRL's own `__len__`; recomputed with accelerate's BatchSamplerShard in `dryrun_gsm8k.json`). MATH / Countdown / Sudoku: not pinned — the official `warmup_ratio 0.0001` applies to our max_steps (2 / 1 / 1 steps; with `constant_with_warmup` step 0 runs at LR 0). The official runs applied the same ratio over 10 epochs of their own, larger training sets: MATH (7,500 rows) ≈ 6 steps (0.5 round), Countdown (≈239.6k rows) ≈ 120 steps (15 rounds), Sudoku (999,500 rows) 500 steps (62.5 rounds, 7% of our budget) | GSM8K: keep the official schedule shape (as SPG/wd1/DMPO); others: the 2026-09-14 rule | LR schedule | GSM8K verifier finding 2026-09-13; others user 2026-09-14 |
| D-PROMPTLEN | `--max_prompt_length` = longest PACT prompt where it exceeds the official 200: GSM8K 314, MATH 1927, Sudoku 1069; Countdown keeps 200 (PACT max 190). TRL keeps `prompt_ids[:, -max_prompt_length:]`, so no PACT prompt is truncated | PACT prompts are longer than d1's | no truncation | consequence of D1 |
| D9-ACTCKPT | Env `BASELINE_ACT_CKPT=whole_layer` (from `configs/<task>.sh` `ACT_CKPT`) calls LLaDA's `set_activation_checkpointing("whole_layer")` before LoRA wrapping, exactly as for SPG/wd1/DMPO; enabled per task ONLY on a `probe_smoke_d1.sbatch` verdict recorded as `PROBE_VERDICT=<job>:<off|whole_layer>`. **No verdict yet for any d1 task** (no job run); `run_baseline.sh` refuses a non-GSM8K full run without one. It cannot reduce d1's generation-time no-grad log-prob pass (the research STATUS log (not shipped)) | fit the official per-device batch in bf16 with PACT's longer prompts | memory only (exact up to GPU nondeterminism, measured for SPG/wd1/DMPO 2026-09-14) | user 2026-09-14 |

- Untouched: `diffu_grpo_trainer.py`, `diffu_grpo_config.py`, `reward_func.py`, `data_utils.py`, `math500_utils.py`,
  `slurm_scripts/*` (CPU test: upstream and repro `DiffuGRPOTrainer.compute_loss` give bit-identical losses and gradients on
  the same inputs, `tests/outputs/run_toy_*.out`).
- Launch: `configs/<task>.sh` reproduce `slurm_scripts/<task>_base.sbatch` flag for flag (`--config ./train.yaml
  --num_iterations μ --dataset <task>`; model path, run name and output dir set by the launcher); 8 processes = 2 nodes × 4 H100 (official 1 node × 8 A100), DeepSpeed ZeRO-2 accelerate config unchanged; official 72 h jobs chunked at 2 h.
- Official quirks kept (RECIPE.md Q1-Q7): Sudoku at temperature 0.9 because of the missing backslash in
  `sudoku_base.sbatch:34`; mask-seed index starts at 1; LoRA target list naming modules LLaDA lacks (q/k/v/up adapted);
  global `set_seed(mask_seed)` in every log-prob forward; `"\boxed"` escape in `math500_utils.py` (only affects the
  official maximum); old/ref log-probs in train mode in one μ × 6 forward; no attention mask at generation (one prompt per
  micro-batch, so no padding).
- No-ops kept as configured: `sync_ref_model True` (TRL drops it for PEFT models), accelerate yaml `gradient_clip: 1` (not
  an accelerate key; DeepSpeed clips at `max_grad_norm` 0.2), accelerate yaml `overlap_comm: true` (not an accelerate key
  either; DeepSpeed default applies, communication only), `attn_implementation: flash_attention_2` (never read).
- Paper ≠ code, code kept (RECIPE.md §Paper vs code): token-mean loss over the micro-batch instead of the per-sequence
  mean of Eq. 3/4; per-token k3 KL instead of the sequence-level KL; with accumulation 2 and even μ each group sees μ/2
  distinct prompt masks, each twice (RECIPE.md Q2).
- Environment: venv_d1 = d1 env.yml pins minus bitsandbytes (RECIPE.md §Environment). sympy 1.13.1 vs PACT's 1.14.0:
  reward parity above (sample, not proof).
- Evaluation: PACT's eval chain with PACT's per-task settings (`EVAL_CONFIG`/`EVAL_TAG` in configs/<task>.sh, GSM8K
  `eval_instruct_gsm8k.yaml` untagged), LEN 256 and 512, via scripts/eval_checkpoints.sh.
  Checkpoints load through `agrpo/eval.py:152-153` (`PeftModel.from_pretrained`): tested on a toy checkpoint written by
  the real entry, tensor-name scheme identical to a real SPG 8B checkpoint (`tests/outputs/test_eval_load_d1.out`).
