# MAPG budget (900 rollout rounds per task; nothing launched)

| | GSM8K | MATH | Countdown (ext.) | Sudoku (ext.) |
|---|---|---|---|---|
| μ (num_iterations: optimizer steps per rollout round) | 12 | 12 | 12 | 12 |
| max_steps = 900 · μ | 10,800 | 10,800 | 10,800 | 10,800 |
| completions per round (8 GPUs × per-device 1 × accum 4) | 32 | 32 | 32 | 32 |
| prompts per round (G = 4) | 8 | 8 | 8 | 8 |
| total completions (prompts) | 28,800 (7,200) | 28,800 (7,200) | 28,800 (7,200) | 28,800 (7,200) |
| PACT rows / rounds per epoch | 7,473 / 934 | 7,496 / 937 | 9,949 / 1,243 | 20,000 / 2,500 |
| epochs covered (every prompt drawn at most once) | 0.964 | 0.961 | 0.724 | 0.360 |
| warmup steps (effective) | 12 (pinned) | 2 | 2 | 2 |
| checkpoint cadence | 300 steps = 25 rounds → 36 checkpoints | = | = | = |
| GPUs | 8 H100 = 2 our cluster nodes × 4 | = | = | = |
| StepMerge forwards with gradient per micro-step (K) | 12 | 8 | 12 | 12 |
| prompt tokens (max / mean, PACT) | 314 / 154 | 1,927 / 170 | 190 / 189 | 1,069 / 1,069 |

All rows above were resolved from the real config by `tests/test_mapg_dryrun.py` and the round/sampler arithmetic was
replayed on the real row counts by `tests/test_mapg_rounds.py` (outputs in `tests/outputs/`).

Per round, per GPU (from the code): rollout = 4 micro-batches × 128 denoising forwards (no grad); old log-probs = 4 × 32
StepMerge segment forwards (no grad, trainer.py:768-782); updates = 12 steps × 4 micro-steps × K segment forwards + backward.
GSM8K: 512 + 128 forwards without gradient and 576 forward+backward per round; MATH 384 forward+backward.

## Official budget for comparison
- Shipped yaml: `num_train_epochs: 10` → GSM8K 10 × 11,209 = 112,090 steps (9,340 rounds). Paper App. A p.16: "approximately
  8,000 optimization steps" for GSM8K and for MATH (≈ 667 rounds); checkpoints every 100 steps, evaluated at each.
- Our 900 rounds = 10,800 steps, i.e. 1.35× the paper's step count (more than the paper trained; user rule: same 900 rounds as PACT).

## GPU-hour estimate (to be replaced by the probe's measured S round time)
- Published throughput: paper Table 2a (p.8): 290 optimizer steps/h on 8 H100 (NF4, GSM8K rollouts of 256 tokens; "Ours").
  10,800 steps / 290 = **37 h wall, ≈ 300 GPU-h** for GSM8K (paper Table 5 states "∼160 GPU hours" for its own run, which at
  290 steps/h would be ≈ 5,500 steps; the two tables are not consistent, so take 160–300 GPU-h per 900 rounds as the range).
- bf16 instead of NF4 removes the 4-bit dequantization (faster matmuls); PACT's prompts differ from MAPG's own (GSM8K
  max 314 tokens vs the official 200-token limit). Countdown is GSM8K-like (≈ 190-token prompts, K 12): ≈ 300 GPU-h. MATH: K 8 (fewer update forwards) but
  prompts up to 1,927 tokens and probably whole_layer checkpointing (≈ +30% backward): ≈ 300–400 GPU-h. Sudoku: every prompt
  1,069 tokens (≈ 3.2× GSM8K's sequence) → ≈ 2.5–3× GSM8K: ≈ 750–900 GPU-h.
- **Total ≈ 1,650–1,900 GPU-h for the four runs** (uncertain by ±50% until measured).
- Chunks: at 290 steps/h a 2 h chunk (≈ 1.85 h of training after start-up) is ≈ 45 rounds → GSM8K ≈ 20 chunks, Sudoku ≈ 55;
  size N for `submit_full_mapg.sh` from the probe: N ≈ 900 / (6,600 s / (S train_runtime / 2)) + 20%.

## Scratch
LoRA r 128 on q/k/v/up (the only matching targets): 167.8 M trainable parameters. Per checkpoint ≈ 0.7 GB adapter (fp32 LoRA
weights) + ≈ 2.0 GB DeepSpeed ZeRO-2 optimizer/master state (`global_step*/`) → ≈ 2.7 GB × 36 ≈ 100 GB per run, ≈ 400 GB for
four. Plan risk: keep optimizer state only for the last two checkpoints (OPEN Q10).
