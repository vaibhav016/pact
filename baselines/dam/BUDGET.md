# DAM — budget (900 rollout rounds, USER 2026-10-08: L = 1)

| | GSM8K | MATH | Countdown | Sudoku |
|---|---|---|---|---|
| L (gradient steps per round) | 1 | 1 | 1 | 1 |
| max_steps = 900·L | 900 | 900 | 900 | 900 |
| rollouts (training states) per round | 16 | 16 | 16 | 16 |
| continuations per round (K = 12) | 192 | 192 | 192 | 192 |
| total rollouts / continuations | 14,400 / 172,800 | = | = | = |
| rows / rounds per epoch | 7,473 / 467 | 7,496 / 468 | 9,949 / 621 | 20,000 / 1,250 |
| epoch boundary at round | 467 | 468 | 621 | none |
| save cadence | every 25 rounds (36 checkpoints) | = | = | = |
| GPUs | 8 × H100 (research runs: 2 nodes × 4) | = | = | = |
| paper budget | 3000 gradient steps | 3500 (read, D5) | 4000 (read, D5) | not stated |

Cost per optimizer step per GPU (length 256): one d1 rollout of 1 sequence × 2 micro-batches (128 steps), plus 2 × 12
continuations × ≈ E[masked]/2 ≈ 64 decode steps × 2 forwards (adapter, base) ≈ 3,100 sequence-forwards (batched 12), plus 2
gradient forwards of one sequence. **Not measured** (no GPU run yet). Rough estimate: ≈ 2–4 d1-round-generations per step
→ ≈ 100–250 s per step → 900 steps ≈ 25–60 h ≈ 200–500 GPU-h per task (MATH/Sudoku at the upper end: 1–2k-token prompts).
The probe's S round time replaces this. With L = 1 the paper's 3000–4000-step budget is not matched (declared, D-L).
