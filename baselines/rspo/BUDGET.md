# RSPO — budget (900 rollout rounds)

| | GSM8K | MATH | Countdown | Sudoku |
|---|---|---|---|---|
| μ (inner updates per round) | 1 (USER 2026-10-08) | 1 | 1 | 1 |
| max_steps = 900·μ | 900 | 900 | 900 | 900 |
| prompts × G per round | 16 × 6 | 16 × 16 | 16 × 6 | 16 × 6 |
| rollouts per round | 96 | 256 | 96 | 96 |
| total rollouts | 86,400 | 230,400 | 86,400 | 86,400 |
| ELBO forwards per completion (θ with grad + ref no-grad) | 2 × K=2 | = | = | = |
| rows / rounds per epoch | 7,473 / 467 | 7,496 / 468 | 9,949 / 621 | 20,000 / 1,250 |
| epoch boundary at round | 467 | 468 | 621 | none |
| save cadence | every 25 rounds (36 checkpoints) | = | = | = |
| GPUs | 8 × H100 (research runs: 2 nodes × 4) | = | = | = |
| paper budget | up to 1.5k steps | up to 1.5k | up to 2k | up to 2k |

GPU-hours: **not measured** (no probe/smoke run yet; the probe's S round time sets it). Rough estimate from the
d1-family round times measured on our cluster 2026-09-14 (wd1/SPG/DMPO 41–120 s per round, generation-dominated) and RSPO's single
update per round: GSM8K/Countdown ≈ 40–60 s/round → 10–15 h ≈ 80–120 GPU-h; Sudoku (1,069-token prompts) ≈ 80 s →
≈ 160 GPU-h; MATH (16 completions per device, prompts to 1,927 tokens, likely whole_layer) ≈ 150–250 s → 300–500 GPU-h.
Chunks per array (`submit_full_d1.sh N=`): ⌈900 / rounds-per-2h-chunk⌉ + headroom, from the probe S time.
