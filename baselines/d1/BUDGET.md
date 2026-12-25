# d1 — budget (900 rollout rounds per task)

One rollout round = every rank generates `gradient_accumulation_steps` micro-batches (each = 1 prompt × G completions)
at `global_step % μ == 0`, then μ optimizer steps reuse those buffered completions (`diffu_grpo_trainer.py:364-378`;
TRL RepeatRandomSampler `repeat_count = μ`). Hence `max_steps = 900 · μ`. Derived by `tests/dryrun_resolve_d1.py` on the
real row counts (`tests/outputs/dryrun_<task>.json`); the round/step accounting itself is checked on a 2-process toy run
(`tests/outputs/run_toy_<task>.out`).

| | GSM8K | MATH | Countdown | Sudoku |
|---|---|---|---|---|
| μ | 12 | 12 | 8 | 8 |
| `max_steps` = 900·μ | 10,800 | 10,800 | 7,200 | 7,200 |
| `save_steps` = 25·μ (checkpoints) | 300 (36) | 300 (36) | 200 (36) | 200 (36) |
| GPUs (official) / research layout | 8 / 2 × 4 H100 | 8 / 2 × 4 | 8 / 2 × 4 | 8 / 2 × 4 |
| prompts × G per round | 16 × 6 = 96 | 96 | 96 | 96 |
| total rollouts (900 rounds) | 86,400 | 86,400 | 86,400 | 86,400 |
| gradient-sample uses (96 × μ per round) | 1,036,800 | 1,036,800 | 691,200 | 691,200 |
| rows / rounds per epoch | 7,473 / 467 | 7,496 / 468 | 9,949 / 621 | 20,000 / 1,250 |
| epochs touched by 900 rounds | 2 (resume replay needed) | 2 | 2 | 1 |
| effective warmup | 6 (pinned official) | 2 | 1 | 1 |
| official budget (paper App. D.1) | 7,700 steps = 642 rounds | 6,600 = 550 | 5,000 = 625 | 3,800 = 475 |
| ours / official rounds | 1.40× | 1.64× | 1.44× | 1.89× |

Compared with the other reproduced methods at 900 rounds: SPG 96 completions/round (μ 4), wd1 48 (μ 12/12/12/8), DMPO
128 (μ 8), PACT/AGRPO their own counts — the per-round sample count differs across methods, as already declared.

## Compute estimate (not measured for d1 yet — the probe/smoke jobs will measure it)

d1's per-GPU work per round equals wd1's (both: 12 completions per GPU per round = 2 micro-batches of 6, μ inner updates
of 6 sequences, same 256-token / 128-step generation) plus two no-grad forwards of μ × 6 sequences per micro-batch (old
and reference log-probs, which wd1 does not compute). Counting a no-grad 6-sequence forward as 1 unit and forward+backward
as 3, a round costs about 256 (generation) + 6μ (updates) + 4μ (old/ref) units against wd1's 256 + 6μ, i.e. ×1.15 at μ 12
and ×1.10 at μ 8. Measured wd1 seconds per round on our cluster (25-round checkpoint spacing of the finished runs, 4 GPUs):
GSM8K 39.6, MATH 48 (whole_layer), Countdown (μ 12) 40.8, Sudoku (μ 8) 110.

| | GSM8K | MATH | Countdown | Sudoku | total |
|---|---|---|---|---|---|
| est. s / round (8 GPUs) | ~46 | ~55 | ~42 | ~121 | |
| est. wall time, 900 rounds | ~11.5 h | ~13.8 h | ~10.5 h | ~30 h | |
| est. GPU-h (8 GPUs) | ~92 | ~110 | ~84 | ~242 | **~530** (+~10% for chunk restarts) |
| ≤2 h chunks needed (≈6,600 s usable) / suggested N per array (estimate; re-size from the probe's round time) | 7 / 10 | 8 / 12 | 6 / 10 | 17 / 24 | |

Disk: a d1-family checkpoint is 2.6 GB (adapter 336 MB + ZeRO-2 optimizer shards; measured on SPG/wd1), so ~95 GB per
run, ~380 GB for the four (scratch 10.1 / 19 TiB on 2026-10-08).
