# Code map and configuration keys

## Where the method lives

| paper | code |
|---|---|
| transition kernel: order draw + token softmaxes (Eq. kernel) | `pact/generate.py`, `unmasking: stochastic_confidence` (rollouts); evaluation uses `low_confidence` |
| consistency residual δ_t and reward anchors (Eq. loss) | `pact/pact_loss.py`, `PACTTrainer._pact_micro_loss` in `pact/pact_trainer.py` |
| potential head f_φ = log h_φ | `PACTValueHead` in `pact/pact_trainer.py`: 2-layer MLP on the mean-pooled final hidden state, zero-initialized last layer, its own param group (`pact_head_lr`, `pact_head_clip`), saved as `pact_head.pt` in each checkpoint |
| reference π_ref | the same network with LoRA adapters disabled (`pact_ref: base`) |
| K stratified transitions per trajectory | `pact_k` |
| per-block update schedule (8 optimizer steps per round) | `LFPOTrainer` (`pact/lfpo_trainer.py`): `lfpo_block_mode: trajs`, `lfpo_block_trajs: 1` per process, `lfpo_update_mode: per_block` |
| exact speed-ups (selective LM head, hidden-state capture) | `pact/fast_paths.py` (`fast_paths: true`) |
| evaluation | `pact/eval.py` (+ `configs/eval/*.yaml`) |

PACT was developed under the name DOFB, on top of an LFPO reproduction and of AGRPO's trainer. This is why
`PACTTrainer` subclasses `LFPOTrainer`, which subclasses `AGRPOTrainer`, and why the configs carry `lfpo_*` keys. With
PACT's settings (`pact_lfpo_lambda: 0`, `lfpo_rollout_policy: current`) LFPO's own loss is not used. Only its rollout
batching and per-block optimizer schedule are. The `lfpo_*` research extensions (GCVT, DOCA, dynamic sampling, aligned
contrast) are opt-in and off in every config here.

The paper calls f_φ the *potential*; the code calls the head a "value head" (`pact_value_lambda` is the anchor weight,
`pact_value_log_scale: true` puts the anchor on the log scale, `(f_φ(x) − r/β)²`).

## PACT keys (`pact/pact_config.py`)

| key | paper | value in every config |
|---|---|---|
| `pact_beta` | tilt β (boundary `f_φ(x_0) = r/β`) | 0.1 |
| `pact_tau_order` | order temperature τ_o | 0.2 |
| `pact_k` | transitions per trajectory K | 16 |
| `pact_value_lambda` | anchor weight | 1.0 |
| `pact_value_log_scale` | anchor on the log scale | true |
| `pact_head_hidden` / `pact_head_lr` / `pact_head_clip` | potential head width / learning rate / grad clip | 256 / 1e-3 / 5.0 |
| `pact_token_term` / `pact_order_term` | token log-ratio in the residual / order (Plackett–Luce) log-ratio, γ_ord | true / false |
| `pact_ref` | reference | base |
| `pact_micro` | transitions per micro-batch (memory only) | 4 |
| `pact_order_head`, `pact_ordhead_lr` | decoupled order head (ablation "head") | off |
| `pact_path_residual`, `pact_path_exact`, `pact_residual_off` | ablations: path-level residual, exact path balance, anchors only | off |
| `pact_updates_per_iter`, `pact_beta_schedule`, `pact_stopgrad_next`, `pact_lfpo_lambda` | research options | 1 / "" / false / 0.0 |

`tests/test_pact_rebuttal.py` checks that with the ablation flags off the trainer computes exactly what the trainer
did before those flags were added.

## Research-era configs

Configs from the research code use `dofb_*` keys. `pact/legacy_keys.py` renames them to `pact_*` on load
(`train_pact.py`, `train_trafl.py`, `eval.py`). Old `--dofb_*` command-line flags work too. The dataclass defaults are
unchanged by the rename; `tests/test_release.py` checks this against the research code when `PACT_SOURCE_ROOT` is set.
Checkpoint files follow the rename: the potential head is saved as `pact_head.pt`. On resume the trainer (and
`scripts/train.sh`) also accepts the research-era name `dofb_head.pt` (and `dofb_ordhead.pt`), which is what research
checkpoints carry.

## Environment variables read by the code

| variable | effect |
|---|---|
| `LFPO_EVAL_OUT` | `eval.py` writes a JSON with accuracy and per-example completions (used by `scripts/eval_checkpoints.sh`) |
| `LFPO_SHARD`, `LFPO_NUM_SHARDS` | `eval.py` evaluates only every n-th example (sharded evaluation) |
| `LFPO_ORDHEAD` | `eval.py` loads a decoupled order head (`pact_ordhead.pt`) from that checkpoint dir |
| `CD_SIGN_CREDIT` | Countdown training reward: partial credit for `-target` (default 0.0 = off; every paper run used 0) |
| `SLURM_JOB_END_TIME` / `SLURM_JOB_ID` | deadline checkpointing (`deadline_checkpoint: true`): save and stop before the job's time limit |
