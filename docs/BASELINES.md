# Baselines

Every method of Table 1 that we re-ran, on the same task layer (PACT's datasets, prompts, row order and reward components),
the same model (LLaDA-8B-Instruct, snapshot `08b83a6feb34df1a6011b80c3c00c7563e963b07`, bf16, no quantization), seed 333,
900 rollout rounds, a checkpoint every 25 rounds, and PACT's evaluation (`pact/eval.py`) at generation length 256 and 512.
AGRPO and TraFL live in `pact/` (configs in `configs/agrpo/`, `configs/trafl/`); everything below is under `baselines/`.

| method | code | upstream (pinned) | license | stack | GPUs | μ (G / M / C / S) | optimizer steps (G / M / C / S) |
|---|---|---|---|---|---|---|---|
| d1 (diffu-GRPO, RL only) | official | [dllm-reasoning/d1](https://github.com/dllm-reasoning/d1) @ `faf85d6d` | Apache-2.0 | d1 | 8 | 12 / 12 / 8 / 8 | 10,800 / 10,800 / 7,200 / 7,200 |
| wd1 | official | [xiaohangt/wd1](https://github.com/xiaohangt/wd1) @ `1a2e254f` | Apache-2.0 | d1 | 4 | 12 / 12 / 12 / 8 | 10,800 / 10,800 / 10,800 / 7,200 |
| SPG | official | [facebookresearch/SPG](https://github.com/facebookresearch/SPG) @ `bc8f521c` | MIT | d1 | 8 | 4 / 4 / 4 / 4 | 3,600 each |
| DMPO | official | [yuchen-zhu-zyc/DMPO](https://github.com/yuchen-zhu-zyc/DMPO) @ `e037f666` | Apache-2.0 | d1 | 8 | 8 / 8 / 8 / 8 | 7,200 each |
| MAPG | official (GSM8K/MATH), extended (Countdown/Sudoku) | [Haran71/mask-aware-policy-gradients](https://github.com/Haran71/mask-aware-policy-gradients) @ `5a10e472` | Apache-2.0 | d1 | 8 | 12 each | 10,800 each |
| RSPO | **built from the paper** (arXiv:2605.10218) on d1's code | d1 @ `faf85d6d` | Apache-2.0 (d1) | d1 | 8 | 1 each | 900 each |
| DAM | **built from the paper** (arXiv:2602.07132) on d1's code | d1 @ `faf85d6d` | Apache-2.0 (d1) | d1 | 8 | 1 each | 900 each |
| DTM | official (Countdown/Sudoku), extended (GSM8K/MATH) | [yuyuanchen0/dtm](https://github.com/yuyuanchen0/dtm) @ `901c244b` | MIT | dtm | 8 | no rollout rounds | 7,200 cap (Sudoku's official schedule ends at 5,120) |

μ = inner optimizer updates per rollout round, so `max_steps = 900 · μ` and **round = global_step / μ** (checkpoint
directories are named by global step). "ACT_CKPT=whole_layer" in a config means LLaDA's activation checkpointing was
switched on because the official batch did not fit 80 GB; it is numerically exact (measured, see each DEVIATIONS.md D9).

## Layout

```
baselines/
  run_baseline.sh            generic launcher (one command per method x task, below)
  slurm_example.sbatch       optional Slurm wrapper (placeholders only)
  requirements-d1.txt        exact freeze of the d1-family stack (Python 3.10.13)
  requirements-dtm.txt       exact freeze of the DTM stack (Python 3.10.13)
  common/                    shared task layer (tasklayer.py -> ../../pact), model loader, HF callbacks, DTM .ckpt -> PEFT converter
  <method>/
    repro/                   the code that ran = upstream @ commit + repro.patch (large unused assets removed, see below)
    repro.patch              every change against upstream ([BASELINE-REPRO] markers in the code)
    UPSTREAM.json            upstream url, commit, tree hash, license file
    configs/<task>.sh        the run definition: OFFICIAL_ARGS (the upstream command, flag for flag) + REPRO_ARGS (declared deviations)
    DEVIATIONS.md            every deviation from upstream, with its reason
    RECIPE.md / BUDGET.md / SPEC.md   per-knob provenance, step/compute accounting, the paper-derived spec (RSPO, DAM)
    tests/                   CPU tests
  tools/                     build_source_map.py, check_configs.sh, check_patches.sh, fetch_upstream.sh
```

## Environments

Both stacks are Python 3.10.13 with CUDA 12.x; the files are exact freezes of the environments the runs used.

```bash
# d1 family (d1, wd1, SPG, DMPO, MAPG, RSPO, DAM)
python3.10 -m venv venv_d1 && source venv_d1/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r baselines/requirements-d1.txt --extra-index-url https://download.pytorch.org/whl/cu124   # minus deepspeed if it fails to build, then:
DS_BUILD_OPS=0 pip install --no-build-isolation deepspeed==0.16.4                                       # needs CUDA_HOME
# DTM
python3.10 -m venv venv_dtm && source venv_dtm/bin/activate
pip install -r baselines/requirements-dtm.txt --extra-index-url https://download.pytorch.org/whl/cu124
```

Notes: `setuptools<81` is required in the d1 stack (wandb 0.15.3 imports `pkg_resources`); TRL is pinned to the git
commit `0f88c179` that d1/SPG/wd1/DMPO ship with; the DTM stack pins `antlr4-python3-runtime==4.9.3` (hydra-core) while the
PACT stack uses 4.11.0 — reward parity across the two was tested (`common/tests/parity_prompts_rewards.py --mode dtm`).
No stack installs bitsandbytes: every repo's hard-coded 4-bit loading was removed (bf16 for all methods, D2).

## Data

The baselines train on exactly the rows PACT trained on. Materialize them once, **in the PACT environment** (it uses
`pact/data.py`; the Sudoku CSV must have been fetched by `scripts/download_data.py`):

```bash
for t in gsm8k math countdown sudoku; do python baselines/common/materialize_data.py --task $t; done   # -> $BASELINE_DATA_DIR
# DTM MATH only: PACT's MATH rows minus the 39 prompts longer than 768 tokens (D1b-MATH768), DTM stack:
python baselines/dtm/tools/materialize_math_dtm768.py
```

`BASELINE_DATA_DIR` defaults to `<release>/data/baseline_data`. Each run re-checks the sha256 of its rows. The script
prints whether the rows match the ones our runs used (gsm8k `14189c91…`, math `97842ba3…`, countdown `e59dbfad…`, sudoku
`b6d7cfb1…`, 7,473 / 7,496 / 9,949 / 20,000 rows); a mismatch means a Hub dataset changed.

The model must be the pinned snapshot in the Hugging Face cache (`python scripts/download_model.py`); `common/model_load.py`
refuses any other commit or a changed `modeling_llada.py`.

## Training

Activate the method's stack, then (one command per method × task; `TASK` ∈ `gsm8k math countdown sudoku`):

```bash
bash baselines/run_baseline.sh METHOD=d1   TASK=gsm8k      # 8 GPUs
bash baselines/run_baseline.sh METHOD=wd1  TASK=gsm8k      # 4 GPUs (wd1's official layout)
bash baselines/run_baseline.sh METHOD=spg  TASK=gsm8k
bash baselines/run_baseline.sh METHOD=dmpo TASK=gsm8k
bash baselines/run_baseline.sh METHOD=mapg TASK=gsm8k
bash baselines/run_baseline.sh METHOD=rspo TASK=gsm8k
bash baselines/run_baseline.sh METHOD=dam  TASK=gsm8k
bash baselines/run_baseline.sh METHOD=dtm  TASK=gsm8k      # DTM stack
```

(and the same with `TASK=math`, `TASK=countdown`, `TASK=sudoku`). Options: `OUTPUT_DIR=` (default
`outputs/baselines/<method>-<task>`), `SMOKE=1` (2 rollout rounds, output `<run>-smoke`), multi-node
`NNODES=2 NPROC_PER_NODE=4 MASTER_ADDR=<host> MASTER_PORT=<port> MACHINE_RANK=<0|1>` (run once per node; our runs used
2 nodes × 4 H100, the official layouts are 1 node × 8). The launcher refuses any process count other than the official one.

Re-running the same command resumes: the d1 family from the newest complete, round-aligned `checkpoint-<step>` (RoundGuard
marker, trainer state, adapter, DeepSpeed state), DTM from `ckpts/RESUME.json`. Under a Slurm time limit the trainers save
and stop cleanly before the limit (`common/callbacks_hf.py` RoundAlignedDeadline, `dtm/repro/dtm/resumable.py` DTMDeadline),
so a chain of short jobs reproduces one long run (prompt order across resumes is replayed by SamplerEpochReplay; tested).

What the launcher assembles (identical to our research launchers): `accelerate launch --config_file <ACCEL_CONFIG> <ENTRY>
OFFICIAL_ARGS --model_path <snapshot> --run_name <run> --output_dir <out> REPRO_ARGS` (DMPO: `--pretrained_model_path`);
DTM: `python -m torch.distributed.run ... -m dtm.train --config-path repro/configs --config-name <CONFIG_NAME> HYDRA_OVERRIDES
checkpoint_dir=... ++max_steps_cap=MAX_STEPS ckpt_freq=CKPT_FREQ`, then `dtm/tools/export_eval_ckpts.py` converts every
eval-cadence Lightning checkpoint to a `checkpoint-<global_step>/` PEFT directory (`common/ckpt_to_peft_dtm.py`).

## Evaluation

Every baseline checkpoint is a PEFT adapter directory and is scored by PACT's own evaluation (greedy, block 32,
steps = length/2, low-confidence remasking), at both lengths:

```bash
# PACT stack
bash scripts/eval_checkpoints.sh CKPT_DIR=outputs/baselines/spg-gsm8k TASK=gsm8k LEN=256
bash scripts/eval_checkpoints.sh CKPT_DIR=outputs/baselines/spg-gsm8k TASK=gsm8k LEN=512
python scripts/select_best.py <RESULTS_DIR>                       # best checkpoint (the protocol stated in the paper)
```

DTM: run `python baselines/dtm/tools/export_eval_ckpts.py --ckpts <out>/ckpts --out <out>` first if the launcher's export
step did not run (it does after every training call); Sudoku's last checkpoint is the final export at step 5,120. One
checkpoint every 25 rounds means `checkpoint-<25·μ·k>` for the d1 family and `checkpoint-<200·k>` for DTM.

## Caveats (read before putting a number in a table)

- **d1** here is the RL-only variant (`*_base.sbatch`); d1's published Table 1 cells are SFT + RL.
- **MAPG**'s shipped config differs from its paper (batch size, deterministic position choice); we run the shipped config.
  Countdown and Sudoku are our extension (MAPG ships GSM8K and MATH).
- **RSPO** and **DAM** have no official code; they are built from the papers on d1's code (`SPEC.md`, `RECIPE.md` give the
  source of every knob). RSPO rewards are rescaled to [0, 1] (factor 0.25 on every task); DAM uses L = 1 and one training
  state per GPU with K = 12 continuations.
- **DTM** runs with a 7,200-step cap (a truncated annealing schedule on GSM8K/MATH/Countdown; Sudoku completes its official
  schedule at 5,120); GSM8K and MATH are our extension; DTM's MATH drops the 39 prompts longer than 768 tokens.
- **Rewards**: PACT's reward components multiplied by a per-task constant so the maximum equals the official code's maximum
  (`common/tasklayer.py` `reward_factor`; d1 family GSM8K ×1, MATH ×3/4, Countdown ×1/4, Sudoku ×1/4; DTM Countdown ×1/4,
  Sudoku ×1/2). Sudoku is PACT's 3-shot prompt for every method.
- Every deviation from upstream is listed in `<method>/DEVIATIONS.md`; seed 333 everywhere (upstream default 42).

## What was removed relative to the research tree

- `<method>/upstream/` copies (recreate with `bash baselines/tools/fetch_upstream.sh`; `bash baselines/tools/check_patches.sh`
  rebuilds every `repro/` from the pinned commit + `repro.patch` and compares — all 8 match).
- Large assets that no code path we run opens: `*/repro/media/` (figures), `d1|rspo|dam/repro/eval/eval_baselines/*_generations.json`
  (d1's released generations), `*/repro/dataset/4x4_sudoku_unique_puzzles.csv` (33 MB, d1-family), `spg/repro/dataset/train_sudoku_split_new.csv`
  and `dtm/repro/data/train_sudoku_split_new.csv` (23 MB; DTM's Sudoku loader is unreachable, rows come from the task layer),
  `dmpo/repro/assets/plot.png`, `dtm/repro/scripts/results.png`. The upstream loaders that would open the CSVs are kept but
  are bypassed by `[BASELINE-REPRO] D1-TASKLAYER`.
- Cluster launch layer (`common/launch/`, per-cluster submitters, run locks, cross-account racing, watchers), venv build and
  activate scripts (replaced by the requirements files), per-method `STATUS.md` (run logs), `common/tasklayer_fir/` (a frozen
  copy of the task layer, now `pact/` itself), and tests of the removed launchers (`common/tests/test_run_lock.sh`,
  `dtm/tests/test_launcher_recovery.sh`, `dtm/tests/test_resume_gate.py`).
- `dam/repro.patch` was regenerated (`diff -ruN d1/upstream dam/repro`): the research copy predated fix D13 (`dam/DEVIATIONS.md`),
  which is in the code that ran.
- Upstream files keep their authors' original paths and e-mails (e.g. `wd1/repro/run/*.sh`, `dmpo/repro/DMPO/loop_updated.sh`);
  they are upstream content, unused by our launcher.

## Tests (CPU)

Run in the d1 stack unless noted; `PACT_WORK_DIR` (default `<release>/data`) holds scratch outputs and fixtures.

| test | needs |
|---|---|
| `common/tests/test_sampler_epochs_hf.py`, `test_sampler_replay.py`, `d1/tests/test_sampler_epochs_d1.py`, `mapg/tests/test_mapg_sampler_epochs.py` | nothing |
| `common/tests/test_spg_eubo_logspace.py`, `mapg/tests/test_mapg_tiny.py`, `d1/tests/check_grad_sync.py` (via `run_toy_tests.sh`) | `tools/fetch_upstream.sh` |
| `dam/tests/run_all_cpu_tests.sh`, `rspo/tests/run_all_cpu_tests.sh`, `d1|dam|rspo/tests/run_toy_tests.sh` | the model snapshot (tiny model built from its `modeling_llada.py`) |
| `*/tests/dryrun_resolve_*.py`, `common/tests/dryrun_resolve.py`, `dtm/tests/dryrun_budget_dtm.py`, `mapg/tests/test_mapg_{dryrun,rounds,promptlen}.py` | materialized rows + snapshot |
| `dtm/tests/test_buffer_covers_batch.py`, `test_export_ckpts.py`, `cpu_e2e_resume.py` | DTM stack (+ upstream for `cpu_e2e_resume.py`) |
| `*/tests/parity_*.py`, `mapg/tests/test_mapg_parity.py` | PACT eval outputs as fixtures (`$PACT_WORK_DIR/results`), run in both stacks |

CPU toy tests compare a resumed run with an uninterrupted one bit for bit. With several OpenMP threads, CPU reductions are not
deterministic: DAM's Countdown toy run misses 3 bit-identity checks by ~1e-10 at `OMP_NUM_THREADS=8` (two uninterrupted
runs differ by the same amount) and passes with `TOY_OMP=1 bash dam/tests/run_toy_tests.sh TASK=countdown`. RSPO's Sudoku
toy run is skipped by `run_all_cpu_tests.sh` (too large for a login node).

## Verification allowlist (baselines)

`tools/source_map_baselines.json` maps every shipped file to its research source (regenerate with
`python baselines/tools/build_source_map.py --source-root <research repo>`); `tools/verify_against_source.py` checks it.
393 files are identical or differ in comments only (all of `repro/` except two comment edits, which are mirrored in `repro.patch`). `bash baselines/tools/check_configs.sh <research repo>`
additionally sources every released and research `configs/<task>.sh` and confirms that all 32 define the same run
(ENTRY, ACCEL_CONFIG, OFFICIAL_GPUS, μ, ROUNDS, ACT_CKPT, OFFICIAL_ARGS, REPRO_ARGS, DTM's Hydra overrides and step counts).

| id | files | justification |
|---|---|---|
| B1 | tests, `common/tasklayer.py`, `common/materialize_data.py`, `dtm/tools/materialize_math_dtm768.py`, test shell scripts | path / env defaults: `$SCRATCH/lfpo/...`, `/scratch/<user>`, `$HOME/lfpo` replaced by `BASELINE_DATA_DIR`, `PACT_WORK_DIR`, script-relative paths; an optional real-checkpoint path becomes the env var `SPG_GSM8K_CKPT` |
| B2 | `common/tasklayer.py`, `common/materialize_data.py`, parity tests | the task layer is read from the released `pact/` (byte-identical data/eval/generate code, the same rewards.py) instead of the frozen copy `common/tasklayer_fir/agrpo`; PACT configs are found as `configs/pact/<task>.yaml` instead of `train9_dofb-*.yaml` (only `dataset`, `seed`, `shuffle_dataset` are read, unchanged) |
| B3 | `common/model_load.py`, `common/materialize_data.py` | `snapshot_download(..., revision=<pinned commit>, local_files_only=True)`: resolves the same snapshot directory when the cache was populated by a revision-pinned download (no `refs/main`); the commit check that follows is unchanged |
| B4 | docstrings and comments in tests/tools/configs | text only (cluster names, job ids, launcher names) |
| B5 | `*/configs/*.sh`, dry-run tests | launch-only lines: the probe-verdict gate (`PROBE_VERDICT`, `case "${SMOKE...`), cluster geometry (`NODES`, `GPUS_PER_NODE`; now `NNODES`/`NPROC_PER_NODE` of the launcher), `N_CHUNKS`, `VENV_ACTIVATE` → `STACK`, DTM's Hydra `nodes=2 devices=4` → the launcher's geometry (world_size 8 unchanged). `check_configs.sh` proves the run definition is unchanged. The dry-run tests that read `NODES` now take the process count as `OFFICIAL_GPUS` (what the launcher enforces) |
| B6 | `common/materialize_data.py` | adds a printed check against the sha256 of the rows our runs used; the meta file no longer hashes the research config file name |
| B7 | test shell scripts, `mapg/tests/test_mapg_tiny.py` | tests no longer `source` the research cluster's venv activation scripts; the caller activates the stack (`PACT_ENV_ACTIVATE` for the PACT-stack sub-step of test_mapg_tiny) |
| B8 | `dtm/repro.patch`, `mapg/repro.patch` | the two comment edits made in `dtm/repro/configs/{gsm8k,math}_ext.yaml` and `mapg/repro/mapg_train.py` mirrored in the patch so `repro == upstream + patch` stays exact |
| B9 | `dtm/tests/test_buffer_covers_batch.py` | its `rt` case parsed `TEST_OVR` out of the research GPU resume-test script, which is not shipped; the same 7 overrides are now a literal list |
| — | `dam/repro.patch` (mode launch) | regenerated, see above |
