# Verification: the released code is the code that produced the results

`tools/verify_against_source.py` compares every released file with the research-repository file it was packaged from.
It fails on any difference that is not one of these:

1. **the mechanical rename** `DOFB → PACT`, `Dofb → Pact`, `dofb → pact` (PACT's development name was DOFB);
2. **comments, blank lines and docstrings**. Each Python file is checked twice. The first check compares its token
   stream without comments, with every logical line tagged by its block depth, so moving a statement into or out of a
   block is a difference. The second compares `ast.dump` of both files with docstrings removed, and with the allowlisted
   statements removed from the side they belong to. Shell files are compared line by line without comment lines. YAML
   configs are compared as parsed key/value mappings;
3. **an allowlisted change** listed below.

```bash
python tools/verify_against_source.py --source-root /path/to/research/repo      # exit 0 = no unexplained difference
PACT_SOURCE_ROOT=/path/to/research/repo python -m pytest tests/test_release.py  # same check + dataclass defaults
```

Result at packaging time (2026-12-19):

```
summary: ALLOWLISTED 78, COMMENTS-ONLY 1, IDENTICAL 418, LAUNCH 30  |  files with unexplained differences: 0
```

`IDENTICAL` means the same code tokens after the rename. `LAUNCH` covers new files with no single source (launchers,
docs, `pact/legacy_keys.py`); these are listed, not compared. Two negative checks: changing one exponent in
`pact/pact_loss.py` (`** 2` → `** 3`) makes the script fail on that exact line, and so does moving a statement out of
its block (`tests/test_release.py::test_verifier_catches_a_statement_moved_out_of_its_block`).

What the tool does **not** check: the shell and YAML comparisons are text- or mapping-level only. Launch scripts and new
files (`LAUNCH`) are listed but not compared. Equality with the research repository says nothing about which run
produced which number.

**Why the rename is applied to the source and not inverted on the release.** The word "PACT" already appears in comments
of the research code. The inverse map pact→dofb is therefore ambiguous, while the forward map is not. Checking
"release == rename(source)" proves the same statement with no ambiguity.

**Hashed allowlist lines.** Allowlisted source lines that contain private details of the research environment (scratch
paths, account and cluster names) are stored in the maps as sha256 of the normalised line (`remove_sha256`). The proof
can be re-run by anyone with the research repository without those details being published
(`--redact` produces them).

**Scope of the proof.** It shows that the released files equal the research repository's files as of packaging. That
repository's trainer files are the versions that were synchronised from the training cluster and md5-verified on
2026-09-23. The configs of the Sudoku and MATH runs come from a frozen, sha256-verified copy of the cluster's task layer
taken on 2026-09-13. `pact/rewards.py` is that frozen copy: a later opt-in Countdown variant (`CD_NO_RHS_CREDIT`,
default off, used by no paper run) is not included. The trainer carries the default-off rebuttal ablation
flags `pact_path_exact` and `pact_residual_off` (and `pact_path_residual`), added after the paper's PACT runs.
`tests/test_pact_rebuttal.py` checks that with them off the trainer computes the same loss and metrics as the trainer
before they were added (a frozen copy in `tests/fixtures_rebuttal/`).

## Allowlist (PACT, AGRPO, TraFL: `tools/source_map_pact.json`)

| id | file(s) | change | justification |
|---|---|---|---|
| A1 | `pact/utils.py` | removed `import data_lfpo`, the two `rewards_lfpo` imports, and the `*_base5shot` / `*_base4shot` branches of `get_reward_functions` | Those modules serve the LLaDA-8B-*Base* lm-eval protocol of the earlier LFPO reproduction and need `lm_eval`. No released dataset alias reaches the removed branches. |
| A2 | `pact/train_pact.py`, `pact/train_trafl.py`, `pact/eval.py` | 3 added lines before argument parsing: `import sys`, `from legacy_keys import translate_argv`, `sys.argv = translate_argv(sys.argv)` | Lets research-era configs (`dofb_*` keys) load under the renamed keys. It does nothing for the shipped configs. |
| A3 | `pact/pact_trainer.py` | on resume, if `pact_head.pt` (`pact_ordhead.pt`) is absent, load `dofb_head.pt` (`dofb_ordhead.pt`): 2 added `if` statements | research checkpoints and the Hub adapters carry the research-era file name; this changes only which file is opened |
| A-CFG | `configs/{pact,agrpo,trafl}/*.yaml` | `run_name`, `output_dir` | Research run names and cluster scratch paths replaced by `<method>-<task>` and `outputs/<method>-<task>`. `scripts/train.sh` always passes `--output_dir`. Every other key and value is equal after the rename. |

Packaging decisions that are not code changes:

* `pact/round_callbacks.py`, `lfpo_generate.py`, `eval_lfpo.py`, `data_lfpo.py`, `rewards_lfpo.py`, the `agrpo_sc*`
  rebuttal trainers, and the probe/analysis scripts are not shipped, since no shipped module imports them.
  `lfpo_trainer.py`, `lfpo_config.py` and `lfpo_loss.py` are shipped unchanged, because PACT and TraFL subclass them.
* `pact/train_sudoku_split_new.csv` (23 MB) is not committed. `scripts/download_data.py` fetches it from SPG's pinned
  commit and checks its sha256, which matches the file used for training.
* Configs are emitted without their comments (which carried run history and cluster notes). Each has a one-line header.

## Allowlist (baselines: `tools/source_map_baselines.json`)

| id | files | justification |
|---|---|---|
| B1 | tests, `common/tasklayer.py`, `common/materialize_data.py`, `dtm/tools/materialize_math_dtm768.py`, test shell scripts | Path and env defaults: `$SCRATCH/...`, `/scratch/<user>` and `$HOME/...` are replaced by `BASELINE_DATA_DIR`, `PACT_WORK_DIR` and script-relative paths. An optional real-checkpoint path becomes the env var `SPG_GSM8K_CKPT`. |
| B2 | `common/tasklayer.py`, `common/materialize_data.py`, parity tests | The task layer is read from the released `pact/` (the same data/eval/generate code and the same rewards.py) instead of the frozen copy. PACT configs are found as `configs/pact/<task>.yaml`; only `dataset`, `seed` and `shuffle_dataset` are read from them, and these are unchanged. |
| B3 | `common/model_load.py`, `common/materialize_data.py` | `snapshot_download(..., revision=<pinned commit>, local_files_only=True)` resolves the same snapshot directory when the cache was filled by a revision-pinned download. The commit and `modeling_llada.py` checks that follow are unchanged. |
| B4 | docstrings and comments in tests, tools, configs and patches | Text only (cluster names, job ids, launcher names). |
| B5 | `*/configs/*.sh`, dry-run tests | Launch-only lines: the probe-verdict gate, cluster geometry (now `NNODES`/`NPROC_PER_NODE` of `run_baseline.sh`), `N_CHUNKS`, and `VENV_ACTIVATE` → `STACK`. DTM's Hydra `nodes`/`devices` now come from the launcher; world_size stays 8. `baselines/tools/check_configs.sh` sources every released and research config and confirms that all 32 define the same run. |
| B6 | `common/materialize_data.py` | Adds a printed check against the sha256 of the rows our runs used. The meta file no longer records the research config's file name. |
| B7 | test shell scripts, `mapg/tests/test_mapg_tiny.py` | Tests no longer source the research cluster's venv activation scripts; the caller activates the stack. |
| B8 | `dtm/repro.patch`, `mapg/repro.patch` | Two comment edits in `repro/` are mirrored in the patch, so `repro == upstream + patch` stays exact (`baselines/tools/check_patches.sh` rebuilds all 8 `repro/` trees from a fresh clone and compares). |
| B9 | `dtm/tests/test_buffer_covers_batch.py` | Its `rt` case parsed overrides out of a research GPU resume-test script that is not shipped; the same 7 overrides are now a literal list. |
| — | `dam/repro.patch` | Regenerated from `repro/`. The research copy of the patch predated fix D13 (`dam/DEVIATIONS.md`); `repro/` is the code that ran. |

The baseline allow ids are assigned by rules in `baselines/tools/build_source_map.py`. Every allowlisted non-test code
line was read once at packaging time.
