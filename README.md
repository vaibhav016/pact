<div align="center">

# PACT

### Every Step Counts in RL for Diffusion Language Models

[Vaibhav Singh](https://vaibhav016.github.io/) · [Eugene Belilovsky](https://eugenium.github.io/)

Mila – Quebec AI Institute · Concordia University

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-2a63c7)](https://vaibhav016.github.io/pact/) [![arXiv](https://img.shields.io/badge/arXiv-2610.17266-b4462e)](https://arxiv.org/abs/2610.17266) [![Project page](https://img.shields.io/badge/Project-page-2f9a60)](https://vaibhav016.github.io/pact/) [![License: MIT](https://img.shields.io/badge/License-MIT-555555)](LICENSE)

<img src="assets/overview.png" width="900" alt="PACT samples a denoising path, learns a potential for each partial answer, and balances each step against the change in potential.">

</div>

**PACT** (Potential-Anchored Consistency of Transitions) trains a diffusion language model one denoising step at a time.

- **(a)** Sample a path from a fully masked answer to a finished one.
- **(b)** Learn a *potential* for each partial answer with a small head, anchored by the final reward.
- **(c)** Train each step so that its boost over the frozen base model matches the change in potential.

PACT needs no sequence-likelihood estimate and no importance-ratio clipping. The head is used only in training.

## Results on GSM8K

<table>
<tr>
<td valign="middle">

| Method | Best | Final |
|:--|:-:|:-:|
| LLaDA-8B-Instruct | 79.2 | – |
| wd1 | 84.4 | 82.5 |
| AGRPO | 85.1 | 83.5 |
| DMPO | 85.2 | 83.2 |
| **PACT** | **89.1** | **88.7** |

</td>
<td valign="middle">
<img src="assets/gsm8k_compute.png" width="430" alt="PACT reaches AGRPO's best GSM8K accuracy after 28.6 GPU-hours, against 53.4 for AGRPO.">
</td>
</tr>
</table>

Accuracy (%) with greedy decoding at length 256. All trained rows are our own runs with 900 rollout rounds. *Best* is the
highest test accuracy among checkpoints saved every 25 rounds, and *Final* is round 900. PACT reaches AGRPO's best accuracy
in about half the GPU-hours.

## Quick start

**1. Install** (Python 3.11, CUDA 12.x)

```bash
git clone https://github.com/vaibhav016/pact.git && cd pact
python3.11 -m venv venv && source venv/bin/activate
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

**2. Download the model and data**

```bash
python scripts/download_model.py
python scripts/download_data.py --only gsm_train gsm_test
```

**3. Train PACT on GSM8K** (16 GPUs: 4 nodes with 4 H100 80GB each)

```bash
# run on every node, with NODE_RANK=0, 1, 2, 3
bash scripts/train.sh METHOD=pact TASK=gsm8k \
    NNODES=4 NPROC_PER_NODE=4 NODE_RANK=0 MASTER_ADDR=<node-0-hostname>
```

On Slurm, edit the header of the example script and submit it once:

```bash
sbatch --account=<your-account> scripts/slurm_example.sbatch METHOD=pact TASK=gsm8k
```

**4. Evaluate every checkpoint** (8 GPUs)

```bash
bash scripts/eval_checkpoints.sh CKPT_DIR=outputs/pact-gsm8k TASK=gsm8k LEN=256
```

This prints the accuracy of each checkpoint and the best one. Expect about 89%.

## Training details

A full run takes a little over 10 hours (165 GPU-hours) and about 160 GB of disk. Checkpoints go to
`outputs/pact-gsm8k/checkpoint-<round>/`.

| To | Do this |
|:--|:--|
| Resume a run | Run the same command again |
| Test your setup | Add `OUTPUT_DIR=outputs/test` and end with `-- --max_steps 2` |
| Turn off Weights & Biases | End with `-- --report_to none` |
| Train without internet | Set `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1` after step 2 |
| Evaluate some checkpoints | Add `ONLY=775,900` |
| Evaluate the untuned model | Use `CKPT_DIR=none` |

> [!NOTE]
> Use 16 GPUs to reproduce the paper. Each GPU handles 8 rollouts, so fewer GPUs means a smaller batch and fewer optimizer
> steps per round.

<details>
<summary><b>Main hyperparameters</b></summary>
<br>

From [`configs/pact/gsm8k.yaml`](configs/pact/gsm8k.yaml). [docs/CODE.md](docs/CODE.md) maps the paper's equations to the code.

| Setting | Key | Value |
|:--|:--|:--|
| Rollouts per round | | 128 (16 prompts × 8) |
| Generation length / block / steps | `max_completion_length` / `block_length` / `sampling_steps` | 256 / 32 / 128 |
| Learning rate | `learning_rate` | 2e-5, cosine |
| LoRA rank / alpha / dropout | `lora_r` / `lora_alpha` / `lora_dropout` | 128 / 128 / 0.05 |
| Reward tilt β | `pact_beta` | 0.1 |
| Order temperature τ | `pact_tau_order` | 0.2 |
| Scored steps per rollout K | `pact_k` | 16 |
| Anchor weight | `pact_value_lambda` | 1.0 |

</details>

## Ablations

Add the arguments after `--`, and give each run its own `OUTPUT_DIR`:

```bash
bash scripts/train.sh METHOD=pact TASK=gsm8k OUTPUT_DIR=outputs/pact-noanchor \
    NNODES=4 NPROC_PER_NODE=4 NODE_RANK=0 MASTER_ADDR=<node-0-hostname> \
    -- --pact_value_lambda 0
```

| Variant | Arguments | Accuracy (%) |
|:--|:--|:-:|
| PACT, final checkpoint | | **88.7** |
| Path-level balance | `--pact_path_exact true` | 87.8 |
| No anchors | `--pact_value_lambda 0` | 81.3 |
| No residual | `--pact_residual_off true` | 3.9 |

<details>
<summary><b>Hyperparameter sweeps</b></summary>
<br>

| Setting | Arguments | Values (default in bold) |
|:--|:--|:--|
| Scored steps K | `--pact_k` | 8, **16**, 32, 64 |
| Reward tilt β | `--pact_beta` | 0.05, **0.1**, 0.2, 0.5 |
| Order temperature τ | `--pact_tau_order` | 0.05, **0.2**, 1, 5 |
| Trained order, shared confidences | `--pact_order_term true` | |
| Trained order, separate head | `--pact_order_term true --pact_order_head true` | |

</details>

## Baselines

| Method | Command for GSM8K | Environment |
|:--|:--|:--|
| AGRPO, TraFL | Step 3 with `METHOD=agrpo` or `METHOD=trafl` | same as PACT |
| d1, wd1, SPG, DMPO, MAPG, RSPO, DAM, DTM | `bash baselines/run_baseline.sh METHOD=wd1 TASK=gsm8k` | [separate setup](docs/BASELINES.md) |

All of them use the same data, prompts and rewards. Before running a method from the second row, prepare its data once in
the PACT environment with `python baselines/common/materialize_data.py --task gsm8k`. TraFL, RSPO and DAM are our
implementations from the papers. The others start from the authors' code.

## Repository

```
pact/        trainers, data, rewards, sampler, evaluation
configs/     one YAML file per method and task
scripts/     download, train, evaluate
baselines/   other methods, each with its upstream commit and our patch
docs/        code map and baseline setup
tests/       CPU tests (python -m pytest tests/ -q)
```

<details>
<summary><b>Other tasks</b></summary>
<br>

Configs for MATH500, Countdown and Sudoku are included but not documented here. In our own evaluation at length 256, the
MATH500 and Countdown configs reach 39.6 and 71.9, below the 44.4 and 79.9 reported in the paper, which come from other runs.

</details>

## Citation

```bibtex
@inproceedings{singh2027pact,
  title     = {Every Step Counts in {RL} for Diffusion Language Models},
  author    = {Singh, Vaibhav and Belilovsky, Eugene},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2610.17266}
}
```

## Acknowledgements

The trainer builds on [AGRPO](https://github.com/probablyabot/agrpo), [TRL](https://github.com/huggingface/trl) and
[Math-Verify](https://github.com/huggingface/Math-Verify). Released under the [MIT license](LICENSE). Each baseline keeps its
upstream license.
