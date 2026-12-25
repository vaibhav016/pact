# RSPO — implementation spec from the paper (no public code)

**Paper.** Yu, Xu, Jiang, Zhang, Zou, *Relative Score Policy Optimization for Diffusion Language Models*,
arXiv:2605.10218 **v1 (11 May 2026), the only version** (checked 2026-10-08 on arxiv.org/abs). Also listed at ICML 2026
(icml.cc/virtual/2026/70411, 70412). Local copy `Dofb_Paper/related_work/RSPO_relative_score_PO_2605.10218.pdf`
(= v1; text dump `related_work/rspo.txt`). bib key `yu2026relative`.

**Code release check (2026-10-08): none found.** The arXiv abstract page and comments carry no code link; the PDF has
no repository URL (its only GitHub URLs are TinyZero and TRL); a GitHub repository search for "relative score policy
optimization" and "RSPO diffusion" returns nothing related; web search finds only arXiv / alphaXiv / ICML listings.
Re-check before implementation starts.

Page numbers below are the PDF's printed page numbers (p. 1 = first page).

---

## 1. The algorithm

### 1.1 Motivation and target (§3.1, p. 4)

KL-regularised optimum (unnumbered display, p. 4):
$$\pi^\star(y\mid q)=Z(q)^{-1}\,\pi_{\rm ref}(y\mid q)\exp\big(r(y,q)/\beta\big),\qquad
\Delta^\star(y,q):=r(y,q)/\beta-\log Z(q).$$
Centering within a group of $G$ completions removes $Z(q)$:
$$\Delta^\star_i-\bar\Delta^\star=\tfrac1\beta\,(r_i-\bar r).\tag{3.1}$$
In practice $1/\beta$ and any group-shared reward scale are absorbed into a zero-sum group-relative advantage
$\tilde A_i$, $\sum_{i=1}^G\tilde A_i=0$ (p. 4 + footnote 1). A fixed feedback coefficient $\lambda>0$ sets the target
$\tau_i:=\tilde A_i/\lambda$ for the centered relative score.

### 1.2 Relative score (Eq. 3.2, p. 4; App. B.1, Eq. B.1, p. 15)

$$\delta_i(\theta)=\frac{E^\theta_i-E^{\rm ref}_i}{L_c}.\tag{3.2}$$
ELBO estimator with $K$ mask samples per completion (Eq. B.1):
$$\hat E_\theta(o_i;q)=\frac1K\sum_{k=1}^K\frac{L_c}{|M_{i,k}\cap o_i|}\sum_{t\in M_{i,k}\cap o_i}
\log p_\theta\big(x_t\mid x_{\setminus M_{i,k}},q,M_{i,k}\big).\tag{B.1}$$
"Masks with no completion token are resampled or omitted." The **same mask set** $M_{i,k}$ (and the same mask *time*,
App. F p. 21) is used for $\theta$ and for the reference. Hence
$$\delta_i=\frac1K\sum_{k}\frac{1}{|M_{i,k}\cap o_i|}\sum_{t\in M_{i,k}\cap o_i}
\big[\log p_\theta(x_t\mid\cdot)-\log p_{\rm ref}(x_t\mid\cdot)\big],$$
a per-token mean log-ratio over masked completion tokens, averaged over $K$ masks. **Remark 3.1 (sign):** $\delta$
must increase with completion likelihood; if cross-entropies are stored, reverse the difference.

Note: this is **not** the $w(t)=1/t$-weighted ELBO of §2 (p. 3); B.1 uses the per-masked-token mean $\times L_c$.
Implement B.1 (the appendix is the one tied to "the implementation").

Centering (p. 4, §3.1 end; Algorithm 1 line 6): $\bar\delta_B=N^{-1}\sum_{j\in B}\delta_j$,
$\hat\delta_i=\delta_i-\mathrm{sg}(\bar\delta_B)$, $B$ = **the loss micro-batch**, $N=|B|$.
(The text writes "for a group $B$ of size $G$, define $\bar\delta_B=N^{-1}\sum$" — $G$ and $N$ are used for the same set.)

### 1.3 Objective (Eq. 3.3, p. 5)

Weight $w_i=\tilde A_i-\lambda\,\mathrm{sg}(\hat\delta_i)$ and
$$\ell_{\rm RSPO}(\theta;B)=-\frac1N\sum_{i\in B}w_i\,\hat\delta_i(\theta).\tag{3.3}$$
Comparison surrogate $\ell_{\rm AW}(\theta;B)=-N^{-1}\sum_i\tilde A_i\hat\delta_i(\theta)$ (p. 5).

Gradient (Prop. 4.1, Eq. 4.1, p. 6):
$\nabla_\theta\ell_{\rm RSPO}=-\frac1N\sum_i(\tilde A_i-\lambda\hat\delta_i)\nabla_\theta\delta_i(\theta)$.
Lemma 1 (p. 6): $\sum_i\hat\delta_i=0$; $\sum_i w_i=\sum_i\tilde A_i$ (=0 if $B$ is a union of complete groups).
Corollary 4.1: if $\delta\equiv0$ on $B$, $\nabla\ell_{\rm RSPO}=\nabla\ell_{\rm AW}$.
Prop. 4.2 (Eq. 4.2): fixed point $\hat\delta_i=\tilde A_i/\lambda$ (requires $\sum\tilde A=0$).
Matched quadratic (Eq. 4.3): $\ell_{{\rm quad},\lambda}=-\langle\tilde A,\hat\delta\rangle_B+\frac\lambda2\|\hat\delta\|_B^2$;
Theorem 1 (Eq. 4.4): $\nabla\ell_{\rm RSPO}=\nabla\ell_{{\rm quad},\lambda}$ (first order only).
App. D.1 (Eq. D.1, D.2, p. 17): $\ell_{\rm RSPO}=-\langle\tilde A,\hat\delta\rangle_B+\lambda\langle{\rm sg}(\hat\delta),\hat\delta\rangle_B$;
its forward value carries $\lambda\|\hat\delta\|^2$ but the gradient is that of $\frac\lambda2\|\hat\delta\|^2$
(**removing the sg without halving $\lambda$ doubles the penalty gradient** — a likely implementation bug to test for).

### 1.4 Advantage, normaliser, clipping, KL, reference, old policy

| item | paper | ref |
|---|---|---|
| advantage | $\tilde A_i=(r_i-\bar r)/s_q$, **main runs $s_q=1$** (unscaled); ablation $s_q=\sigma_r+10^{-4}$ ("training framework's standard convention" for the std) | App. F p. 21; Table 3 p. 15 |
| zero-std groups | **kept**; zero-std ratio logged only | App. F p. 22 |
| clipping / importance ratio | **none** (no old policy appears anywhere; the objective is current vs reference) | Eq. 3.3, Alg. 1 |
| KL penalty | none beyond the reference inside $\delta$ | §3.3 p. 5 |
| reference | **fixed** throughout ("reference-model EMA updates ... not used"); = base model | §3.3 p. 5; App. F |
| $\lambda$ | fixed, **0.01** in all main runs; adaptive $\lambda$ not used | §5.1 p. 7; App. F |
| diagnostic | $\mathrm{Var}_B(\delta)$ logged (Alg. 1 line 8), batch-mean offset (Table 2) | p. 9, 16 |
| gradient clipping | 0.2 | App. G p. 22 |

### 1.5 Sampler (rollouts and eval) and masking

* Rollouts and eval: LLaDA semi-AR **low-confidence** decoding, blocks of 32, `steps = gen_length/2`, 2 tokens per step,
  confidence = probability of the sampled token, within the current block (§5.1 p. 7–8; App. G p. 23) — this is d1's
  `generate` verbatim.
* Rollout gen length **256** all tasks; rollout temperature **0.9** (GSM8K, MATH, Countdown), **0.3** Sudoku (§5.1 p. 8;
  App. G p. 23). Eval temperature 0.
* Training-side masking: $K=2$ MC mask sets per completion (App. G p. 22), shared between $\theta$ and ref
  (B.1, App. F). The mask-time distribution, prompt masking and post-EOS handling are **not stated** (OPEN R2–R4).

### 1.6 Inner updates $\mu$

Algorithm 1 (p. 16) samples fresh completions **every** training step ("for each training step do: sample prompts and
generate ... descend"); no inner-iteration count, no ratio and no clipping appear, so there is no machinery for reuse.
**$\mu=1$** (OPEN R1 records this as an inference, not a printed number).

### 1.7 Algorithm box (App. B.2, Algorithm 1, p. 16), verbatim structure

```
Require: current dLLM pi_theta, fixed reference pi_ref, reward R, group size G, ELBO samples K, lambda > 0
1: for each training step do
2:   Sample prompts and generate G completions {o_i} per prompt from pi_theta
3:   Compute rewards r_i = R(q, o_i) and group-relative advantages within each prompt group
4:   Optionally normalize the advantages within the group to obtain A~_i
5:   Estimate E^_theta(o_i;q) and E^_ref(o_i;q) with the shared masks in Eq. (B.1)
6:   Form delta_i = (E^_theta - E^_ref)/L_c and center within the loss micro-batch: delta^_i = delta_i - sg(mean_B delta)
7:   Set w_i = A~_i - lambda sg(delta^_i) and descend l_RSPO = -N^-1 sum_i w_i delta^_i
8:   Record Var_B(delta) as a stability diagnostic
9: end for
```

---

## 2. Hyperparameters per task

Codebase: "All reinforcement learning training is implemented with the TRL library" (App. G p. 22); protocol "follow
d1 [Zhao et al.] and wd1 [Tang et al.]" for train/test splits, reward functions, evaluation (§5.1 p. 7) — except
Sudoku (own split by solution). Generation setup "the same as d1" (§5.1 p. 7). The paper does not name a code base
beyond TRL; the shared d1/wd1 protocol and the d1 sampler make the d1 TRL stack the natural host (OPEN R10).

| knob | GSM8K | MATH500 | Countdown | Sudoku | source |
|---|---|---|---|---|---|
| base model | LLaDA-8B-Instruct | = | = | = | §5.1 p. 7 |
| GPUs | 8 × H100-80G | = | = | = | App. G p. 22 |
| LR / schedule | 3e-6 **constant** | = | = | = | App. G p. 22 ("unless otherwise specified") |
| warmup | not stated (schedule "constant") | = | = | = | OPEN R6 |
| optimizer | AdamW β1 0.9, β2 0.99, wd **0.01** | = | = | = | App. G p. 22 (d1 uses wd 0.1) |
| grad clip | 0.2 | = | = | = | App. G |
| group size G | 6 | **16** | 6 | 6 | App. G p. 22 |
| total batch (completions / optimizer step) | 96 (16 prompts) | **256** (16 prompts) | 96 | 96 | App. G p. 22 |
| per-device batch × accumulation | not stated; 96/8 = 12 → d1's 6 × 2 | not stated; 256/8 = 32 | 6 × 2 | 6 × 2 | OPEN R5 |
| steps | "up to 1.5k" | "up to 1.5k" | "up to 2k" | "up to 2k" | App. G p. 23 ("until the reward curve stabilizes") |
| gen length / block / steps (rollout) | 256 / 32 / 128 | = | = | = | §5.1, App. G |
| rollout temperature | 0.9 | 0.9 | 0.9 | **0.3** | App. G p. 23 |
| K (ELBO masks) | 2 | 2 | 2 | 2 | App. G p. 22 |
| λ | 0.01 | = | = | = | §5.1, App. F |
| advantage scale | s_q = 1 | = | = | = | App. F |
| LoRA | r 128, α 64 | = | = | = | §5.1 p. 7; App. G |
| LoRA dropout / targets | not stated | | | | OPEN R7 (d1: 0.05; q,k,v,o,up,down,gate → effective q,k,v,up on LLaDA) |
| quantization | not stated | | | | OPEN R8 (d1: 4-bit NF4; ours bf16 by user decision) |
| prompting | zero-shot, train and eval (incl. Sudoku) | = | = | = | §5.1 p. 7; App. G p. 23 |
| reward functions | d1's (follow prior work) | d1's | d1's | d1's verifier; App. G: "correct only if it satisfies constraints and consistent with the puzzle" | §5.1 p. 7; App. G p. 23; OPEN R9 |
| data split | d1 | d1 | d1 | **own split by solution** ("Sudoku_new [Wang et al. 2025a]" = SPG's in §5.3) | §5.1 p. 7, §5.3 p. 9 |
| checkpoint selection | every 100 steps; best avg over gen length 256 & 512 | = | = | = | §5.1 p. 8; App. G p. 23 |

d1-official values the paper does not override and that a d1-hosted implementation would inherit (from
`d1/upstream/diffu-grpo/slurm_scripts/train.yaml`): `max_prompt_length 200`, `p_mask_prompt 0.15` (only used by d1's
own `forward_process`), `remasking low_confidence`, `generation_batch_size 6`, `num_train_epochs 10`, `seed 42`,
`beta 0.04`, `epsilon 0.5`, `num_iterations 12/12/8/8`, `sync_ref_model True / 64`. The RSPO-specific settings above
**replace** `learning_rate`(=), `weight_decay`, `lr_scheduler_type`, `beta`(→0), `num_iterations`(→1); `epsilon`,
`sync_ref_model`, `p_mask_prompt` become inert.

**Reward scale — USER 2026-10-09:** every task's reward is normalised to **[0, 1]**: factor = 1 / PACT_MAX = 0.25 on all
four tasks (GSM8K/MATH max 1.0, Countdown [−0.125, 1.0], Sudoku 1.0), registered as reward family `rspo` by
`repro/diffu-grpo/rspo_tasklayer.py` (common/tasklayer.py unchanged). Reason (audit R U1): the paper's Fig. 2/4 plot
training rewards on ≤ 1 axes (GSM8K 0.65–1.0, MATH 0.1–0.7), so λ = 0.01 is set against a [0, 1] reward, not d1's summed
4.0 / 3.0. (Superseded: d1-family factors ×1 / ×0.75 / ×0.25 / ×0.25.) With $s_q=1$ the advantage is in these units,
so the target $\tilde A/\lambda$ is ±O(10–50) nats/token at typical group spreads.

---

## 3. Mapping onto the d1 TRL stack

Host: subclass `DiffuGRPOTrainer` (`d1/upstream/diffu-grpo/diffu_grpo_trainer.py`) as `RSPOTrainer`.

| d1 method | RSPO | change |
|---|---|---|
| `__init__` (l. 48) | inherit | config adds `rspo_lambda`, `rspo_K`, `rspo_adv_scale` (`none`/`std`), `rspo_mask_mode` |
| `generate` (l. 151) | **inherit verbatim** (d1 sampler = RSPO rollout sampler) | none |
| `add_gumbel_noise`, `get_logits`, `get_num_transfer_tokens` | inherit | none |
| `forward_process` (l. 242) | **override** — d1 masks *all* completion tokens + prompt w.p. 0.15 (one-step mean field); RSPO needs a random mask time | new mask sampler, local `torch.Generator` (OPEN R11) |
| `_get_per_token_logps` (l. 306) | reuse its shape contract: pass the K masks as K "iterations" with K seeds (`input_ids.expand(K, ...)`, `mask_seeds` length K); returns per-token logps `[K, B, L]` | relies on the overridden `forward_process`; returns also the mask so the per-seq mean uses only masked completion tokens |
| `_prepare_inputs` (l. 364) | inherit; with `num_iterations=1` every step generates | none |
| `_generate_and_score_completions` (l. 380) | inherit generation, reward, **advantage = r − group mean (already d1's, no std: = RSPO's s_q=1)**, zero-std logging; **drop** old/ref per-token logps (d1 path breaks at μ=1, β≠0 anyway — `prompt_completion_ids_expanded` undefined); add `rspo_mask_seeds` (K per step) | small override |
| `compute_loss` (l. 83) | **override**: (1) θ logps with grad on K masks; (2) ref logps under `self.accelerator.unwrap_model(self.model).disable_adapter()` + `torch.no_grad()` on the *same* seeds; (3) δ_i = mean_k mean_{masked completion} (lp_θ − lp_ref); (4) δ̂ = δ − mean_B(δ).detach(); (5) w = A − λ δ̂.detach(); (6) loss = −mean(w δ̂); (7) log Var_B(δ), mean|offset|, mean w, frac(w·A<0) | new |

Ref under `disable_adapter` is the pattern d1 already uses (l. 479) and wd1's `rev_grpo_ref_pol_trainer.py:238`.

Existing machinery to reuse:
* **SPG** `spg/upstream/spg/spg_trainer.py`: `forward_process(forward_type="random", num_t, min_t, max_t, completion_mask)`
  (l. 238–310) samples `num_t` masks per sequence with a uniform masked-count in [1, L_c] over completion tokens, always
  masks post-EOS tokens; `_get_per_seq_logps` (l. 433–560) returns exactly the **per-masked-token mean over completion
  tokens** (`(lp·completion·perturb).sum / (completion·perturb).sum`) averaged over `num_t` — i.e. B.1's
  $\hat E/L_c$ for one model. RSPO's δ = SPG per-seq logps(θ) − SPG per-seq logps(ref) with the same seeds,
  `logp_estimation='elbo'`. This is the closest existing piece.
* **wd1** `wd1/upstream/wd1/trainers/rev_grpo_trainer.py:282` `forward_process_completion`: t ~ U, `t_p=(1−1e−3)t+1e−3`,
  Bernoulli(t_p) on completion tokens only, no prompt masking — the LLaDA-style random-time mask.
* d1 `_get_per_token_logps` + `disable_adapter` for coupled ref logps with shared seeds.

Distributed note: with per-device 6 = G and TRL's `RepeatRandomSampler`, each device's micro-batch is one whole
prompt group (d1's own comment, l. 419), so "loss micro-batch" centering = group centering and Lemma 1's zero-sum
holds. This fails for MATH unless per-device = 16 (OPEN R5).

---

## 4. OPEN (unspecified / ambiguous / inconsistent), each with a proposed default

**Decision status (2026-10-08).** Items marked **USER 2026-10-08** were decided by the user; every other item is **DEFAULT (agent-recommended, not user-decided)** and is implemented as proposed — the user may override any of them.

| # | item | proposal | why |
|---|---|---|---|
| **R1** | inner updates μ | **USER 2026-10-08**: μ = 1 (max_steps = 900). (recommended was: **μ = 1**) | Alg. 1 samples every step; no ratio/clip/old policy exists to make reuse principled; the paper never mentions iterations. If the user prefers d1's μ (12/12/8/8), the loss still runs (target is vs ref, not old) — but it is not the paper's algorithm box |
| **R2** | mask-time distribution for B.1 | DEFAULT (agent-recommended, not user-decided): t ~ U(0,1), each completion token masked w.p. t (wd1 `forward_process_completion`, eps 1e-3); resample if no completion token masked | "same mask time and mask set" (App. F) implies a sampled time; LLaDA's standard forward; "resampled" is printed in B.1. Alternative: SPG `random` (uniform masked count) |
| **R3** | prompt masking | DEFAULT (agent-recommended, not user-decided): none (prompt fully visible) | B.1 sums over "$M\cap o_i$" and conditions on $q$; d1's `p_mask_prompt` belongs to d1's estimator |
| **R4** | which tokens are "completion tokens" / $L_c$; post-EOS tokens | DEFAULT (agent-recommended, not user-decided): $o_i$ = tokens up to and including the first EOS (d1 `completion_mask`); post-EOS positions always masked and excluded (SPG convention) | d1 defines the completion that way; B.1 normalises by completion length |
| **R5** | per-device batch × accumulation; MATH centering | **USER 2026-10-09**: per_device **== G** (asserted at start-up; audit P N4): 6 × 2 (GSM8K/Countdown/Sudoku), 16 × 2 (MATH); each micro-batch is exactly one prompt group, so no left padding enters the un-masked forward and micro-batch centering = group centering. Memory fallback = R19 (recommended was: 6×2 / 16×2 with a % G check; 8×4 + group gather as MATH fallback) | Lemma 1, footnote 1 |
| **R6** | warmup | DEFAULT (agent-recommended, not user-decided): `constant` (HF), no warmup | paper says "constant learning-rate schedule" (d1 uses constant_with_warmup, ratio 1e-4 — ~0 steps here anyway) |
| **R7** | LoRA dropout / targets | DEFAULT (agent-recommended, not user-decided): inherit d1: dropout 0.05, d1's target list (effective q,k,v,up on LLaDA) | unspecified; d1 protocol followed |
| **R8** | quantization | DEFAULT (agent-recommended, not user-decided): bf16 (user decision; d1 used 4-bit) | declared deviation |
| **R9** | Sudoku reward | DEFAULT (agent-recommended, not user-decided): PACT task layer × d1 factor (cell fraction family) | App. G's "correct only if satisfies constraints" is the eval criterion; train reward unstated → d1's cell fraction |
| **R10** | code base beyond TRL | DEFAULT (agent-recommended, not user-decided): d1's `DiffuGRPOTrainer` | protocol, sampler and TRL all point there; wd1 is also d1-derived |
| **R11** | RNG for masks | DEFAULT (agent-recommended, not user-decided): local `torch.Generator` seeded per step (no global `set_seed`) | d1's `forward_process` calls `set_seed(mask_seed)` with seeds in [0, 4096), which reseeds the global RNG used by the next rollout — a d1 quirk the paper does not inherit by name. If the user prefers maximal d1 fidelity, keep d1's `set_seed` |
| R12 | KL β | DEFAULT (agent-recommended, not user-decided): 0 | no KL term in Eq. 3.3 / Alg. 1 |
| R13 | λ units vs reward rescale | **USER 2026-10-09**: rewards normalised to [0, 1] on every task (factor 1/PACT_MAX), λ = 0.01 unchanged (recommended was: d1-family factors) | Fig. 2/4 axes ≤ 1 (audit R U1) |
| R14 | "$N^{-1}$" vs "$G$" in the center definition (p. 4) | DEFAULT (agent-recommended, not user-decided): N = |B| | typo-level inconsistency; Alg. 1 and Lemma 1 use N |
| R15 | δ uses $\hat E$ (B.1, per-masked-token) vs $\mathcal L_{\rm ELBO}$ with $w(t)=1/t$ (§2) | DEFAULT (agent-recommended, not user-decided): B.1 | appendix states it is "the score estimation used by RSPO" |
| R16 | dropout during ref forward | DEFAULT (agent-recommended, not user-decided): ref = adapter disabled → no LoRA dropout; θ forward with LoRA dropout 0.05 (d1) | consequence of PEFT. At initialisation δ ≡ 0 exactly (LoRA B = 0, so dropout acts on a zero branch); after the first update δ carries θ-side dropout noise that the reference does not, and λ·sg(δ̂) carries it into w (audit P N2). `lora_dropout 0` is a user option |
| R17 | Sudoku prompting | **USER 2026-10-08**: PACT 3-shot task layer. (recommended was: PACT task layer (3-shot prompts, PACT split) — **declared deviation**: paper is zero-shot with its own solution split) | user decision: PACT task layer |
| **R19** | memory fallback if a probe fails even with whole_layer | **USER 2026-10-09: PLAN ONLY, NOT ENABLED** — run the K = 2 mask sets one at a time with a backward each: forward values of δ (both masks, no grad) first to fix δ̄_B and w; then for k = 1..K, loss_k = −(1/N) Σ_i w_i (δ_ik − sg(δ̄_k))/K with its own backward (gradients add up to Eq. 3.3's; peak activations ÷ K). Needs a custom `training_step` (HF calls backward once) — not written | keeps the update identical, halves the grad-forward batch |
| R18 | checkpoint cadence/selection | DEFAULT (agent-recommended, not user-decided): 25 rounds; eval by PACT's chain | user decision; paper: every 100, best avg(256,512) |

Paper-internal inconsistencies found: (a) §3.1 center written $N^{-1}\sum_{j\in B}$ for "a group B of size G" (R14);
(b) §2's ELBO weight $w(t)=1/t$ vs B.1's $L_c/|M\cap o|$ (R15); (c) Table 1 reports two-decimal precision for RSPO and
one decimal for baselines (cosmetic); (d) App. G "up to 1.5k / 2k steps" vs Fig. 2 (2000) and Fig. 4 (≈800 MATH,
≈1200 GSM8K) — consistent with "up to".

---

## 5. 900 rollout rounds → max_steps

**USER 2026-10-08: μ = 1, max_steps = 900 (as below). Implemented; see BUDGET.md.**

One rollout round = one optimizer step (μ = 1): 16 prompts × G completions (GSM8K/Countdown/Sudoku 96, MATH 256),
generated as 2 accumulation micro-batches (d1's `_prepare_inputs` generates per micro-batch when
`global_step % μ == 0`). **max_steps = 900 · μ = 900**; save_steps = 25. 900 is inside the paper's "up to 1.5k / 2k".
Total rollouts: 86,400 (GSM8K, Countdown, Sudoku) and 230,400 (MATH). Rounds per epoch at 16 prompts/round:
GSM8K 7,473/16 = 467 → **900 rounds cross one epoch boundary** (needs `SamplerEpochReplay`, already in
`common/callbacks_hf.py`); MATH 7,496/16 = 468 (crosses); Countdown 9,949/16 = 621 (crosses); Sudoku 20,000/16 = 1,250
(does not). If R1 is answered μ = d1's, max_steps = 10800/10800/7200/7200.

---

## 6. Test plan (closed-form toys the implementation must reproduce)

All on CPU, float64 unless noted.

1. **δ estimator (B.1).** Tiny vocab, fixed logits tables for θ and ref, two hand-chosen masks. Check
   δ_i = mean_k mean_{t∈M_k∩o}(lp_θ − lp_ref) to 1e-12, and that $\hat E_\theta/L_c$ equals SPG's
   `_get_per_seq_logps(...,'elbo')` on the same masks.
2. **Coupling.** Tiny 2-layer LLaDA from the pinned `modeling_llada.py`, zero-initialised LoRA B, dropout 0:
   δ ≡ 0 exactly with shared masks; nonzero with independent masks (shows the coupling is wired).
3. **Centering (Lemma 1).** Σ δ̂ = 0 (1e-12); Σ w = Σ Ã; autograd ∇δ̂_i = ∇δ_i.
4. **Gradient (Prop. 4.1, Thm. 1).** Linear toy δ(θ) = Jθ + b, J ∈ R^{N×d}: autograd of Eq. 3.3 equals
   −N⁻¹Jᵀ(Ã − λδ̂) and equals autograd of Eq. 4.3 (1e-12); forward values differ by λ/2‖δ̂‖² (D.1).
   **Negative test:** removing `.detach()` from w doubles the λ-term gradient.
5. **Reference point (Cor. 4.1).** δ ≡ 0 ⇒ ∇ℓ_RSPO = ∇ℓ_AW; λ = 0 ⇒ ℓ_RSPO = ℓ_AW for any δ.
6. **Fixed point (Prop. 4.2).** Same toy with full-row-rank J and ΣÃ = 0: gradient descent converges to
   δ̂ = Ã/λ; at that point every w_i = 0.
7. **Sign (Remark 3.1).** Raising lp_θ of the highest-advantage completion lowers ℓ when its δ̂ < Ã/λ.
8. **Advantage.** Rewards per group → Ã = r − r̄ (s_q = 1) and (r − r̄)/(σ + 1e-4) (std variant, torch unbiased std,
   d1's convention) on a hand example; zero-std group gives Ã = 0 and is kept.
9. **Group integrity.** With per-device 6 = G and TRL's sampler over 8 ranks, every rank's micro-batch holds one
   prompt's 6 completions (dry-run sampler, no model); for MATH 16 × 2 likewise; for 8 × 4 the gathered group center
   equals the full-group mean.
10. **Round accounting.** `common/tests/dryrun_resolve.py`: 900 rounds, max_steps = 900, save every 25, epoch
    crossings at the rounds computed in §5.
11. **Distributed.** 2-process gloo: the averaged gradient equals the hand-averaged per-rank gradients of Eq. 3.3.
