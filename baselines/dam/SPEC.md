# DAM — implementation spec from the paper (no public code)

**Paper.** So, Karrer, Fan, Chen, Liu, *Discrete Adjoint Matching*, ICLR 2026, arXiv:2602.07132 **v2 (14 Feb 2026)** —
latest version (v1 6 Feb 2026), checked 2026-10-08. Local copy
`Dofb_Paper/related_work/DAM_discrete_adjoint_matching_2602.07132.pdf` **is v2** (header "arXiv:2602.07132v2 [stat.ML]
14 Feb 2026"; text identical to a fresh download). bib key `so2026discrete`.

**Code release check (2026-10-08): none found.** arXiv page: no code link, comments "ICLR 2026" only; no repository
URL in the PDF (only d1's, App. C.2 footnote 4, as the base code); GitHub repository search "discrete adjoint
matching" = 0 results; web search finds only facebookresearch/adjoint_sampling (a different paper). Re-check
(facebookresearch org, Oswin So's GitHub) before implementation starts.

Page numbers are the PDF's printed page numbers.

---

## 1. The algorithm

### 1.1 Problem and optimum (§1, p. 1; App. A.1, p. 15)

$$\min_u\ \mathbb E[g(X_1)]+D_{\rm KL}(p^u(X)\,\|\,p^{\rm base}(X))\tag{1}$$
with the **memoryless** base, $p^\star(X)\propto p^{\rm base}(X)e^{-g(X_1)}$ (2). Fine-tuning: $g(x):=-r(x)$, so
$p^\star(X_1)\propto p^{\rm base}(X_1)e^{r(X_1)}$ — **KL coefficient 1, no β**: the reward's absolute scale is the tilt
strength (see §2 on reward factors). Time convention: $t=0$ fully masked, $t=1$ clean.

CTMC rate (4): $u_t(y,x)=\lim_{\Delta t\to0}[p(X_{t+\Delta t}=y\mid X_t=x)-\delta_x(y)]/\Delta t$; decomposition (31–32):
$u_t(y,x)=\lambda_t(x)Q_t(y\mid x)$.

Optimal rate (6), value function:
$$u^\star_t(y,x)=u^{\rm base}_t(y,x)\,e^{-V_t(y)+V_t(x)},\qquad V_t(x)=-\log\sum_z p^{\rm base}_{1|t}(z\mid x)e^{-g(z)}.\tag{6}$$

### 1.2 Discrete adjoint (§2.1, p. 3–5)

Dynkin (Lemma 2.1, Eq. 7). Theorem 2.2 (Eq. 8): for $y\neq x$
$$u^\star_t(y,x)=u^{\rm base}_t(y,x)\,\mathbb E_{p^\star(X\mid X_t=x)}\Big[\tilde a_1(y;X)+\int_t^1\sum_z u^{\rm base}_\tau(z,y)\tilde a_\tau(z;X)d\tau\Big],
\quad\tilde a_1(y;X)=e^{-g(y)+g(X_1)}.\tag{8}$$
Vector form (9). Bregman matching (10): $u^\star_t(y,x)=\arg\min_u\mathbb E_{p^\star(X|X_t=x)}D_\phi(u_t(y,x),u^{\rm base}_t(y,x)\tilde a_t(y;X))$.

Analytic adjoint (Prop. 2.3, Eq. 12): $\tilde a_t(y;X_1)=\sum_z p^{\rm base}_{1|t}(z\mid y)e^{-g(z)+g(X_1)}$.

**Importance-weighted adjoint (Prop. 2.4, Eq. 13) — the one used in all experiments** (p. 9, "we adopt (13) for all
remaining tasks"):
$$\hat a_t(y;Z,\{X_1^{(k)}\})=\frac{p^{\rm base}_{1|t}(Z\mid y)}{p^u_{1|t}(Z\mid y)}e^{-g(Z)}\cdot
\Big(\frac1K\sum_{k=1}^K\frac{p^{\rm base}_{1|t}(X_1^{(k)}\mid x)}{p^u_{1|t}(X_1^{(k)}\mid x)}e^{-g(X_1^{(k)})}\Big)^{-1},\tag{13}$$
$\{X_1^{(k)}\}\sim p^u_{1|t}(\cdot\mid x)$, $Z\sim p^u_{1|t}(\cdot\mid y)$; consistent as $K\to\infty$ (proof App. B,
Eqs. 79–81, p. 25–26: numerator = IS for $\mathbb E_{p^{\rm base}}[e^{-g}]$, denominator = self-normalised IS for
$e^{V_t(x)}=\mathbb E_{p^\star}[e^{g(X_1)}]$, Lemma A.7 Eq. 52).

CTMC probability ratios (App. A.2, Eq. 40–41, p. 17): for masked models with shared jump rate the RN derivative is
$$\log\frac{p^u(X)}{p^{\rm base}(X)}=\sum_{t:X_{t^-}\neq X_t}\log\frac{Q^u(X_t\mid X_{t^-})}{Q^{\rm base}(X_t\mid X_{t^-})}.\tag{41}$$

### 1.3 Matching function and sampling of $(y,x)$ (§2.2, p. 5–6)

Generalised KL (14): $D_{\rm gKL}(u,w)=\sum_{y\neq x}\big[u(y,x)-w(y,x)+w(y,x)\log\frac{w(y,x)}{u(y,x)}\big]$.
$x=X_t\sim p^{\rm base}_{t|0,1}(\cdot\mid X_0,X_1)$, $(X_0,X_1)\sim\mathcal B$ (replay buffer; reciprocal projection);
$y\sim p^{\bar u}_t(\cdot\mid x)$, debiased by $p^{\bar u}_t(y\mid x)^{-1}$. Final objective (11):
$$\mathcal L_{\rm DAM}(\theta)=\frac{1}{p^{\bar u}_t(Y\mid X_t)}\,D_{\rm gKL}\big(u^\theta_t(Y,X_t),(u^{\rm base}_t\hat a_t)(Y,X_t)\big)\tag{11}$$
(Algorithm 1 typesets the weight as "$p^{\bar u}(Y_1|X_t)\cdot$" — a typesetting slip; §2.2's text says the weight is the
**inverse** probability; OPEN D13.)

### 1.4 Masked-diffusion specialisation (Eq. 15–16, Prop. 2.5, p. 6; proof p. 26)

$u^{\rm base}_t(y,x)=\lambda^{\rm base}_t(x)Q^{\rm base}(y\mid x)$, $Q\in\mathcal Q_{\rm mask}$ (y unmasks exactly one
token). Prop. 2.5: $u^\star_t=\lambda^{\rm base}_tQ^\star$ with the same jump rate and a **time-invariant**
$Q^\star(y\mid x)=Q^{\rm base}(y\mid x)e^{-V(y)+V(x)}$, normalised by Eq. 85. So parametrise
$u^\theta_t=\lambda^{\rm base}_tQ^\theta$ and match $Q^\theta$ to $Q^{\rm base}\hat a$.

**Reduction used by the implementation (derived here, verified in test 4).** For an LLM, $Q^\theta(y\mid x)=
\frac{1}{|M(x)|}\pi_\theta(v\mid x)_n$ when $y$ writes token $v$ at masked position $n$ (any-order base). The position
factor cancels in (11): with $\rho=\pi_\theta(v\mid x)_n/\pi_{\bar u}(v\mid x)_n$ and
$c=\pi_{\rm base}(v\mid x)_n\,\hat a/\pi_{\bar u}(v\mid x)_n$,
$$\mathcal L_{\rm DAM}=\lambda^{\rm base}_t(x)\,\big[\rho-c+c\log c-c\log\rho\big],\qquad
\nabla_\theta\mathcal L_{\rm DAM}=\lambda^{\rm base}_t(x)\,(\rho-c)\,\nabla_\theta\log\pi_\theta(v\mid x)_n .$$
In log space, if $(Y,Z)$ come from trajectory $k$ and $\ell_j:=\log w_j+r(X_1^{(j)})$ with
$\log w_j=\sum_{\text{jumps of traj. }j}[\log\pi_{\rm base}-\log\pi_{\bar u}]$ (Eq. 41), then
$$c_k=\frac{\pi_{\rm base}(Y_k)}{\pi_{\bar u}(Y_k)}\hat a=K\cdot\mathrm{softmax}_j(\ell_j)_k ,$$
so at $\theta=\bar u$ the gradient is $\lambda^{\rm base}_t(1-K\,\mathrm{softmax}(\ell)_k)\nabla\log\pi_\theta(Y_k\mid X_t)$:
a self-normalised, reward-tilted importance weight against a constant baseline. This is what the code computes
(numerically stable; never exponentiates $r$ or path log-ratios directly).

### 1.5 Algorithm box (Algorithm 1, p. 5), verbatim structure

```
Require: non-differentiable terminal loss g(x), parametrized rate u^theta_t(y,x), base rate u^base_t(y,x)
 1: repeat
 2:   Sample from model {(X0^(i), X1^(i))} ~ p^ubar, ubar = stopgrad(u^theta)
 3:   Update replay buffer B <- B U {(X0^(i), X1^(i))}
 4:   for l in 1..L do
 5:     Sample t ~ U[0,1] and X_t ~ p^base_{t|0,1}(.|X0, X1), (X0, X1) ~ B
 6:     Sample K model trajectories {X^(k)} ~ p^ubar(.|X_t)
 7:     Set (Y, Z) as the first and last jumps of one of the trajectories X^(k)
 8:     Compute discrete adjoint a^_t(Y, X_t) = a^_t(Y; Z, {X1^(k)}) in (13)
 9:     Take a gradient step on L_DAM(theta) := p^ubar_t(Y|X_t)^{-1} * D_gKL(u^theta_t(Y,X_t), (u^base_t a^_t)(Y,X_t))   (11)
10:   end for
11: until converge
```

Old/reference policy: the base (pretrained) model is $p^{\rm base}$ (fixed); $\bar u$ = current model, detached
(rollouts and continuations); no clipping, no extra KL term, no advantage/group normalisation.

---

## 2. Hyperparameters per task (App. C.2, p. 31–33; §4.2, p. 9; Tables 1–2)

Code base: "For D1, we use their official implementation [github.com/dllm-reasoning/d1], which uses the TRL library.
**We build our DAM implementation on top of the same codebases.**" (App. C.2, p. 32). Setups "adopted" from D1 (§4.2 p. 9).

| knob | GSM8K | MATH500 | Countdown | Sudoku | source |
|---|---|---|---|---|---|
| base | LLaDA-8B-Instruct, no SFT | = | = | = | §4.2 p. 9 |
| GPUs | 8 × H100 | = | = | = | App. C.2 p. 32 |
| per-GPU batch × accum | 12 × 2 | = | = | = | App. C.2 p. 32 (d1: 6 × 2) — OPEN D3 |
| LR / schedule / warmup | 3e-6 / not stated / not stated | = | = | = | App. C.2 — OPEN D8 |
| optimizer | AdamW β1 0.9, β2 0.99, wd 0.1 | = | = | = | App. C.2 (= d1) |
| grad clip | 0.2 | = | = | = | App. C.2 |
| steps (gradient updates) | **3000** | **3500**? | **4000**? | not stated | App. C.2 p. 32: "3000, 3500, and 4000 steps ... on GSM8K and MATH500, respectively" (3 numbers, 2 tasks) — OPEN D5; Fig. 4 shows GSM8K ≈ 3000+, Countdown ≈ 4000 |
| K (adjoint samples) | 12 | 12 | 12 | 12 | App. C.2 p. 32 |
| L (inner steps per rollout batch), buffer size | not stated | | | | OPEN D2 |
| train gen length | 128 **and** 256 (separate models) | = | = | = | §4.2 p. 9; Tables 1–2 — App. C.2 says "trained ... with a sequence length of 128" (OPEN D6) |
| decoding (eval; "same as Zhao et al.") | N/2 steps, 2 tokens/step, blocks of 32, low confidence, semi-AR | = | = | = | App. C.2 p. 31 |
| rollout temperature | not stated (d1: 0.9; Sudoku 0.3) | | | | OPEN D9 |
| LoRA | r 128, α 64; dropout/targets not stated (d1: 0.05, d1 target list) | = | = | = | App. C.2 p. 32 |
| quantization | not stated (d1 code: 4-bit NF4) | | | | ours bf16 (user) |
| prompting | zero-shot (train and eval) | = | = | = | §4.2 p. 9 |
| reward r = r_correct + r_format | d1's 5 GSM8K components (xml 0.125/tag, soft 0.5, strict 0.5, int 0.5, correct 2.0) | d1's: format 1.0/0.75/0.5/0.25, correct 2.0 | d1's: 1.0 correct / 0.1 right numbers / 0 | d1's: fraction of (empty) cells correct | App. C.2 p. 32–33, Eq. 23 |
| data | openai/gsm8k train | ankner/math-500 train; eval MATH500 | Countdown-Tasks-3to4 train, 3 numbers; eval 256 synthetic | d1's 4×4 set, last 500 held out | App. C.2 p. 32–33 |
| eval | final checkpoint, zero-shot, lengths 128/256/512 | = | = | = | §4.2 p. 9 |

Official values inherited from d1's `train.yaml` where the paper is silent (proposed): `lr_scheduler_type
constant_with_warmup`, `warmup_ratio 0.0001`, `lora_dropout 0.05`, d1 LoRA target list, `num_generations 6`,
`max_completion_length 256`, `block_length 32`, `diffusion_steps 128`, `remasking low_confidence`, `temperature 0.9`
(Sudoku `0.3`), `num_iterations` 12 (GSM8K, MATH) / 8 (Countdown, Sudoku), `seed 42`→333. Inert under DAM:
`beta`, `epsilon`, `sync_ref_model`, `p_mask_prompt`, `random_masking`.

**Reward scale matters here**: $e^{-g}=e^{r}$ with KL weight 1, so the tilt depends on reward *differences* between
completions, i.e. on each component's scale, not only the total. Under `common/tasklayer.py` family **d1** factors
(GSM8K ×1 → max 4.0, MATH ×0.75 → 3.0, Countdown ×0.25 → [−0.125, 1.0], Sudoku ×0.25 → 1.0) only the **maximum** matches
d1's; the correctness/format split does not (corrected 2026-10-09, audit R U1). Gap correct − wrong-but-well-formatted:

| task | d1 / DAM | PACT × factor | effect on the tilt |
|---|---|---|---|
| GSM8K | 2.0 | 3.0 | e^{1.0} ≈ 2.7× stronger |
| MATH | 2.0 | 2.25 | ≈ 1.28× stronger |
| Countdown | 0.9 (1.0 vs 0.1) | 0.75 | ≈ 0.86× |
| Sudoku (per cell fraction) | 1.0 | 0.75 + a 0.25 format term d1 lacks | weaker |

Format headroom also shrinks (GSM8K format worth 2.0 in d1, 1.0 in PACT). Declared as a target-changing difference
(DEVIATIONS D1-TASKLAYER). A per-component rescale (correctness → d1's correctness max, format → d1's format max) would
reproduce the paper's tilt exactly — an option for the user, not implemented.

---

## 3. Mapping onto the d1 TRL stack

Subclass `DiffuGRPOTrainer` (`d1/upstream/diffu-grpo/diffu_grpo_trainer.py`) as `DAMTrainer`.

| d1 method | DAM | change |
|---|---|---|
| `__init__` | inherit | config: `dam_K` 12, `dam_inner` (=L), `dam_time_schedule` (linear), `dam_rate_weight` (on/off), `dam_cont_temperature`, `dam_first_jump` (`one_token`/`step`), `dam_use_all_k` |
| `generate` (l. 151) | inherit for line 2 (rollouts X1) | none |
| **new** `continue_from(model, x_t, ...)` | line 6: K continuations from a partially masked X_t, d1's block/low-confidence schedule restarted on the remaining masks; at every decode step one batched forward with adapter and one under `disable_adapter()` to record $\log\pi_{\bar u}$ and $\log\pi_{\rm base}$ of every written token; first step writes **one** token (OPEN D10); returns $X_1^{(k)}$, $Y_k$ (position, token), per-trajectory $\log w_k$ | new; pattern = wd1 `rev_grpo_ref_pol_trainer.py:225–262` (paired adapter / `disable_adapter()` logits inside the decode loop) |
| `forward_process` | **override**: reciprocal projection $X_t$: t ~ U[0,1], each completion token of $X_1$ kept w.p. $\kappa_t=t$ (linear), else masked; prompt never masked | new |
| `_prepare_inputs` (l. 364) | inherit: generates every `num_iterations` steps and buffers per accumulation slot — this **is** the replay buffer of Alg. 1 line 3 (OPEN D2) | none |
| `_generate_and_score_completions` (l. 380) | inherit generation + reward (needed for nothing at the round level except logging); **drop** advantages, old/ref logps; keep prompt/answer columns in the batch so continuations can be scored | small override |
| `compute_loss` (l. 83) | **override**: pick buffer sample(s) for this inner step; build $X_t$; `continue_from` under `no_grad` with `unwrap_model_for_generation`; decode + score the K continuations with the same `reward_funcs` × FACTOR; $\ell_j$, $c_k$; one grad forward of θ on $X_t$, gather $\log\pi_\theta(Y_k)$; loss $=w_t\,[\rho-c\log\rho]$ (+constants for logging); metrics: ESS of softmax(ℓ), mean $c$, mean $r$ of continuations, mean $\log w$ | new |
| `get_logits`, `get_num_transfer_tokens`, `add_gumbel_noise` | inherit | none |

Existing machinery: wd1's ref-policy generation (paired logits per decode step) for $\log w$; d1's `generate` and
`get_num_transfer_tokens` for the block schedule; d1's `disable_adapter` for the base. Nothing in wd1/SPG computes
continuation from intermediate states, self-normalised IS or gKL — those are new. SPG/wd1 ELBO code is not needed.

---

## 4. OPEN (unspecified / ambiguous / inconsistent), with proposed defaults

**Decision status (2026-10-08).** Items marked **USER 2026-10-08** were decided by the user; every other item is **DEFAULT (agent-recommended, not user-decided)** and is implemented as proposed — the user may override any of them.

| # | item | proposal | why |
|---|---|---|---|
| **D1** | which per-device "batch of 12": (a) 12 training states each with K=12 continuations, or (b) the 12 = the K continuations of one state | **USER 2026-10-08**: reading (b) — one training state per GPU micro-batch with K = 12 continuations, ×2 accumulation, 8 GPUs. (recommended was: **(b)** per accumulation micro-batch: one buffer sample, one t, K = 12 continuations) | (a) costs ≈ 288 continuations × 2 forwards per decode step per GPU per optimizer step (≈ 48× a d1 rollout micro-batch, i.e. minutes per step), irreconcilable with Fig. 5 (Sudoku ≈ 20 h on 8 GPUs); (b) costs ≈ 2× a d1 rollout per step. Probe both on our cluster before choosing |
| **D2** | L (inner steps per rollout batch) and buffer | **USER 2026-10-08**: L = 1 (one gradient step per rollout round); the round's own rollouts are the buffer. (recommended was: **L = d1's `num_iterations`** (12 GSM8K/MATH, 8 Countdown/Sudoku); buffer = d1's per-slot buffered round (current round only); in inner step j take buffer sample j of the slot) | "built on d1's codebase", Fig. 4 compares DAM and D1 on one gradient-step axis; with (b) and μ=12 each of the 12 rollouts per slot feeds exactly one training state. The synthetic runs use no buffer (on-policy) — App. C.1 |
| **D3** | rollouts per prompt (num_generations) | DEFAULT (agent-recommended, not user-decided): after the USER D1/D2 decisions (one state per GPU micro-batch), every rank micro-batch gets its OWN prompt (TRL sampler with mini_repeat_count 1, `DAMTrainer._get_train_sampler`): 16 distinct prompts, 16 rollouts per round; `num_generations 2` is nominal (TRL's divisibility check). (Superseded proposal: 6 → 12 per device = 2 prompts.) | DAM's loss needs no groups; distinct prompts maximise coverage |
| **D4** | time schedule κ_t for reciprocal projection, and λ^base_t weight in (11) | DEFAULT (agent-recommended, not user-decided): linear κ_t = t; **drop** λ^base_t (weight 1) | Prop. 2.5: Q* is time-invariant and λ^base is unchanged, so matching Q alone has the same minimiser. Rationale corrected (audit P): with linear κ_t, λ^base_t = \|M\|/(1−t) and E[\|M\| \| t] = L, so the weight is ≈ L = 256 plus binomial noise — not heavy-tailed except at t → 1 with \|M\| ≈ 1; dropping it changes only the per-state weighting, which AdamW nearly absorbs. `dam_rate_weight true` restores literal Eq. 11 |
| **D5** | step counts "3000, 3500, 4000 … on GSM8K and MATH500" | DEFAULT (agent-recommended, not user-decided): read as GSM8K 3000, MATH500 3500, Countdown 4000 (Sudoku unknown) | Fig. 4 axes (GSM8K ≈ 3000, Countdown ≈ 4000); typo in the sentence |
| **D6** | training length: App. C.2 "sequence length of 128" vs Tables 1–2 rows trained at 256 | DEFAULT (agent-recommended, not user-decided): train at **256** (Table 1's "Sequence Length 256" DAM row) | our protocol is 256; the 256 DAM row exists (D1† values there are copied from d1's paper) |
| **D7** | trajectory ratio / position choice of the continuations | **USER 2026-10-09**: continuations write **uniformly random positions inside d1's blocks** (blocks left to right, 2 tokens/step, T = 1; `dam_cont_order random`), so the position factor is identical under ū and the base and Eq. 41's token-only ratio Σ[log π_base − log π_ū] and the 1/Q weight are **exact** for this block-wise any-order kernel (test T8 enumerates it in closed form). Rollouts X1 keep d1's low-confidence sampler (X1 only seeds X_t). Exactness holds for the implemented kernel (1 token, then 2 per step), which is not the one-token-per-jump chain of Prop. 2.5's proof (toy TV 0.03–0.17, expected smaller on LLaDA; 1-token steps would double decode forwards — kept). Training states come from independent per-token masking (any-order bridge), so most X_t have later blocks partly revealed, unlike block-wise decoding: no bias (target matched per state), only which states are trained (review round 2). Note (audit P): the first jump Y always lies in the **earliest masked block** of X_t, so Q_θ is trained only there — consistent with a semi-AR base. (recommended was: token-only ratio under d1's confidence order, approximate) | Eq. 41, Prop. 2.5 |
| **D8** | LR schedule / warmup | DEFAULT (agent-recommended, not user-decided): d1: `constant_with_warmup`, ratio 1e-4 | unstated; d1 code base |
| **D9** | temperatures: line-2 rollouts and line-6 continuations | DEFAULT (agent-recommended, not user-decided): rollouts d1's 0.9 (Sudoku 0.3; X1 only seeds X_t, its density never enters a ratio); **continuations at T = 1** | p^u in (13) must be the model's distribution for the IS ratios; a tempered sampler would bias â silently |
| **D10** | first jump | DEFAULT (agent-recommended, not user-decided), updated 2026-10-09: the first decode step of each continuation writes **one** token at a **uniformly random masked position of the earliest masked block** (token from π_ū at T = 1); later steps write 2 tokens (a partial block takes ⌈m/2⌉ steps); the 2-token steps make the kernel differ from Prop. 2.5's one-token chain (see D7) | Q_mask: y unmasks exactly one token (p. 6) |
| **D11** | one trajectory vs all K for (Y, Z) | **USER 2026-10-09**: **all K** first-jump terms per state (`dam_use_all_k true`), mean over k, from the same single X_t forward (recommended was: one k at random, the literal reading) | lower variance at no extra forward |
| **D12** | post-EOS positions | DEFAULT (agent-recommended, not user-decided): part of X1 (LLaDA writes EOS to the end); masked/unmasked like any token in X_t; continuations fill them | d1 generations are fixed-length; reward reads text up to EOS |
| **D13** | weight in Alg. 1 line 9 typeset as $p^{\bar u}(Y|X_t)\cdot$ | DEFAULT (agent-recommended, not user-decided): inverse probability (§2.2 text) | text explicit; Bregman/unbiasedness argument needs the inverse |
| D14 | $p^{\bar u}_t(Y|X_t)$ with temperature/position | DEFAULT (agent-recommended, not user-decided): token prob under the T = 1 model; the position factor (1/\|M_b\| for the uniformly random first position) is identical under θ, ū and the base and cancels exactly (USER 2026-10-09 any-order) | consistency with D9 |
| D-RNG | random streams | DEFAULT: t, X_t mask (and k if `dam_use_all_k false`) from a local generator seeded by (seed, global_step, rank, _step % accum); token Gumbel noise and the random in-block positions from the global RNG. **All ranks start from the same CUDA RNG state** (HF `set_seed(333)` and d1's `set_random_seed` add no rank offset), so in the very first round ranks with equal prompt length draw identical uniforms for the rollout and the first continuations; the streams separate after that because the number of decode calls depends on each rank's masked count (audit B N4; harmless) | — |
| D15 | KL β, clipping | DEFAULT (agent-recommended, not user-decided): none | not in (11) |
| D16 | ρ ≠ 1 at θ = ū | DEFAULT (agent-recommended, not user-decided): keep d1 behaviour (train mode, LoRA dropout 0.05 in both); ρ ≠ 1 at θ = ū from two sources: dropout noise, and **lp_ū comes from a batch-12 no-grad forward while lp_θ comes from a batch-1 engine forward** (different bf16 kernel shapes, log ρ ≈ 1e-3–1e-2; audit B N3) — watch `dam/log_rho_selected` | d1 never toggles modes |
| D17 | Sudoku prompting / split | **USER 2026-10-08**: PACT 3-shot task layer. (recommended was: PACT task layer (3-shot, PACT split) — **declared** (paper zero-shot, d1 split)) | user decision |
| D18 | budget | **USER 2026-10-08**: 900 steps (L = 1), i.e. 900 rollout rounds; the paper's 3000–4000 steps are not matched. (recommended was: see §5 — **900 rounds × L = 12 = 10,800 gradient steps is 3.6× the paper's own 3,000 (GSM8K)**) | user decision required |

Paper-internal inconsistencies: (a) D5 (three step counts for two tasks); (b) D6 (128-only text vs 256-trained rows);
(c) D13 (weight typeset as a product); (d) A.4 labels the samples "$X_1^{(i)}\sim p^\star_{1|t}$" and in the same
sentence calls them model samples (p. 21) — notation slip; Tables 1 and 2 agree with each other.

---

## 5. 900 rollout rounds → max_steps

**Superseded by USER 2026-10-08 (L = 1, one state per GPU micro-batch): max_steps = 900, 16 rollouts and 192
continuations per round — see BUDGET.md. The analysis below is the pre-decision record.**

Round = one execution of Alg. 1 lines 2–3 (d1 `_generate_and_score_completions`, once per `num_iterations` optimizer
steps, 2 accumulation slots × 12 per GPU × 8 GPUs = 192 completions = 32 prompts with G = 6). Under D2,
**max_steps = 900 · L = 10,800 (GSM8K, MATH) / 7,200 (Countdown, Sudoku)**; save every 25 rounds = 300 / 200 steps.
Rollouts 172,800 per task at the round level, plus K = 12 continuations per training state
(2 × 12 per GPU per optimizer step = 192 per step → ≈ 2.07 M continuations for GSM8K).

Cost under D1(b), length 256: E[masked at X_t] ≈ 128 → ≈ 64 decode steps (minus one-token first step) × 2 forwards
(θ, base) × 24 continuations per GPU per step ≈ 3,100 sequence-forwards per GPU per optimizer step vs 1,536 for a
whole d1 round (2 × 6 × 128). Estimate ≈ 2–3× a d1 round per DAM optimizer step, × 12 steps per round ⇒ a DAM round
≈ 25–35× a d1 round. With d1-family rounds measured at ≈ 45–120 s on our cluster (SPG/wd1/DMPO smokes, 2026-09-14), 900
rounds ≈ 12–40 days on 8 GPUs per task. **The probe must measure one optimizer step before any budget is set; the
realistic choices are (i) L = 1 (900 gradient steps, ≈ 3–4 days per task) or (ii) match the paper's 3,000–4,000
gradient steps. Both break "max_steps = 900·μ" or "same as official" — user decision (D18).**

---

## 6. Test plan (closed-form toys)

1. **App. A.4 toy (Eqs. 54–67).** N = 1, X = {m, correct, wrong}, g = −50·1[correct], base θ, model φ: Monte Carlo
   of the (12) and (13) denominators reproduces the closed-form means/variances, including bias (63) ≈ 1 − φ and
   (66) ≈ (1−φ)/(Nφθ) e^{−50}; and the exact value (59) = 1/(θe^{50}+1−θ). Use log-space to avoid overflow.
2. **Exact optimum on a 2-token masked toy** (vocab 3, length 2, base any-order with a random Q^base table, reward
   table r): V(x) by enumeration (Eq. 42/84), Q* = Q^base e^{−V(y)+V(x)} (Prop. 2.5), Σ_y Q*(y|x) = 1 (Eq. 85), and the
   path law of Q* equals p^base(X_1)e^{r}/Z exactly (Eq. 2).
3. **Estimator (13) consistency.** On the toy with an arbitrary model Q^u: E[â] → e^{−V(y)+V(x)} as K grows (K = 1…4096),
   bias decreasing ~1/K; the log-space identity c_k = K·softmax_j(ℓ_j)_k equals the direct formula to 1e-12.
4. **gKL reduction (§1.4).** Autograd of (11) with Q = π/|M| equals λ^base(ρ − c)∇log π_θ; position factor 1/|M|
   cancels; at θ = ū the gradient is λ^base(1 − c)∇log π_θ; the minimiser of E_{y∼Q^ū}[(11)] over a free Q is
   Q^base·E[â] (Eq. 10).
5. **Trajectory ratio (Eq. 41).** For an any-order toy path, log p^u/p^base computed by enumeration of the path law
   equals Σ log Q^u/Q^base over jumps; under shared position choice the token-only ratio equals it.
6. **End-to-end convergence.** DAM (on-policy, K = 64, Adam lr 1e-2, CPU) on the toy: D_KL(p*‖p^θ) at both jumps falls
   monotonically to < 1e-3 (the analogue of Fig. 2); the (12)-adjoint ablation converges slower/biased.
7. **Reciprocal projection.** X_t marginal: each completion token kept w.p. t; prompt untouched; fully masked at t=0.
8. **Continuation sampler.** On the tiny 2-layer LLaDA: `continue_from` with no masks returns X_t unchanged and
   log w = 0; with zero-init LoRA log w ≡ 0 for every trajectory (θ = base) ⇒ c_k = K·softmax(r)_k; first step writes
   exactly one token; total written tokens = masked count.
9. **Round accounting** (`common/tests/dryrun_resolve.py`): 900 rounds, max_steps = 900·L, save every 25 rounds,
   each buffer sample used once per round under D2.
10. **Distributed** 2-process gloo: gradient = hand average.
