"""lfpo_config.py — LFPO hyperparameters (paper Alg. 1 inputs β, N, K, η, α + the flags for every unstated detail; see
notes/METHOD.md §3). Inherits everything else (rollout sampler, LoRA, AdamW, N = num_generations, η = learning_rate,
B = prompts per iteration) from AGRPOConfig / GRPOConfig so the AGRPO baseline and LFPO share one config surface."""
from dataclasses import dataclass, field
from typing import Optional

from agrpo_config import AGRPOConfig


@dataclass
class LFPOConfig(AGRPOConfig):
    lfpo_beta: float = field(default=1.0, metadata={"help": "β in Eqs. (8)/(9) (paper: unstated; A11 decided 1.0)."})
    lfpo_k: int = field(default=24, metadata={"help": "K stratified timesteps per trajectory, Eq. (11) (unstated; A6 decided 24)."})
    lfpo_alpha: float = field(default=0.9, metadata={"help": "α EMA decay of the reference θ_old, Eq. (12), applied once per iteration (unstated; A12 decided 0.9)."})
    lfpo_block_mode: str = field(default="trajs", metadata={"help": "Block composition (Alg. 1 lines 8-11; METHOD §3 A31): 'trajs' = a block is a group of lfpo_block_trajs trajectories with ALL their K' timesteps (Σ_{(y,r)∈B_m} Σ_{t∈T_y}), computed in micro-batches of lfpo_micro_states with gradient accumulation and ONE optimizer update per block | 'states' = a block is lfpo_block_size (shuffled) (y,t) states."})
    lfpo_block_trajs: int = field(default=4, metadata={"help": "'trajs' mode: trajectories per block PER GPU (DDP averages the block gradient over ranks, i.e. 4 GPUs × 4 = 16 trajectories per update)."})
    lfpo_micro_states: int = field(default=8, metadata={"help": "'trajs' mode: (y,t) states per forward/backward micro-batch inside a block (memory knob only)."})
    lfpo_block_size: int = field(default=8, metadata={"help": "'states' mode: (y,t) states per block (= per optimizer update)."})
    lfpo_update_mode: str = field(default="per_block", metadata={"help": "'per_block' = θ ← θ − η∇L_B after every block (Alg. 1 line 12; A10 decided) | 'accumulate' = one update per iteration (§4.2 wording)."})
    lfpo_ce_mode: str = field(default="nft", metadata={"help": "'nft' = CE⁺ = −log π⁺(y_i|x_t) etc. (A1 decided) | 'literal' = CE(π±, π_θ) as printed in Eq. (10) (ablation; zero gradient at init)."})
    lfpo_normalize_implicit: bool = field(default=True, metadata={"help": "Renormalize π± over the vocabulary (A2 decided True)."})
    lfpo_position_reduction: str = field(default="mean", metadata={"help": "Aggregate masked positions per state: 'mean' (A3 decided) | 'sum'."})
    lfpo_block_reduction: str = field(default="mean", metadata={"help": "L_B = mean|sum over the block's states (Alg. 1 writes a sum; constant under AdamW; A3)."})
    lfpo_positions: str = field(default="all_masked", metadata={"help": "'all_masked' = CE at all masked positions of x_t predicting the final tokens (A3 decided) | 'unmasked_at_t' = only the tokens unmasked at step t (AGRPO's transition)."})
    lfpo_mask_after_eos: bool = field(default=False, metadata={"help": "Exclude completion positions after the last non-EOS token (A3; default include all)."})
    lfpo_first_eos_is_decision: bool = field(default=True, metadata={"help": "The FIRST EOS after the last non-EOS token is the trajectory's stop decision: with lfpo_mask_after_eos it stays a loss position (positions <= last_pos + 1), and for GCVT it counts as 'alive' for the sibling weights (a sibling's EOS enters q+/q-). v2 (2026-08-18) ran without it: no termination target at all -> every rollout drifted to the length cap. No effect on the paper path with lfpo_mask_after_eos false and lfpo_target_mode implicit."})
    lfpo_loss_terms: str = field(default="all", metadata={"help": "'all' (Table-2 target) | 'pos' (Pos. Only ablation) | 'neg' (Neg. Only ablation)."})
    lfpo_reward_scale: float = field(default=4.0, metadata={"help": "r(τ) = (weighted reward sum) / scale, clipped to [0,1] (A19; repo rewards max 4.0)."})
    lfpo_rollout_policy: str = field(default="old", metadata={"help": "'old' = rollouts from the EMA reference π_old (Alg. 1 line 4; A13 decided) | 'current' (Eq. 10 writes τ~π_θ)."})
    lfpo_logit_chunk: int = field(default=4096, metadata={"help": "Masked positions per chunk for the full-vocab log-softmax (memory)."})
    lfpo_short_traj: str = field(default="all_steps", metadata={"help": "If L < K: 'all_steps' = use every step once (A5 default) | 'with_replacement' = sample K timesteps with replacement."})
    lfpo_skip_old_for_r1: bool = field(default=False, metadata={"help": "EXACT (fast_paths, D15): do not run the π_old forward for states whose CE⁻ weight (1−r) is exactly 0 (r = 1); their CE⁻ term contributes nothing to the loss/gradient. Only used with lfpo_loss_terms='all'|'pos' and ce_mode 'nft'. The lfpo/ce_neg metric is then averaged over the states that still compute it (1−r > 0)."})
    lfpo_gen_chunk: int = field(default=8, metadata={"help": "Rollout generation is done in chunks of this many prompts per device (memory: the sampler materializes full-sequence logits); results are concatenated. Purely an implementation detail (no effect on the algorithm)."})
    # ------------------------------------------------------------------ research extensions (notes/RESEARCH_GAPS.md), all OPT-IN
    lfpo_target_mode: str = field(default="implicit", metadata={"help": "'implicit' = the paper's π± targets (Eqs. 8-10; default, unchanged behaviour) | 'gcvt' = D2 Group-Contrastive Velocity Targets: attract to the reward-tilted sibling-token target q⁺ and repel from q⁻ (RESEARCH_GAPS §4); the Δ/π± construction and the π_old forward are not used."})
    lfpo_gcvt_beta: float = field(default=0.5, metadata={"help": "GCVT temperature β_g of the self-normalized sibling weights w_j ∝ exp(r_j/β_g) (§4.2)."})
    lfpo_gcvt_lambda: float = field(default=1.0, metadata={"help": "GCVT repulsion strength λ on the bounded unlikelihood term U(q⁻, π_θ) (§4.3)."})
    lfpo_gcvt_attract_mode: str = field(default="excess", metadata={"help": "GCVT positive target: 'excess' = attract only the mass max(0, q⁺(x) − q⁻(x)) (default; zero for zero-spread groups — the raw form is plain SFT on the group's own tokens when every sibling fails, audit finding 2) | 'raw' = q⁺ exactly as written in §4.3."})
    lfpo_gcvt_neg_mode: str = field(default="excess", metadata={"help": "GCVT negative target: 'excess' = repel only the mass max(0, q⁻(x) − q⁺(x)) (default; vanishes for zero-spread groups and does not de-confidence tokens shared by all siblings) | 'raw' = q⁻ exactly as written in §4.3."})
    lfpo_doca_mode: str = field(default="off", metadata={"help": "D1 Denoising-Order Credit Assignment (RESEARCH_GAPS §3): 'off' (default) | 'cheap' = ρ_i = sigmoid(norm((2r−1)·c_i·(1−τ_i/L))) (no extra compute) | 'full' = ρ_i from value jumps V(x_t) = r(greedy-fill(x_t)) at the sampled states (+1 no-grad forward and 1 verifier call per state)."})
    lfpo_doca_value_policy: str = field(default="theta", metadata={"help": "DOCA-full: policy used for the greedy fill: 'theta' (current policy, §3.2) | 'old' (the EMA reference)."})
    lfpo_doca_min_frac: float = field(default=0.0, metadata={"help": "DOCA: positions committed while fewer than this fraction of the completion was committed keep the trajectory reward r instead of ρ_i (§3.6 mitigation)."})
    lfpo_doca_mix: float = field(default=0.0, metadata={"help": "DOCA: ρ_i ← (1−mix)·ρ_i + mix·r (0 = pure per-position credit as in §3.3; >0 keeps part of the trajectory-level signal)."})
    lfpo_doca_micro: int = field(default=8, metadata={"help": "DOCA-full: states per no-grad greedy-fill forward (memory knob)."})
    # ---- C3 informative-prompt sampling (notes/BEYOND_LFPO.md): over-generate prompt groups per rank and train on the most
    #      informative ones (within-group reward spread), DAPO-style "dynamic sampling" adapted to LFPO. 1.0 = off (paper).
    lfpo_dyn_oversample: float = field(default=1.0, metadata={"help": "C3: generate ceil(f x groups) prompt groups per rank per step (the dataloader's groups + extra prompts from a rank-local shuffled reservoir of the train set) and keep the top groups by within-group reward std (ties: mean r closest to 0.5, then original order). 1.0 = off. Logged: reward/* = the whole pool (unbiased sampler accuracy), lfpo/dyn_* = the selected batch."})
    lfpo_dyn_min_std: float = field(default=0.0, metadata={"help": "C3: a group counts as informative iff its reward std > this (raw reward units)."})
    lfpo_dyn_reservoir_seed: int = field(default=17, metadata={"help": "C3: seed offset of the rank-local prompt reservoir (seed*7919 + rank*104729 + this)."})
    # ---- C4 context-aligned group contrast (ACT; notes/BEYOND_LFPO.md, the sound redesign of D2): an ADDITIVE term on the
    #      paper objective. A sibling's token is a target for trajectory j at position p only where the sibling wrote it after
    #      the SAME preceding n-gram (in the final sequences); reward-weighted (softmax(±r/beta)), contrast ('excess') masses.
    lfpo_align_lambda: float = field(default=0.0, metadata={"help": "C4: weight of the aligned-contrast term added to the paper loss (0 = off). Per state: lambda x mean_i[ attract_i + align_repel_lambda x repel_i ] over the state's loss positions; attract_i = -sum_x max(0,q+_i(x)-q-_i(x)) log pi_theta(x), repel_i = -sum_x max(0,q-_i(x)-q+_i(x)) log(1-pi_theta(x)), where q+/q- are the reward-weighted next-token distributions of the siblings that share the position's preceding n-gram (incl. the first EOS as a 'stop' next token)."})
    lfpo_align_ngram: int = field(default=3, metadata={"help": "C4: context length n of the alignment key (preceding tokens of the final sequence; positions p<n use the start-anchored prefix)."})
    lfpo_align_beta: float = field(default=0.5, metadata={"help": "C4: temperature of the sibling reward weights softmax(+-r/beta) (r in [0,1])."})
    lfpo_align_repel_lambda: float = field(default=1.0, metadata={"help": "C4: weight of the bounded-unlikelihood repel term inside the aligned-contrast term."})
    lfpo_align_max_cands: int = field(default=16, metadata={"help": "C4: max candidate tokens kept per position (largest contrast masses)."})
    lfpo_align_include_self: bool = field(default=True, metadata={"help": "C4: the trajectory's own matches count among the aligned candidates (its own token is then always a candidate)."})
