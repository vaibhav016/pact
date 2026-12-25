"""pact_config.py — PACT (Denoising-Order Flow Balance; notes/NOVEL_METHOD.md) configuration = LFPOConfig + pact_* flags.
PACT trains the sampler's forward kernel (WHICH positions to commit next + WHICH tokens) with a flow-balance (detailed-balance /
path-consistency) objective against the KL-tilted reference chain, with a learned soft-value head on masked states.
Requires: unmasking = 'stochastic_confidence' (rollouts sample the order), fast_paths = true, lfpo_rollout_policy = 'theta'."""
from dataclasses import dataclass, field
from lfpo_config import LFPOConfig


@dataclass
class PACTConfig(LFPOConfig):
    pact_tau_order: float = field(default=0.2, metadata={"help": "Order-policy temperature: positions are drawn sequentially without replacement from softmax(c/tau) over the block's masked positions, c = max_a log pi(a|x,i) (T=1). Used by the rollout sampler ('stochastic_confidence') and for the theta/ref order log-probabilities. tau -> 0 = LLaDA's top-k rule (eval keeps low_confidence, T=0)."})
    pact_beta: float = field(default=1.0, metadata={"help": "KL tilt: terminal log-flow log h(x_terminal) = r/beta with r in [0,1]."})
    pact_beta_schedule: str = field(default="", metadata={"help": "Staged tilt annealing, 'step:beta,step:beta,...' (e.g. '0:1.0,300:0.3,600:0.1'). Empty = constant pact_beta. DTM (2026) rejects the one-shot jump to the final tilt as a cause of high-variance weights and mode collapse; this reproduces its phase structure."})
    pact_k: int = field(default=16, metadata={"help": "Transitions sampled per trajectory (stratified over the valid denoising steps 0..last_step) for the local balance loss."})
    pact_micro: int = field(default=8, metadata={"help": "Transitions per micro-batch forward."})
    pact_value_lambda: float = field(default=1.0, metadata={"help": "Weight of the Monte-Carlo value regression (h(x) - e^{r/beta})^2 that stabilises the learned log-flow head (0 = pure balance)."})
    pact_head_lr: float = field(default=1e-3, metadata={"help": "Learning rate of the value head (separate param group; the LoRA uses learning_rate)."})
    pact_head_hidden: int = field(default=256, metadata={"help": "Hidden width of the value head MLP on the mean-pooled completion hidden state."})
    pact_token_term: bool = field(default=True, metadata={"help": "Include the token log-ratio sum_{i in S_t} [log pi_theta - log pi_ref] in the transition log-ratio."})
    pact_order_term: bool = field(default=True, metadata={"help": "Include the order log-ratio log PL_theta(S_t) - log PL_ref(S_t) (Plackett-Luce over the block's masked positions) in the transition log-ratio. False = tokens only (ablation)."})
    pact_ref: str = field(default="base", metadata={"help": "Reference kernel: 'base' (LoRA adapters disabled = frozen LLaDA-Instruct) or 'old' (LFPO's EMA theta_old)."})
    pact_stopgrad_next: bool = field(default=False, metadata={"help": "Detach log h(x_{t+1}) in the residual (semi-gradient / TD-style). Default False = full detailed-balance gradient through both states."})
    pact_head_clip: float = field(default=5.0, metadata={"help": "Separate grad-norm clip for the value head (the LoRA keeps max_grad_norm); avoids the fresh head dominating a global clip."})
    pact_value_log_scale: bool = field(default=True, metadata={"help": "Value regression on the log scale (log h - r/beta)^2 (default) instead of (h - e^{r/beta})^2."})
    pact_updates_per_iter: int = field(default=1, metadata={"help": "Balance passes over each rollout batch (transitions re-sampled per pass; the balance objective is off-policy-valid, so no importance correction is needed). 1 = one pass as LFPO/AGRPO."})
    pact_order_head: bool = field(default=False, metadata={"help": "Decoupled order policy (NOVEL_METHOD/PACT.md Part V #3): order score = clean confidence (DETACHED) + g_psi(x)_i from a per-slot linear head; the order log-ratio gradient flows ONLY into g_psi, so the balance cannot be met by warping token confidences (the pact500-ord failure). Requires pact_order_term true. Rollouts sample the order from softmax((c+g)/tau); reference uses g=0."})
    pact_ordhead_lr: float = field(default=1e-3, metadata={"help": "Learning rate of the order head (same param group policy as the value head)."})
    pact_lfpo_lambda: float = field(default=0.0, metadata={"help": "Optional additive weight of the LFPO+C1 own-token regression term (hybrid). 0 = pure PACT (faithful)."})
    # 2026-09-23 (insight experiment E4, notes/INSIGHT_EXPERIMENTS.md): trajectory-blind ablation of the residual.
    pact_path_residual: bool = field(default=False, metadata={"help": "Trajectory-blind ablation: replace the per-transition penalty (1/K) sum_t delta_t^2 by the PATH penalty (mean_t delta_t)^2 per trajectory, dropping exactly the within-path variance Var_t(delta_t) (identity: (1/K) sum_t delta_t^2 = Dbar^2 + Var_t). Anchor terms unchanged. Exact: a no-grad pre-pass per block computes Dbar_i at the current parameters with the SAME dropout masks (RNG pinned per micro-batch), and the grad pass minimises the first-order surrogate 2*Dbar*delta_t - Dbar^2 (value = Dbar^2, gradient = grad Dbar^2). Requires lfpo_block_mode='trajs'. False = PACT as shipped."})
    # 2026-11-07 (ICLR rebuttal ladder, ICLR_Reviews/EXPERIMENTS.md T2 / T4). Both default off = PACT as shipped.
    pact_path_exact: bool = field(default=False, metadata={"help": "T2, exact path-level residual: per trajectory delta_path = sum over ALL scored steps s=0..last_step of u_s (the same token (+order) log-ratio as the shipped residual) + log h(x_start) - r/beta, loss delta_path^2 / sampling_steps. Anchors: the shipped per-transition anchor terms summed over all steps and divided by the step count (each x_s weighted 1 at s=0, 2 after, as the x_t and x_{t+1} terms of the shipped loss). Exact gradient through a no-grad pre-pass (D at the current parameters, ref log-probs cached, dropout RNG pinned) and the surrogate (2D/T)*(u_s + 1{s=0} log h). pact_k is ignored. False = PACT as shipped."})
    pact_residual_off: bool = field(default=False, metadata={"help": "T4, consistency residual off: the per-transition loss becomes 0*delta^2 + pact_value_lambda * anchors (the 0* keeps every parameter in the graph for DDP; its gradient is exactly zero). Everything else unchanged. False = PACT as shipped."})
