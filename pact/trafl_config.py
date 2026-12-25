"""trafl_config.py — TraFL (arXiv:2605.13935) configuration = LFPOConfig + trafl_* flags. Baseline for PACT, built as a third
trainer in new files (trafl_trainer.py / trafl_loss.py / train_trafl.py); no PACT/LFPO/AGRPO code is touched.
Rollout config is shared with the PACT control (same sampler, G, length, seed); only the loss block differs.
Requires fast_paths = true (selective LM head + hidden-state capture for the Z head)."""
from dataclasses import dataclass, field
from typing import Optional

from lfpo_config import LFPOConfig


@dataclass
class TraFLConfig(LFPOConfig):
    # ---- rollout sampler knob shared with the PACT control (generate.py reads it under unmasking='stochastic_confidence');
    #      declared here so the YAML states it explicitly instead of relying on generate.py's getattr default.
    pact_tau_order: float = field(default=0.2, metadata={"help": "Order-policy temperature of the 'stochastic_confidence' rollout sampler (generate.py). Rollout-side only for TraFL; 0.2 = the PACT control."})
    trafl_beta: float = field(default=0.05, metadata={"help": "Reward sharpness beta in TraFL Eq. 2. SCALE NOTE (audit 2026-09-09): the Eq. 4 surrogate is a PER-POSITION mean (paper App. B), equal to ELBO/L, so delta = 0 gives p_theta(y) ~ p_ref(y) exp(L * beta * r~): the sequence-level tilt is L*beta. The paper states no numeric beta. Matching PACT's path-level exp(r/0.1) at mean length L~200 needs beta = 10/L ~ 0.05; beta = 10 asks for 7.5 nats PER TOKEN between correct and wrong completions and collapsed the policy."})
    trafl_k: int = field(default=4, metadata={"help": "Mask replicates K per completion for the Eq. 4 surrogate (Sec. 4.1: 4 antithetic replicates)."})
    trafl_antithetic: bool = field(default=True, metadata={"help": "Replicates come in complementary mask pairs (Sec. 4.1). Requires even trafl_k."})
    trafl_micro: int = field(default=2, metadata={"help": "Completions per micro-batch. Each micro-batch holds K theta forwards with gradient (batch trafl_micro each) plus K no-grad reference forwards."})
    trafl_z_hidden: int = field(default=256, metadata={"help": "Hidden width of the 2-layer log Z(x) MLP on the mean-pooled (DETACHED) prompt hidden states (Sec. 4.1; width unstated in the paper)."})
    trafl_z_lr: Optional[float] = field(default=None, metadata={"help": "Learning rate of the Z head (own param group, no weight decay). None = the policy learning_rate (the paper updates (theta, phi) jointly and states no separate rate)."})
    trafl_z_clip: float = field(default=5.0, metadata={"help": "Separate grad-norm clip for the Z head, applied ONLY in the manual per-block path (trafl_updates_per_iter > 1). With 1 update/iteration the HF Trainer clips all parameters jointly at max_grad_norm (paper: no separate clipping stated)."})
    trafl_center_rewards: bool = field(default=True, metadata={"help": "Use the group-centred reward r~ = r - mean_group(r) in the residual (Alg. 1). False = raw r in [0,1]."})
    trafl_updates_per_iter: int = field(default=1, metadata={"help": "Optimizer steps per rollout batch. 1 = TraFL Alg. 1 (one gradient update per step, the Trainer-driven update). M > 1 = split the device's completions into M blocks with a manual step after each (PACT's per-block schedule; ablation only)."})
    trafl_ref: str = field(default="base", metadata={"help": "Reference model: 'base' = LoRA adapters disabled (frozen LLaDA-8B-Instruct), as in the paper."})
