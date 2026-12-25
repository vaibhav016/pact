# [BASELINE-REPRO] DAM (So et al., ICLR 2026, arXiv:2602.07132 v2) built from the paper on d1's TRL stack. New file; see
# ../../SPEC.md. Every default below is either printed in the paper or marked there as DEFAULT (agent-recommended).
from dataclasses import dataclass, field

from diffu_grpo_config import DiffuGRPOConfig


@dataclass
class DAMConfig(DiffuGRPOConfig):
    dam_K: int = field(default=12, metadata={"help": "model continuations per training state for Eq. 13 (App. C.2: K=12)"})
    dam_cont_temperature: float = field(
        default=1.0, metadata={"help": "temperature of the K continuations (SPEC D9: 1.0, so p^u in Eq. 13 is the model)"})
    dam_cont_tokens_per_step: int = field(
        default=2, metadata={"help": "tokens written per continuation step after the first jump (d1 decoding: N/2 steps)"})
    dam_first_jump_one_token: bool = field(
        default=True, metadata={"help": "first continuation step writes exactly one token (SPEC D10: Q_mask jumps)"})
    dam_rate_weight: bool = field(
        default=False, metadata={"help": "multiply Eq. 11 by lambda^base_t(X_t) = |M(X_t)|/(1-t) (SPEC D4: off)"})
    dam_use_all_k: bool = field(
        default=True, metadata={"help": "use all K first jumps as (Y, Z), mean over k (USER 2026-10-09); false = one at random"})
    dam_cont_order: str = field(
        default="random", metadata={"help": "positions inside a block: 'random' (any-order, USER 2026-10-09) or "
                                            "'low_confidence' (d1's rule; ratio approximate)"})
    dam_max_resample: int = field(
        default=100, metadata={"help": "resample t when X_t has no masked completion token (at most this many times)"})
