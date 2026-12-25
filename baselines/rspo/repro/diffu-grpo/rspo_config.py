# [BASELINE-REPRO] RSPO (Yu et al., arXiv:2605.10218 v1) built from the paper on d1's TRL stack. New file; see ../../SPEC.md.
from dataclasses import dataclass, field

from diffu_grpo_config import DiffuGRPOConfig


@dataclass
class RSPOConfig(DiffuGRPOConfig):
    rspo_lambda: float = field(default=0.01, metadata={"help": "feedback coefficient lambda (paper §5.1, App. F: 0.01)"})
    rspo_K: int = field(default=2, metadata={"help": "ELBO Monte Carlo mask sets per completion (App. G: K=2)"})
    rspo_t_eps: float = field(
        default=1e-3,
        metadata={"help": "mask time t ~ U(0,1) mapped to (1-eps)t+eps, as wd1's forward_process_completion (SPEC R2)"},
    )
    rspo_max_resample: int = field(
        default=100, metadata={"help": "B.1: masks with no completion token are resampled (at most this many times)"}
    )
