# [BASELINE-REPRO] Logging-only guards for DTM (Lightning callbacks; no training-math change). Same role as the d1-family
# ParamSyncGuard / GPU-memory logging in baselines/common/callbacks_hf.py, which are HF-Trainer callbacks and cannot be used here.
#   DTMParamSyncGuard: every `every` optimizer steps, a float64 checksum of the trainable (student) LoRA weights is gathered
#     from all ranks; DDP keeps them identical, so the spread must be 0. Raises if it exceeds `tol` (a desynchronised run).
#   DTMMemLog: every `every` optimizer steps (and on the first one), the max allocated / reserved CUDA memory over all ranks
#     since the last report, in the format the probe script greps: "allocated (any rank) X GiB" / "reserved (any rank) Y GiB".
import os
import time

import torch
import torch.distributed as dist
from pytorch_lightning.callbacks import Callback


def _dist():
    return dist.is_available() and dist.is_initialized()


def _dev():
    return "cuda" if (torch.cuda.is_available() and _dist() and dist.get_backend() == "nccl") else "cpu"


def _after_update(pl_module):
    return (pl_module._grad_accum_counter % int(pl_module.hparams.tm.grad_accum_steps)) == 0


class DTMParamSyncGuard(Callback):
    def __init__(self, every=None, tol=0.0):
        self.every = int(every or os.environ.get("DTM_SYNC_EVERY", "25"))
        self.tol = float(tol)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not _after_update(pl_module) or int(trainer.global_step) % self.every != 0:
            return
        with torch.no_grad():
            s = torch.zeros(2, dtype=torch.float64)
            for n, p in pl_module.model.named_parameters():
                if p.requires_grad:
                    q = p.detach().to("cpu", torch.float64)
                    s[0] += q.sum()
                    s[1] += (q * q).sum()
        world = dist.get_world_size() if _dist() else 1
        allv = [torch.zeros_like(s).to(_dev()) for _ in range(world)]
        if _dist():
            dist.all_gather(allv, s.to(_dev()))
        else:
            allv = [s]
        allv = torch.stack([v.cpu() for v in allv])
        spread = float((allv.max(0).values - allv.min(0).values).abs().max())
        if trainer.is_global_zero:
            print(f"[DTMParamSyncGuard] step {trainer.global_step}: student checksum spread across {world} ranks "
                  f"{spread:.3e} (sum {float(allv[0, 0]):.6e})", flush=True)
        if spread > self.tol:
            raise RuntimeError(f"[DTMParamSyncGuard] ranks diverged at step {trainer.global_step}: spread {spread}")


class DTMMemLog(Callback):
    def __init__(self, every=None):
        self.every = int(every or os.environ.get("DTM_MEMLOG_EVERY", "25"))

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not torch.cuda.is_available() or not _after_update(pl_module):
            return
        gs = int(trainer.global_step)
        if gs != 1 and gs % self.every != 0:
            return
        t = torch.tensor([torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
                         dtype=torch.float64, device="cuda")
        if _dist():
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
        torch.cuda.reset_peak_memory_stats()
        if trainer.is_global_zero:
            print(f"[DTMMemLog] step {gs}: peak allocated (any rank) {t[0] / 2**30:.1f} GiB, "
                  f"reserved (any rank) {t[1] / 2**30:.1f} GiB t={time.time():.1f}", flush=True)
