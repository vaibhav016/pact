# [BASELINE-REPRO] Mid-phase resume for DTM (yuyuanchen0/dtm @901c244b), so a run can be chunked into <=2 h Slurm jobs.
#
# Why this file exists (dtm/lightning_module.py is NEVER edited; verified byte-identical to upstream):
#   Upstream DTM only supports resuming AT A PHASE BOUNDARY (every steps_per_h optimizer steps, hours apart): there the
#   optimizer moments are cleared, the LR schedule restarts, the EMA is reset and the buffer is rebuilt, so restarting a
#   fresh phase == continuing. Its `on_save_checkpoint` deliberately drops `optimizer_states`/`lr_schedulers`, and never
#   stores the replay buffer or the EMA shadow; `on_train_start` unconditionally rebuilds the buffer, resets the EMA,
#   re-inits the scheduler (step 0) and sets `_start_step = global_step`. A <=2 h chunk does only a few hundred steps and
#   therefore stops MID-phase, where all of that state matters. This subclass adds a full mid-phase checkpoint and restores
#   it on resume, WITHOUT changing any training math (loss, interpolant, anneal, step, EMA update are all inherited
#   unchanged). It only adds checkpoint/resume plumbing, buffer timing and a deadline saver.
#
# What a mid-phase resume must carry that upstream does not persist (see DEVIATIONS D10-RESUME):
#   synced across ranks (saved in the Lightning .ckpt via on_save_checkpoint): a, h, _start_step (the ORIGINAL phase-0
#     start, not the resume step), student+teacher adapters, EMA shadow, AdamW moments, the custom LR-scheduler position,
#     _grad_accum_counter, measured buffer build/refresh durations.
#   per-rank (saved in a sidecar `<ckpt>.rank<r>.pt`): the replay buffer and its rewards, the buffer-index generator
#     `self.g` state (seed 12345+rank, advanced each optimizer step), and this rank's torch / CUDA (current device) / numpy /
#     python RNG states. These differ per rank, so each rank writes and reads its own.
#
# 2026-10-08 fixes (found by reading Lightning 2.5.1 and by the CPU end-to-end test, dtm/tests/cpu_e2e_resume.py):
#   (1) Lightning's restore_optimizers_and_schedulers raises KeyError when a checkpoint has no `optimizer_states` /
#       `lr_schedulers`, which upstream's on_save_checkpoint pops. A resume checkpoint now carries both again
#       (`optimizer_states` = the AdamW state already in the payload; `lr_schedulers` = [] since DTM steps its own schedule).
#   (2) The resume save used to run inside the callback's on_train_batch_end, which Lightning calls BEFORE the module's
#       on_train_batch_end, where upstream performs the buffer refresh and sets the phase-boundary rebuild flag. A stop on a
#       refresh step lost that refresh; a stop on a phase-boundary step lost the rebuild of the next phase. The callback now
#       only decides; the module saves at the end of its own on_train_batch_end, after the refresh/flag.
#   (3) The deadline estimate now includes the buffer work due before the next decision point (a refresh after this
#       step, a full rebuild at the start of the next phase), measured per run and seeded from DTM_{BUILD,REFRESH}_S_EST.
#   (4) Eval-cadence checkpoints (ModelCheckpoint, every ckpt_freq steps) keep upstream's content (student adapter + counters);
#       only the deadline's resume checkpoint carries the full payload, so 36 eval checkpoints do not each store ~3 GB of
#       optimizer/EMA/teacher state.
#   (5) The AdamW state is loaded into the wrapped torch optimizer, not into Lightning's LightningOptimizer wrapper (which
#       silently froze training after a resume: the real optimizer kept lr = 0).
#   (7) 2026-10-09 (audit V1 F1): every rank saves and restores ITS OWN torch / CUDA (current device) / numpy / python RNG
#       in its sidecar. The .ckpt is written by rank 0 only, so restoring rank 0's `get_rng_state_all()` everywhere reset the
#       CUDA stream of local ranks 1..3 to its start after every chunk.
import copy
import json
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from peft import set_peft_model_state_dict
from pytorch_lightning.callbacks import Callback

from .lightning_module import DTMModule


def _slurm_deadline_epoch():
    """End time (epoch seconds) of the current Slurm job, or None outside Slurm."""
    jid = os.environ.get("SLURM_JOB_ID")
    if not jid:
        return None
    try:
        import subprocess
        out = subprocess.check_output(["scontrol", "show", "job", jid], text=True, timeout=30)
        for tok in out.split():
            if tok.startswith("EndTime="):
                return time.mktime(time.strptime(tok.split("=", 1)[1], "%Y-%m-%dT%H:%M:%S"))
    except Exception as e:  # pragma: no cover
        print(f"[DTMDeadline] could not read the Slurm end time: {e}", flush=True)
    return None


def _all_reduce_bool(flag):
    if dist.is_available() and dist.is_initialized():
        dev = "cuda" if (torch.cuda.is_available() and dist.get_backend() == "nccl") else "cpu"
        t = torch.tensor([1.0 if flag else 0.0], device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return bool(t.item() > 0.5)
    return flag


def sidecar_path(ckpt_path, rank):
    return f"{ckpt_path}.rank{int(rank)}.pt"


def check_buffer_covers_batch(tm):
    """D-BUFCHECK: upstream draws each accumulation window's num_batch_prompts x grad_accum_steps sequences from
    randperm(num_buffer_prompts x num_completions_per_prompt) WITHOUT replacement and slices it per micro-step
    (lightning_module.py:370-376, 443-444). A smaller buffer leaves the later slices empty and the first forward on an
    empty batch dies inside SDPA ("batch size must be positive", GPU resume test 64187199). Fail at construction instead."""
    rows = int(tm.num_buffer_prompts) * int(tm.num_completions_per_prompt)
    need = int(tm.num_batch_prompts) * int(tm.grad_accum_steps)
    if rows < need:
        raise ValueError(
            f"[BASELINE-REPRO] replay buffer holds {rows} sequences per rank (num_buffer_prompts {tm.num_buffer_prompts} x "
            f"num_completions_per_prompt {tm.num_completions_per_prompt}) but one optimizer step draws {need} without "
            f"replacement (num_batch_prompts {tm.num_batch_prompts} x grad_accum_steps {tm.grad_accum_steps})")


class DTMResumableModule(DTMModule):
    """DTMModule + mid-phase full-state checkpoint/resume. No training-math override."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        check_buffer_covers_batch(self.hparams.tm)
        self._midphase_resume = None          # payload stashed by on_load_checkpoint, consumed by on_train_start
        self._skip_initial_buffer_build = False
        self._saving_resume = False           # True only while the deadline's resume checkpoint is being written
        self._resume_request = None           # (ckpt_dir, global_step) set by DTMDeadline, executed after our hook
        self.buffer_seconds = {"build": None, "refresh": None}   # last measured duration of each buffer operation
        self.buffer_seconds_total = 0.0
        self.stopped_for_resume = False       # True iff this process stopped at a deadline save (the run is not finished)

    # --- timing wrapper; skips only the one on_train_start buffer rebuild on resume (avoids a wasted generation)
    def _update_buffer(self, model, num_buffer_updates, num_completions_per_prompt):
        if self._skip_initial_buffer_build:
            self._skip_initial_buffer_build = False
            return
        t0 = time.time()
        out = super()._update_buffer(model, num_buffer_updates, num_completions_per_prompt)
        dt = time.time() - t0
        self.buffer_seconds["build" if num_buffer_updates == self.num_buffer_prompts else "refresh"] = dt
        self.buffer_seconds_total += dt
        return out

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)  # upstream keys: tilt_a, prompt_loader_state, tm_sched_state, counters
        # Phase-boundary checkpoints are upstream's own format (fresh phase: opt/ema/buffer intentionally omitted), and
        # eval-cadence checkpoints keep upstream's content; only the deadline's resume checkpoint gets the full payload.
        if self._checkpoint_save_mode != "mid_phase_eval_only" or not self._saving_resume:
            return
        opt = getattr(self, "tm_opt", None)
        opt_state = self._state_to_cpu(opt.state_dict()) if opt is not None else None
        checkpoint["dtm_midphase_resume"] = {
            "start_step": int(self._start_step),
            "a": float(self.a),
            "h": float(self.h),
            "grad_accum_counter": int(self._grad_accum_counter),
            "student_adapter": self._state_to_cpu(self._adapter_state("student")),
            "teacher_adapter": self._state_to_cpu(self._adapter_state("teacher")),
            "ema_shadow": (self._state_to_cpu(self._ema_shadow) if self._ema_shadow is not None else None),
            "optimizer": opt_state,
            "tm_sched_state": copy.deepcopy(self._tm_sched_state),
            "buffer_seconds": dict(self.buffer_seconds),
        }
        # fix (1): Lightning refuses to resume a checkpoint without these keys (upstream pops them). Same object as the
        # payload's optimizer state, so pickle stores it once.
        checkpoint["optimizer_states"] = [opt_state] if opt_state is not None else []
        checkpoint["lr_schedulers"] = []

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        self._midphase_resume = checkpoint.get("dtm_midphase_resume", None)
        if self._midphase_resume is not None:
            self._loaded_eval_only_checkpoint = False  # this IS a resumable checkpoint, not eval-only
            self.buffer_seconds.update({k: v for k, v in self._midphase_resume.get("buffer_seconds", {}).items()
                                        if v is not None})

    def on_train_start(self):
        # Let upstream set up g / tm_opt / scheduler / _start_step / EMA, but skip the (discarded) buffer rebuild on resume.
        self._skip_initial_buffer_build = self._midphase_resume is not None
        super().on_train_start()
        self._skip_initial_buffer_build = False
        R = self._midphase_resume
        if R is None:
            return
        dev = self.model.device
        # scalars — _start_step MUST be the original phase-0 start (super() set it to global_step), else phases shift
        self._start_step = int(R["start_step"])
        self.a = float(R["a"])
        self.h = float(R["h"])
        # adapters (upstream state_dict only reloaded the student; teacher must be restored too)
        set_peft_model_state_dict(self.model, {k: v.to(dev) for k, v in R["student_adapter"].items()}, adapter_name="student")
        set_peft_model_state_dict(self.model, {k: v.to(dev) for k, v in R["teacher_adapter"].items()}, adapter_name="teacher")
        for name, p in self.model.named_parameters():
            if ".teacher" in name:
                p.requires_grad_(False)
        self.model.set_adapter("student")
        # EMA shadow, optimizer moments, LR-schedule position (super() reset all three)
        self._ema_shadow = ({k: v.to(dev) for k, v in R["ema_shadow"].items()} if R["ema_shadow"] is not None else None)
        if R["optimizer"] is not None and getattr(self, "tm_opt", None) is not None:
            # fix (5): load into the WRAPPED torch optimizer. tm_opt is Lightning's LightningOptimizer, which inherits
            # Optimizer.load_state_dict; called on the wrapper it rebinds `state`/`param_groups` on the WRAPPER only, after
            # which the LR schedule writes to the wrapper's copy while the real AdamW keeps lr = 0 (set by _init_tm_scheduler)
            # and never updates the student again (found by tests/cpu_e2e_resume.py). Lightning already restored the same
            # state from `optimizer_states` (fix 1); this reload is idempotent.
            getattr(self.tm_opt, "optimizer", self.tm_opt).load_state_dict(R["optimizer"])
        self._tm_sched_state = copy.deepcopy(R["tm_sched_state"])
        # per-rank replay buffer + buffer-index generator, from this rank's sidecar
        side_path = sidecar_path(self.trainer.ckpt_path, self.trainer.global_rank)
        side = torch.load(side_path, map_location="cpu", weights_only=False)
        if int(side.get("global_step", -1)) != int(self.trainer.global_step):
            raise RuntimeError(f"[DTMResume] sidecar {side_path} is for step {side.get('global_step')}, "
                               f"checkpoint resumes at {self.trainer.global_step}")
        self.buffer = side["buffer"].to(dev)
        self.buffer_rewards = side["buffer_rewards"].to(dev)
        if side.get("g_state") is not None and getattr(self, "g", None) is not None:
            self.g.set_state(side["g_state"].to("cpu"))
        self._grad_accum_counter = int(side.get("grad_accum_counter", R["grad_accum_counter"]))
        # fix (7): THIS rank's RNG states, from its own sidecar, restored LAST (after super()'s setup consumed some). The CUDA
        # state is the current device's only: each process uses one GPU; a rank-0 `get_rng_state_all()` would hand every other
        # local rank the untouched initial state of its device (audit V1 F1), restarting its noise stream every chunk.
        if int(side.get("rank", -1)) != int(self.trainer.global_rank):
            raise RuntimeError(f"[DTMResume] sidecar {side_path} was written by rank {side.get('rank')}")
        torch.set_rng_state(side["torch_rng"])
        if side.get("cuda_rng") is not None:
            if not torch.cuda.is_available():
                raise RuntimeError("[DTMResume] checkpoint has a CUDA RNG state but CUDA is unavailable")
            torch.cuda.set_rng_state(side["cuda_rng"])   # current device (train.py set_device(LOCAL_RANK))
        np.random.set_state(side["np_rng"])
        random.setstate(side["py_rng"])
        rank = int(self.trainer.global_rank)
        if rank == 0:
            print(f"[DTMResume] resumed at global_step {self.trainer.global_step}: a={self.a:.4f} h={self.h} "
                  f"_start_step={self._start_step} buffer={tuple(self.buffer.shape)} "
                  f"opt_state={'yes' if R['optimizer'] else 'no'} sched_step="
                  f"{None if self._tm_sched_state is None else self._tm_sched_state.get('step')} "
                  f"rebuild_next={bool(getattr(self, '_rebuild_buffer_next_phase', False))} "
                  f"prompt_counter={self.curr_prompt_counter} buffer_seconds={self.buffer_seconds} rng=per-rank sidecar", flush=True)
        self._midphase_resume = None

    # fix (2): the resume save runs AFTER upstream's on_train_batch_end (refresh / phase-boundary rebuild flag / logging)
    def on_train_batch_end(self, outputs, batch, batch_idx):
        super().on_train_batch_end(outputs, batch, batch_idx)
        req = self._resume_request
        if req is None:
            return
        self._resume_request = None
        self._save_midphase_resume(*req)
        self.stopped_for_resume = True
        self.trainer.should_stop = True

    def _save_midphase_resume(self, ckpt_dir, gs):
        trainer = self.trainer
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt = os.path.join(ckpt_dir, f"dtm-resume-step{gs}.ckpt")
        torch.save({
            "buffer": self.buffer.detach().to("cpu"),
            "buffer_rewards": self.buffer_rewards.detach().to("cpu"),
            "g_state": (self.g.get_state().to("cpu") if getattr(self, "g", None) is not None else None),
            "grad_accum_counter": int(self._grad_accum_counter),
            "global_step": gs,
            "rank": int(trainer.global_rank),
            "cuda_device": (torch.cuda.current_device() if torch.cuda.is_available() else None),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": (torch.cuda.get_rng_state() if torch.cuda.is_available() else None),   # current device only
            "np_rng": np.random.get_state(),
            "py_rng": random.getstate(),
        }, sidecar_path(ckpt, trainer.global_rank))
        if dist.is_available() and dist.is_initialized():
            trainer.strategy.barrier()
        self._saving_resume = True
        try:
            trainer.save_checkpoint(ckpt)  # all ranks call; rank 0 writes; fires on_save_checkpoint (midphase payload)
        finally:
            self._saving_resume = False
        if dist.is_available() and dist.is_initialized():
            trainer.strategy.barrier()
        if trainer.is_global_zero:
            with open(os.path.join(ckpt_dir, "RESUME.json"), "w") as f:
                json.dump({"ckpt": ckpt, "global_step": gs, "a": float(self.a),
                           "rebuild_next": bool(getattr(self, "_rebuild_buffer_next_phase", False))}, f)
            print(f"[DTMDeadline] saved mid-phase resume {ckpt} at global_step {gs} (a={self.a:.4f}); stopping chunk",
                  flush=True)


class DTMDeadline(Callback):
    """Decide, right after each optimizer step, whether the chunk must stop before its Slurm time limit; the module then
    writes the resume checkpoint at the end of its own on_train_batch_end (fix 2). The estimate covers the buffer work due
    before the next decision point (fix 3). Test hooks: DTM_FAKE_DEADLINE_S (pretend the job ends that many seconds after
    training starts) and DTM_TEST_STOP_STEP (stop after that global step)."""

    def __init__(self, checkpoint_dir, margin_s=240.0, save_s=180.0):
        self.dir = checkpoint_dir
        self.margin_s = float(margin_s)
        self.save_s = float(save_s)
        self.deadline = _slurm_deadline_epoch()
        if os.environ.get("SLURM_JOB_ID") and self.deadline is None:
            # audit V4 F6: inside a Slurm job a missing end time would disable every deadline save; each chunk would then be
            # killed at its time limit with nothing saved and the array would loop on the same resume point.
            raise RuntimeError("[DTMDeadline] SLURM_JOB_ID is set but the job's EndTime could not be read (scontrol); refusing "
                               "to train without a deadline")
        self.test_stop_step = int(os.environ.get("DTM_TEST_STOP_STEP", "0")) or None
        self.build_est = float(os.environ.get("DTM_BUILD_S_EST", "0"))
        self.refresh_est = float(os.environ.get("DTM_REFRESH_S_EST", "0"))
        self.step_est = float(os.environ.get("DTM_STEP_S_EST", "0"))
        self._t_last = None
        self._buf_last = 0.0
        self._step_times = []

    def on_train_start(self, trainer, pl_module):
        self._t_last = time.time()
        self._buf_last = float(getattr(pl_module, "buffer_seconds_total", 0.0))
        fake = os.environ.get("DTM_FAKE_DEADLINE_S")
        if fake is not None:
            self.deadline = self._t_last + float(fake)
        if trainer.is_global_zero:
            left = None if self.deadline is None else round((self.deadline - time.time()) / 60, 1)
            print(f"[DTMDeadline] job time left {left} min; margin {self.margin_s:.0f}s, assumed save {self.save_s:.0f}s; "
                  f"estimates build {self.build_est:.0f}s refresh {self.refresh_est:.0f}s step {self.step_est:.0f}s; "
                  f"test_stop_step={self.test_stop_step}", flush=True)

    def _buffer_due(self, m, gs):
        """(seconds of buffer work after THIS step before the save could run, seconds of buffer work before the NEXT
        decision point) — mirrors the schedule in upstream on_train_batch_end / on_train_batch_start."""
        P, R = int(m.steps_per_h), int(m.hparams.tm.buffer_refresh_steps)
        b = max(float(m.buffer_seconds.get("build") or 0.0), self.build_est)
        r = max(float(m.buffer_seconds.get("refresh") or 0.0), self.refresh_est)
        k = gs - int(m._start_step)
        refresh_now = r if (k % P != 0 and k % R == 0) else 0.0
        build_next = b if k % P == 0 else 0.0
        refresh_next = r if ((k + 1) % P != 0 and (k + 1) % R == 0) else 0.0
        return refresh_now, build_next + refresh_next

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        accum = int(pl_module.hparams.tm.grad_accum_steps)
        if (pl_module._grad_accum_counter % accum) != 0:   # act only right after an optimizer step
            return
        now = time.time()
        buf_total = float(getattr(pl_module, "buffer_seconds_total", 0.0))
        if self._t_last is not None:
            self._step_times.append(max(0.0, (now - self._t_last) - (buf_total - self._buf_last)))
            self._step_times = self._step_times[-10:]
        self._t_last, self._buf_last = now, buf_total
        gs = int(trainer.global_step)
        # The run ends at this step anyway (max_steps reached, or upstream set should_stop at a >= a_end): no resume save, so
        # train.py marks it COMPLETE instead of a later chunk resuming past the end of the schedule.
        if float(pl_module.a) >= float(pl_module.a_end) or (int(trainer.max_steps) > 0 and gs >= int(trainer.max_steps)):
            return
        stop = self.test_stop_step is not None and gs >= self.test_stop_step
        if self.deadline is not None:
            est = 1.15 * max(self._step_times) if self._step_times else self.step_est
            refresh_now, buffer_next = self._buffer_due(pl_module, gs)
            if refresh_now + buffer_next + est + self.save_s + self.margin_s > self.deadline - now:
                stop = True
        stop = _all_reduce_bool(stop)
        if stop:
            pl_module._resume_request = (self.dir, gs)
