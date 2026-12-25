"""ckpt_callbacks.py — keep milestone checkpoints outside the Trainer's save_total_limit rotation.
With ≤2 h chunks we must save often (save_steps 5 ≈ 37 min at 443 s/step) but cannot keep 100 × 2–3 GB checkpoints; the
Trainer rotates to save_total_limit=3, and this callback copies (hard-links) every checkpoint with step % keep_every == 0
or step >= keep_from into <output_dir>/keep/checkpoint-<step> for later evaluation (Table-2 protocol evals at 100/200/…
and the "best of last 150 steps" secondary rule, METHOD §3 A21)."""
import os, shutil, subprocess
from transformers import TrainerCallback


class KeepMilestoneCheckpoints(TrainerCallback):
    def __init__(self, keep_every=0, keep_from=0):
        self.keep_every, self.keep_from = int(keep_every), int(keep_from)

    def on_save(self, args, state, control, **kwargs):
        step = state.global_step
        if not state.is_world_process_zero or (self.keep_every <= 0 and self.keep_from <= 0):
            return
        if (self.keep_every > 0 and step % self.keep_every == 0) or (self.keep_from > 0 and step >= self.keep_from):
            src = os.path.join(args.output_dir, f"checkpoint-{step}")
            dst = os.path.join(args.output_dir, "keep", f"checkpoint-{step}")
            if os.path.isdir(src) and not os.path.isdir(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                try:
                    subprocess.run(["cp", "-al", src, dst], check=True)          # hard links: no extra space on the same FS
                except Exception:
                    shutil.copytree(src, dst)
                print(f"[keep] milestone checkpoint kept at {dst}", flush=True)


# ----------------------------------------------------------------------------------------------------------------------
# Deadline-aware checkpointing for chunked (≤2 h) Slurm tasks.
# Problem: with save_steps 5 and 475–750 s/step, a 2 h task loses every step since its last regular checkpoint when Slurm
# kills it (e.g. AGRPO task 1: killed at step 14, resumed from 10 ⇒ 5 of 15 steps lost; LFPO would lose ~half of every task).
# Fix: after each optimizer step, if the NEXT step + a checkpoint save would not fit before the job's end time, save now
# and stop cleanly (exit 0); the next array task resumes from that checkpoint. No effect on the optimization itself.
# ----------------------------------------------------------------------------------------------------------------------
import re, time


def slurm_deadline_epoch():
    """End time of the current Slurm job as a Unix timestamp (None if not under Slurm / unknown)."""
    if os.environ.get("SLURM_JOB_END_TIME"):
        try:
            return float(os.environ["SLURM_JOB_END_TIME"])
        except ValueError:
            pass
    jid = os.environ.get("SLURM_JOB_ID")
    if not jid:
        return None
    try:
        out = subprocess.run(["scontrol", "show", "job", "-o", jid], capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return None
    m = re.search(r"EndTime=(\S+)", out)
    if not m or m.group(1) in ("Unknown", "N/A", "None"):
        return None
    try:
        return time.mktime(time.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S"))   # scontrol prints local time (same node)
    except ValueError:
        return None


def deadline_should_stop(now, deadline, step_times, save_s, margin_s):
    """Pure decision: stop (save now) iff the next step + a save + margin would overrun the deadline.
    step_times: recent step durations (s); returns (stop: bool, est_next_step, remaining)."""
    if deadline is None or not step_times:
        return False, None, None
    est_step = 1.10 * max(step_times[-3:])
    remaining = deadline - now
    return (est_step + save_s + margin_s > remaining), est_step, remaining


class DeadlineCheckpoint(TrainerCallback):
    def __init__(self, margin_s=120.0, default_save_s=180.0, deadline=None):
        self.deadline = deadline if deadline is not None else slurm_deadline_epoch()
        self.margin_s, self.save_s = float(margin_s), float(default_save_s)
        self.step_times, self._t_step, self._t_save = [], None, None

    def _sync_flag(self, flag, kwargs):
        """All ranks must take the same decision (a divergent stop would deadlock DDP)."""
        try:
            import torch, torch.distributed as dist
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
                t = torch.tensor([1.0 if flag else 0.0], device=dev)
                dist.all_reduce(t, op=dist.ReduceOp.MAX)
                return bool(t.item() > 0.5)
        except Exception as e:  # pragma: no cover
            print(f"[deadline] warning: could not synchronize the stop flag ({e}); using the local decision", flush=True)
        return flag

    def on_train_begin(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            if self.deadline is None:
                print("[deadline] no Slurm end time found — deadline checkpointing disabled", flush=True)
            else:
                print(f"[deadline] job ends at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.deadline))} "
                      f"({(self.deadline - time.time()) / 60:.1f} min left); margin {self.margin_s:.0f} s, assumed save {self.save_s:.0f} s", flush=True)

    def on_step_begin(self, args, state, control, **kwargs):
        self._t_step = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        now = time.time()
        if self._t_step is not None:
            self.step_times.append(now - self._t_step)
            self.step_times = self.step_times[-10:]
        if control.should_save:
            self._t_save = now                       # a regular save follows: measure it in on_save
        if self.deadline is None:
            return
        stop, est_step, remaining = deadline_should_stop(now, self.deadline, self.step_times, self.save_s, self.margin_s)
        stop = self._sync_flag(stop, kwargs)
        if stop:
            if state.is_world_process_zero:
                print(f"[deadline] step {state.global_step}: {remaining / 60:.1f} min left < next step ≈{est_step:.0f} s + save "
                      f"≈{self.save_s:.0f} s + margin {self.margin_s:.0f} s — saving a checkpoint and stopping this task cleanly", flush=True)
            self._t_save = now
            control.should_save = True
            control.should_training_stop = True

    def on_save(self, args, state, control, **kwargs):
        if self._t_save is not None:
            dur = time.time() - self._t_save
            self.save_s = max(self.save_s, 1.25 * dur)
            if state.is_world_process_zero:
                print(f"[deadline] checkpoint-{state.global_step} saved in {dur:.0f} s (assumed save time now {self.save_s:.0f} s)", flush=True)
            self._t_save = None


class PeakMemory(TrainerCallback):
    """Log the peak CUDA memory of this rank (GB) at every optimizer step (`mem/peak_gb`, reset per step) and print it."""
    def on_step_begin(self, args, state, control, **kwargs):
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_step_end(self, args, state, control, **kwargs):
        import torch
        if torch.cuda.is_available() and state.is_world_process_zero:
            print(f"[mem] step {state.global_step}: peak allocated {torch.cuda.max_memory_allocated() / 1e9:.1f} GB, "
                  f"reserved {torch.cuda.max_memory_reserved() / 1e9:.1f} GB", flush=True)
