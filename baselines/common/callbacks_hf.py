"""Runtime guards for the HF-Trainer baselines (SPG, wd1, DMPO; transformers 4.49). Callbacks only — no trainer code edited.

ParamSyncGuard: all ranks must hold identical trainable weights (a replica that silently stops averaging gradients —
    the TraFL no_sync bug of 2026-09-09 — shows up here). Checked at steps 1, 2, every `every` steps, at every save and at
    train end: float64 (sum, sum of squares) of all trainable parameters, all-gathered; raises on any spread.
RoundGuard: 900 rollout rounds = 900 * mu optimizer steps; a checkpoint must sit on a round boundary (global_step % mu == 0),
    otherwise a resume inserts a partial round (DMPO) or crashes (SPG/wd1). Raises at save time if violated, and checks
    that args.max_steps and args.save_steps are multiples of mu.
"""
import json
import os

import torch
import torch.distributed as dist
from transformers import TrainerCallback


def _trainable_checksum(model):
    s = torch.zeros(2, dtype=torch.float64, device=next(model.parameters()).device)
    for p in model.parameters():
        if p.requires_grad:
            d = p.detach().double()
            s[0] += d.sum()
            s[1] += (d * d).sum()
    return s


class ParamSyncGuard(TrainerCallback):
    def __init__(self, every=25):
        self.every = every

    def _check(self, model, step, tag):
        if model is None or not (dist.is_available() and dist.is_initialized()):
            return
        s = _trainable_checksum(model)
        allv = [torch.zeros_like(s) for _ in range(dist.get_world_size())]
        dist.all_gather(allv, s)
        allv = torch.stack(allv)
        spread = (allv.max(0).values - allv.min(0).values).abs().max().item()
        cuda = torch.cuda.is_available()
        peak = torch.tensor([torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0,
                             torch.cuda.max_memory_reserved() / 2**30 if cuda else 0.0], dtype=torch.float64, device=s.device)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)  # every rank participates
        if dist.get_rank() == 0:
            print(f"[ParamSyncGuard] step {step} ({tag}): trainable sum={allv[0, 0].item():.10e} sumsq={allv[0, 1].item():.10e} "
                  f"rank spread={spread:.3e} | max GPU memory allocated (any rank) {peak[0].item():.1f} GiB, "
                  f"reserved (any rank) {peak[1].item():.1f} GiB", flush=True)
        if spread != 0.0:
            raise RuntimeError(f"[ParamSyncGuard] ranks disagree on trainable parameters at step {step}: spread {spread}")

    def on_step_end(self, args, state, control, model=None, **kw):
        if state.global_step in (1, 2) or state.global_step % self.every == 0:
            self._check(model, state.global_step, "step")

    def on_save(self, args, state, control, model=None, **kw):
        self._check(model, state.global_step, "save")

    def on_train_end(self, args, state, control, model=None, **kw):
        self._check(model, state.global_step, "end")


class RoundGuard(TrainerCallback):
    def __init__(self, mu, rounds_target=900):
        self.mu = int(mu)
        self.rounds_target = rounds_target

    def on_train_begin(self, args, state, control, **kw):
        if args.max_steps % self.mu or args.save_steps % self.mu:
            raise RuntimeError(f"[RoundGuard] max_steps={args.max_steps} / save_steps={args.save_steps} not multiples of mu={self.mu}")
        rounds = args.max_steps // self.mu
        smoke = os.environ.get("BASELINE_SMOKE") == "1"
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[RoundGuard] mu={self.mu} max_steps={args.max_steps} -> {rounds} rollout rounds "
                  f"({'SMOKE override' if smoke else 'full run'}; full-run target {self.rounds_target} rounds = "
                  f"{self.rounds_target * self.mu} steps); save every {args.save_steps // self.mu} rounds; "
                  f"effective warmup {args.get_warmup_steps(args.max_steps)} steps (warmup_steps={args.warmup_steps}, "
                  f"warmup_ratio={args.warmup_ratio})", flush=True)
        if not smoke and rounds != self.rounds_target:  # raised on every rank (no rank left waiting in a collective)
            raise RuntimeError(f"[RoundGuard] full run must be {self.rounds_target} rounds, got {rounds}")

    def on_save(self, args, state, control, **kw):
        if state.global_step % self.mu:
            raise RuntimeError(f"[RoundGuard] checkpoint at step {state.global_step} is not on a round boundary (mu={self.mu})")
        if int(os.environ.get("RANK", "0")) == 0:
            ck = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            os.makedirs(ck, exist_ok=True)
            with open(os.path.join(ck, "ROUND.json"), "w") as f:
                json.dump({"global_step": state.global_step, "mu": self.mu, "round": state.global_step // self.mu}, f)


def _slurm_deadline_epoch():
    """End time of the current Slurm job (epoch seconds), or None outside Slurm."""
    import subprocess
    import time as _time
    jid = os.environ.get("SLURM_JOB_ID")
    if not jid:
        return None
    try:
        out = subprocess.check_output(["scontrol", "show", "job", jid], text=True, timeout=30)
        for tok in out.split():
            if tok.startswith("EndTime="):
                return _time.mktime(_time.strptime(tok.split("=", 1)[1], "%Y-%m-%dT%H:%M:%S"))
    except Exception as e:  # pragma: no cover
        print(f"[RoundAlignedDeadline] could not read the Slurm end time: {e}", flush=True)
    return None


class RoundAlignedDeadline(TrainerCallback):
    """≤2 h Slurm chunks: save a checkpoint and stop cleanly before the job's time limit — ONLY at a rollout-round boundary
    (global_step % mu == 0), because a checkpoint inside a round breaks the round accounting on resume.
    Decision (identical on every rank via all_reduce MAX): stop at the end of round r iff
        1.10 * max(round durations so far in this chunk, excluding its first round) + save time + margin  >  time left.
    The max runs over the whole chunk, not a recent window: MATH round times vary with the longest prompt in the round.
    Adapted from PACT's agrpo/ckpt_callbacks.py DeadlineCheckpoint (step-based) to round boundaries."""

    def __init__(self, mu, margin_s=180.0, default_save_s=150.0):
        import time as _time
        self.mu = int(mu)
        self.deadline = _slurm_deadline_epoch()
        self.margin_s, self.save_s = float(margin_s), float(default_save_s)
        self.round_times, self._t_round, self._t_save = [], None, None
        self._time = _time

    def on_train_begin(self, args, state, control, **kw):
        self._t_round = self._time.time()
        fake = os.environ.get("BASELINE_FAKE_DEADLINE_S")
        if fake is not None:  # TEST-ONLY: pretend the job ends `fake` seconds after training starts
            if os.environ.get("BASELINE_SMOKE") != "1":
                raise RuntimeError("[RoundAlignedDeadline] BASELINE_FAKE_DEADLINE_S is test-only (requires BASELINE_SMOKE=1)")
            self.deadline = self._t_round + float(fake)
        if int(os.environ.get("RANK", "0")) == 0:
            left = None if self.deadline is None else (self.deadline - self._time.time()) / 60
            print(f"[RoundAlignedDeadline] mu={self.mu}; job time left {left if left is None else round(left, 1)} min; "
                  f"margin {self.margin_s:.0f} s, assumed save {self.save_s:.0f} s", flush=True)

    def on_step_end(self, args, state, control, **kw):
        if state.global_step % self.mu:
            return
        now = self._time.time()
        if self._t_round is not None:
            self.round_times.append(now - self._t_round)
        self._t_round = now
        if control.should_save:
            self._t_save = now
        stop = False
        # the chunk's first round carries start-up and resume-skip time; leave it out once later rounds exist
        est = 1.10 * max(self.round_times[1:] or self.round_times) if self.round_times else 0.0
        if self.deadline is not None and self.round_times:
            stop = est + self.save_s + self.margin_s > self.deadline - now
        if dist.is_available() and dist.is_initialized():
            t = torch.tensor([1.0 if stop else 0.0], device=torch.device("cuda", torch.cuda.current_device())
                             if torch.cuda.is_available() else "cpu")
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            stop = bool(t.item() > 0.5)
        if stop:
            if int(os.environ.get("RANK", "0")) == 0:
                print(f"[RoundAlignedDeadline] step {state.global_step} (round {state.global_step // self.mu}): "
                      f"{(self.deadline - now) / 60:.1f} min left < next round ≈{est:.0f} s + save "
                      f"≈{self.save_s:.0f} s + margin {self.margin_s:.0f} s — saving and stopping this chunk", flush=True)
            self._t_save = now
            control.should_save = True
            control.should_training_stop = True

    def on_save(self, args, state, control, **kw):
        if self._t_save is not None:
            dur = self._time.time() - self._t_save
            self.save_s = max(self.save_s, 1.25 * dur)
            self._t_save = None
            self._t_round = self._time.time()  # the save is not part of the next round's duration


def _find_repeat_sampler(dataloader):
    """Walk accelerate's wrappers (DataLoaderShard / SkipDataLoader -> BatchSamplerShard / SkipBatchSampler -> BatchSampler)
    down to TRL's RepeatRandomSampler."""
    obj, seen = dataloader, 0
    for _ in range(8):
        if obj is None:
            return None
        if type(obj).__name__ == "RepeatRandomSampler":
            return obj
        nxt = None
        for attr in ("batch_sampler", "sampler"):
            cand = getattr(obj, attr, None)
            if cand is not None and cand is not obj:
                nxt = cand
                break
        obj = nxt
    return None


def _truthful_repeat_sampler_len(self):
    """Indices RepeatRandomSampler.__iter__ really yields: it drops the incomplete last chunk of `batch_size` prompts."""
    return (self.num_samples // self.batch_size) * self.batch_size * self.mini_repeat_count * self.repeat_count


class SamplerEpochReplay(TrainerCallback):
    """Keep TRL's per-epoch prompt permutation identical across ≤2 h resumes (verifier finding 2026-09-13).
    TRL @0f88c179 RepeatRandomSampler seeds a private torch.Generator once and draws one randperm per epoch (per __iter__).
    accelerate 1.4 does not forward set_epoch to it (BatchSamplerShard has no `.sampler`), and transformers 4.49 does not
    replay skipped epochs, so a process that resumes inside epoch e>0 would draw epoch 0's permutation again.
    At the start of every epoch this re-seeds the generator with the sampler's seed and discards e permutations, so the
    next __iter__ yields exactly the (e+1)-th permutation of an uninterrupted run. In an uninterrupted run this reproduces
    the official sequence bit for bit (it replays the same draws); it only matters after a resume in epoch >= 1.

    Epoch length (verifier finding 2026-09-14): TRL's __len__ returns num_samples * G * mu, but __iter__ drops the last
    num_samples % batch_size prompts, so HF over-counts steps per epoch whenever that remainder is nonzero (SPG MATH 1874 vs
    1872 real, Countdown 2487 vs 2484). HF then skips the wrong number of batches on resume, the epoch index computed here
    is wrong from the real epoch-1 start, and a resume at the real epoch end crash-loops. The constructor therefore replaces
    __len__ with the count __iter__ really yields. This changes no batch of an uninterrupted run (HF's epoch loop runs the
    iterator to exhaustion either way, and each round is accum * mu micro-batches, so the grouping is unchanged), and it
    leaves every GSM8K geometry's steps per epoch unchanged."""

    def __init__(self):
        from trl.trainer.grpo_trainer import RepeatRandomSampler
        if RepeatRandomSampler.__len__ is not _truthful_repeat_sampler_len:
            RepeatRandomSampler.__len__ = _truthful_repeat_sampler_len
        if int(os.environ.get("RANK", "0")) == 0:
            print("[SamplerEpochReplay] RepeatRandomSampler.__len__ -> (num_samples // batch_size) * batch_size * G * mu",
                  flush=True)

    def on_epoch_begin(self, args, state, control, train_dataloader=None, **kw):
        # transformers 4.49 never sets CallbackHandler.train_dataloader (the kwarg arrives as None); the prepared dataloader is
        # stored on the state by TrainerState.init_training_references (trainer.py:2446).
        train_dataloader = train_dataloader if train_dataloader is not None else getattr(state, "train_dataloader", None)
        sampler = _find_repeat_sampler(train_dataloader)
        if sampler is None:
            raise RuntimeError("[SamplerEpochReplay] could not find TRL's RepeatRandomSampler under the train dataloader")
        if sampler.seed is None:
            raise RuntimeError("[SamplerEpochReplay] RepeatRandomSampler has no seed; replay impossible")
        if len(sampler) != _truthful_repeat_sampler_len(sampler):
            raise RuntimeError("[SamplerEpochReplay] RepeatRandomSampler.__len__ is not the truthful count")
        steps_per_epoch = max(len(train_dataloader) // args.gradient_accumulation_steps, 1)
        epoch = state.global_step // steps_per_epoch
        sampler.generator.manual_seed(sampler.seed)
        for _ in range(epoch):
            torch.randperm(sampler.num_samples, generator=sampler.generator)
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[SamplerEpochReplay] epoch {epoch} (global_step {state.global_step}, {steps_per_epoch} steps/epoch): "
                  f"sampler generator re-seeded to {sampler.seed} and advanced by {epoch} permutation(s)", flush=True)
