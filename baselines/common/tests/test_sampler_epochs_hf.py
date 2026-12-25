"""CPU test (venv_d1): prompt order under transformers 4.49's epoch/skip loop at the REAL dataset sizes and geometries.
    python test_sampler_epochs_hf.py [--quick] [case ...]

For each method x task geometry, the micro-batch sequence of one rank is built three ways with accelerate 1.4's real
wrappers around TRL's RepeatRandomSampler:
  official   uninterrupted, TRL's own __len__, no callback: the iterator of each epoch runs to exhaustion.
  ours       HF 4.49's arithmetic (steps/epoch = len(dl) // accum, epochs_trained = gs // spe, skip (gs % spe) * accum
             batches) with SamplerEpochReplay (truthful __len__), started fresh at global step `resume` (0 = uninterrupted);
             the tail from micro-step resume*accum must equal official's.
  buggy      the same loop with TRL's __len__ and the replay without the length fix (the pre-2026-09-14 state), to show the
             test can fail where the verifier said it fails.
Loop mirrors trainer.py:2418-2530 and set_initial_training_values:5216-5241 of transformers 4.49.0.
"""
import os
import sys
import types

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from torch.utils.data import DataLoader
from accelerate.data_loader import prepare_data_loader, skip_first_batches
from trl.trainer.grpo_trainer import RepeatRandomSampler

ORIG_LEN = RepeatRandomSampler.__len__
import callbacks_hf  # noqa: E402

SEED = 333
# name: (rows, per_device, nproc, accum, G, mu, max_steps)
CASES = {
    "spg_gsm8k": (7473, 6, 8, 2, 6, 4, 3600),
    "spg_math": (7496, 6, 8, 2, 6, 4, 3600),
    "spg_countdown": (9949, 6, 8, 2, 6, 4, 3600),
    "spg_sudoku": (20000, 3, 8, 4, 6, 4, 3600),
    "wd1_gsm8k": (7473, 6, 4, 2, 6, 12, 10800),
    "wd1_math": (7496, 6, 4, 2, 6, 12, 10800),
    "wd1_countdown": (9949, 6, 4, 2, 6, 12, 10800),
    "wd1_sudoku": (20000, 6, 4, 2, 6, 8, 7200),
    "dmpo_gsm8k": (7473, 4, 8, 2, 16, 8, 7200),
    "dmpo_math": (7496, 4, 8, 2, 16, 8, 7200),
    "dmpo_countdown": (9949, 4, 8, 2, 16, 8, 7200),
    "dmpo_sudoku": (20000, 4, 8, 2, 16, 8, 7200),
}


def make_loader(n, pd, nproc, acc, g, mu, rank):
    ds = list(range(n))
    sampler = RepeatRandomSampler(ds, mini_repeat_count=g, batch_size=pd * nproc * acc // g, repeat_count=mu, seed=SEED)
    dl = DataLoader(ds, batch_size=pd, sampler=sampler, collate_fn=list)  # index order only; no tensor collation
    return prepare_data_loader(dl, num_processes=nproc, process_index=rank, put_on_device=False, even_batches=True)


def official(case, rank):
    n, pd, nproc, acc, g, mu, max_steps = case
    RepeatRandomSampler.__len__ = ORIG_LEN
    dl = make_loader(n, pd, nproc, acc, g, mu, rank)
    seq = []
    while len(seq) < max_steps * acc:
        seq += [tuple(b) for b in dl]
    return seq[: max_steps * acc]


class _BuggyReplay(callbacks_hf.SamplerEpochReplay):
    def __init__(self):  # the pre-fix callback: no length fix, no length check
        pass

    def on_epoch_begin(self, args, state, control, train_dataloader=None, **kw):
        import torch
        sampler = callbacks_hf._find_repeat_sampler(state.train_dataloader)
        spe = max(len(state.train_dataloader) // args.gradient_accumulation_steps, 1)
        sampler.generator.manual_seed(sampler.seed)
        for _ in range(state.global_step // spe):
            torch.randperm(sampler.num_samples, generator=sampler.generator)


def hf_loop(case, rank, resume, fixed):
    n, pd, nproc, acc, g, mu, max_steps = case
    if fixed:
        cb = callbacks_hf.SamplerEpochReplay()
    else:
        RepeatRandomSampler.__len__ = ORIG_LEN
        cb = _BuggyReplay()
    dl = make_loader(n, pd, nproc, acc, g, mu, rank)
    args = types.SimpleNamespace(gradient_accumulation_steps=acc)
    spe = max(len(dl) // acc, 1)
    num_train_epochs = max_steps // spe + int(max_steps % spe > 0)
    epochs_trained = resume // spe
    skip = (resume % spe) * acc
    state = types.SimpleNamespace(global_step=resume, train_dataloader=dl)
    seq, micro = [], 0
    for epoch in range(epochs_trained, num_train_epochs):
        cb.on_epoch_begin(args, state, None, train_dataloader=None)
        it = skip_first_batches(dl, skip) if skip else dl
        skip = 0
        got = 0
        for b in it:
            if b is None:  # accelerate's SkipDataLoader past the end yields None -> the trainer crashes on it
                return seq, f"None-batch@{state.global_step}"
            got += 1
            seq.append(tuple(b))
            micro += 1
            if micro % acc == 0:
                state.global_step += 1
                if state.global_step >= max_steps:
                    return seq, "ok"
        if got == 0:  # trainer.py: "There seems not to be a single sample in your epoch_iterator" -> training stops
            return seq, f"stopped-empty-epoch@{state.global_step}"
    return seq, f"ran-out@{state.global_step}"


def resume_points(case, quick):
    n, pd, nproc, acc, g, mu, max_steps = case
    b = pd * nproc * acc // g
    real = (n // b) * b * g * mu // (pd * nproc) // acc          # true optimizer steps per epoch
    RepeatRandomSampler.__len__ = ORIG_LEN
    over = len(make_loader(n, pd, nproc, acc, g, mu, 0)) // acc   # what HF computes from TRL's __len__
    pts = {0, max_steps - mu}
    for e in range(1, max_steps // real + 1):
        for s in (e * real, e * over):
            for d in (-2 * mu, -mu, 0, mu, 2 * mu):
                v = s + d - (s + d) % mu
                if 0 < v < max_steps:
                    pts.add(v)
    if not quick:
        pts |= {v - v % mu for v in (1000, 2000, 3000, max_steps // 2) if 0 < v < max_steps}
    return real, over, sorted(pts)


def main():
    quick = "--quick" in sys.argv
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    ok = True
    for name, case in CASES.items():
        if only and name not in only:
            continue
        nproc = case[2]
        real, over, pts = resume_points(case, quick)
        for rank in (0, nproc - 1):
            off = official(case, rank)
            acc = case[3]
            bad, bug_bad = [], []
            for r in pts:
                seq, status = hf_loop(case, rank, r, fixed=True)
                if status != "ok" or seq != off[r * acc:]:
                    bad.append((r, status))
                bseq, bstatus = hf_loop(case, rank, r, fixed=False)
                if bstatus != "ok" or bseq != off[r * acc:]:
                    bug_bad.append((r, bstatus))
            ok &= not bad
            print(f"{name:15s} rank {rank}: steps/epoch real {real} TRL-len {over}; {len(pts)} start points; "
                  f"fixed mismatches {bad or 0}; pre-fix mismatches {len(bug_bad)} {bug_bad[:3]}", flush=True)
    RepeatRandomSampler.__len__ = ORIG_LEN
    print("SAMPLER EPOCHS HF", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
