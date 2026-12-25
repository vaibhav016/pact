"""CPU test (venv_d1): SamplerEpochReplay reproduces TRL's uninterrupted per-epoch permutations after a resume, and finds the
sampler under accelerate's real wrappers (DataLoaderShard -> BatchSamplerShard -> BatchSampler -> RepeatRandomSampler, and the
SkipDataLoader created by skip_first_batches on resume).
    python test_sampler_replay.py
"""
import os
import sys
import types

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import torch
from torch.utils.data import DataLoader
from accelerate.data_loader import prepare_data_loader, skip_first_batches
from trl.trainer.grpo_trainer import RepeatRandomSampler
from callbacks_hf import SamplerEpochReplay, _find_repeat_sampler

N, G, PD, NPROC, ACC, MU, SEED = 32, 6, 6, 8, 2, 4, 333   # SPG geometry, 32 rows -> 2 rounds per epoch


def make_loader(rank):
    ds = list(range(N))
    sampler = RepeatRandomSampler(ds, mini_repeat_count=G, batch_size=PD * NPROC * ACC // G, repeat_count=MU, seed=SEED)
    dl = DataLoader(ds, batch_size=PD, sampler=sampler)
    return prepare_data_loader(dl, num_processes=NPROC, process_index=rank, put_on_device=False, even_batches=True)


def epoch_batches(dl, skip=0):
    it = skip_first_batches(dl, skip) if skip else dl
    return [tuple(int(x) for x in b) for b in it]


def main():
    cb = SamplerEpochReplay()
    args = types.SimpleNamespace(gradient_accumulation_steps=ACC)
    ok = True
    for rank in (0, 5):
        # uninterrupted: 3 epochs through one process, callback at each epoch start (as HF calls on_epoch_begin)
        dl = make_loader(rank)
        steps_per_epoch = len(dl) // ACC
        ref, gstep = [], 0
        for epoch in range(3):
            st = types.SimpleNamespace(global_step=gstep, train_dataloader=dl)
            cb.on_epoch_begin(args, st, None, train_dataloader=None)
            b = epoch_batches(dl)
            ref.append(b)
            gstep += len(b) // ACC
        # uninterrupted without the callback must equal the official sequence (callback is a no-op there)
        dl0 = make_loader(rank)
        off = [epoch_batches(dl0) for _ in range(3)]
        same_official = off == ref
        # resume: a fresh process starts at global_step = steps_per_epoch + 2 (inside epoch 1)
        dl2 = make_loader(rank)
        resume_step = steps_per_epoch + 2
        st = types.SimpleNamespace(global_step=resume_step, train_dataloader=dl2)
        assert _find_repeat_sampler(dl2) is not None
        cb.on_epoch_begin(args, st, None, train_dataloader=None)
        skipped = 2 * ACC
        e1 = epoch_batches(dl2, skip=skipped)
        st.global_step = 2 * steps_per_epoch
        cb.on_epoch_begin(args, st, None, train_dataloader=None)
        e2 = epoch_batches(dl2)
        # without the callback (the bug): epoch 0's permutation again
        dl3 = make_loader(rank)
        bug = epoch_batches(dl3, skip=skipped)
        r_ok = same_official and e1 == ref[1][skipped:] and e2 == ref[2] and bug != ref[1][skipped:]
        print(f"rank {rank}: steps/epoch {steps_per_epoch}; callback==official uninterrupted: {same_official}; "
              f"resumed epoch1 tail matches: {e1 == ref[1][skipped:]}; epoch2 matches: {e2 == ref[2]}; "
              f"without callback differs (bug reproduced): {bug != ref[1][skipped:]}")
        ok &= r_ok
    print("SAMPLER REPLAY", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
