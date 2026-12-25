"""CPU test (venv_d1): MAPG round accounting and group integrity at the real geometry and real PACT row counts.

    python test_mapg_rounds.py [--quick]
A  Sampler / sharding (TRL @0f88c179 RepeatRandomSampler + accelerate 1.4 prepare_data_loader, 8 processes, per-device 1,
   accum 4, G 4, mu 12, seed 333, SamplerEpochReplay's truthful __len__), all 8 ranks, all 10800 x 4 micro-batches:
   - every global micro-batch is [a a a a b b b b]: processes 0-3 hold one prompt, 4-7 another, so MAPG's
     gather(rewards).view(-1, G) (trainer.py:850-854, gather = process order) groups exactly the 4 completions of one prompt;
   - inside a round (12 optimizer steps x 4 micro-batches) slot k of every step carries the prompts of slot k of the round's
     first step, i.e. the prompts whose rollouts sit in _buffered_inputs[k] (trainer.py:669-675);
   - 8 distinct prompts per round, 900 rounds, and (all four tasks run < 1 epoch) no prompt drawn twice.
B  Generation schedule: the REPRO's DiffuGRPOTrainer._prepare_inputs (stubbed generator) over 10800 steps generates exactly
   at global_step % 12 == 0 for all 4 slots = 3600 calls = 900 rounds; a fresh trainer resumed at every 300-step checkpoint
   regenerates on its first step only where the uninterrupted run regenerates too (round-aligned checkpoints). Counterexample
   kept for the record: resuming at the official save cadence (checkpoint-100, not a multiple of 12) inserts an extra rollout.
C  Per-rank RNG: TRL's GRPOTrainer.__init__ calls set_seed(seed, device_specific=True) after Trainer.__init__'s set_seed, so
   the 4 processes holding one prompt draw different Gumbel noise (otherwise the 4 completions of a group would be identical).
"""
import inspect
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(B, "common"))
sys.path.insert(0, os.path.join(B, "mapg", "repro"))
DATA = os.environ.get("BASELINE_DATA_DIR", os.path.join(os.environ.get("PACT_WORK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")), "baseline_data"))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from accelerate.data_loader import prepare_data_loader  # noqa: E402
from trl.trainer.grpo_trainer import RepeatRandomSampler, GRPOTrainer  # noqa: E402
import callbacks_hf  # noqa: E402
from map.trainer import DiffuGRPOTrainer  # noqa: E402

SEED, PD, NPROC, ACC, G, MU, MAX_STEPS, SAVE = 333, 1, 8, 4, 4, 12, 10800, 300


def rows(task):
    return json.load(open(os.path.join(DATA, f"{task}_train.meta.json")))["num_rows"]


def loaders(n):
    ds = list(range(n))
    out = []
    for rank in range(NPROC):
        sampler = RepeatRandomSampler(ds, mini_repeat_count=G, batch_size=PD * NPROC * ACC // G, repeat_count=MU, seed=SEED)
        dl = DataLoader(ds, batch_size=PD, sampler=sampler, collate_fn=list)
        out.append(prepare_data_loader(dl, num_processes=NPROC, process_index=rank, put_on_device=False, even_batches=True))
    return out


def part_a(task):
    n = rows(task)
    dls = loaders(n)
    its = [iter(d) for d in dls]
    micro = MAX_STEPS * ACC
    seen, problems = {}, []
    round_first = None
    for m in range(micro):
        glob = []
        for r in range(NPROC):
            b = next(its[r])  # < 1 epoch for every task: one iterator suffices (checked below)
            assert len(b) == PD
            glob.append(b[0])
        if not (len(set(glob[:4])) == 1 and len(set(glob[4:])) == 1 and glob[0] != glob[4]):
            problems.append(("group", m, glob))
        rnd, within = divmod(m, MU * ACC)
        step_in_round, slot = divmod(within, ACC)
        if within == 0:
            round_first = []
        if step_in_round == 0:
            round_first.append(tuple(glob))
            for p in (glob[0], glob[4]):
                seen[p] = seen.get(p, 0) + 1
        elif tuple(glob) != round_first[slot]:
            problems.append(("buffer-slot", m, glob, round_first[slot]))
        if len(problems) > 5:
            break
    rounds = micro // (MU * ACC)
    res = {"task": task, "rows": n, "rounds": rounds, "distinct_prompts": len(seen), "prompts_drawn": sum(seen.values()),
           "max_draws_of_one_prompt": max(seen.values()), "rounds_per_epoch": n // (PD * NPROC * ACC // G),
           "len_dataloader_truthful": len(dls[0]), "problems": problems[:5]}
    ok = (not problems and rounds == 900 and res["prompts_drawn"] == 7200 and res["max_draws_of_one_prompt"] == 1
          and res["rounds_per_epoch"] >= 900)
    return ok, res


def make_trainer(global_step):
    t = object.__new__(DiffuGRPOTrainer)
    t.control = types.SimpleNamespace(should_evaluate=False)
    t.state = types.SimpleNamespace(global_step=global_step)
    t.args = types.SimpleNamespace(gradient_accumulation_steps=ACC)
    t.num_iterations = MU
    t._step = 0
    t._buffered_inputs = [None] * ACC
    t.calls = []
    t._generate_and_score_completions = lambda inputs, t=t: (t.calls.append((t.state.global_step, inputs["slot"])) or
                                                              {"gen_at": t.state.global_step, "slot": inputs["slot"]})
    return t


def run_steps(t, start, stop):
    used = []
    for step in range(start, stop):
        t.state.global_step = step
        for slot in range(ACC):
            out = t._prepare_inputs({"slot": slot})
            assert out["slot"] == slot
            used.append((step, slot, out["gen_at"]))
            assert t._step == step * ACC + slot + 1
    return used


def part_b():
    full = make_trainer(0)
    used_full = run_steps(full, 0, MAX_STEPS)
    gens = full.calls
    ok = len(gens) == 900 * ACC and all(s % MU == 0 for s, _ in gens)
    ok &= all(gen_at == step - step % MU for step, _slot, gen_at in used_full)  # every update uses its own round's rollout
    resume_ok = True
    for ck in range(SAVE, MAX_STEPS, SAVE):
        t = make_trainer(ck)
        used = run_steps(t, ck, min(ck + 2 * MU, MAX_STEPS))
        if [c for c in t.calls] != [g for g in gens if ck <= g[0] < ck + 2 * MU]:
            resume_ok = False
        if used != [u for u in used_full if ck <= u[0] < ck + 2 * MU]:
            resume_ok = False
    t = make_trainer(100)  # official save_steps 100 (not round-aligned): extra rollout at step 100
    run_steps(t, 100, 108)
    official_extra = [c for c in t.calls if c[0] % MU]
    return ok and resume_ok, {"generation_calls": len(gens), "all_at_round_starts": all(s % MU == 0 for s, _ in gens),
                              "resume_at_every_checkpoint_identical": resume_ok, "checkpoints_tested": len(range(SAVE, MAX_STEPS, SAVE)),
                              "counterexample_resume_at_100_extra_rollouts": len(official_extra)}


def part_c():
    src = inspect.getsource(GRPOTrainer.__init__)
    i_super, i_seed = src.find("super().__init__("), src.find("set_seed(args.seed, device_specific=True)")
    from accelerate.utils import set_seed
    draws = []
    for pi in range(4):  # what each of the 4 processes holding one prompt sees after set_seed(333, device_specific=True)
        torch.manual_seed(SEED + pi)
        draws.append(torch.rand(4).tolist())
    adds = "seed += AcceleratorState().process_index" in inspect.getsource(set_seed)
    ok = 0 <= i_super < i_seed and len({tuple(d) for d in draws}) == 4 and adds
    return ok, {"trl_device_specific_seed_after_super_init": 0 <= i_super < i_seed,
                "distinct_noise_across_group_processes": len({tuple(d) for d in draws}) == 4,
                "set_seed_impl_adds_process_index": adds}


def main():
    callbacks_hf.SamplerEpochReplay()  # the real runs construct it: truthful RepeatRandomSampler.__len__
    quick = "--quick" in sys.argv
    ok = True
    for task in (["gsm8k"] if quick else ["gsm8k", "math", "countdown", "sudoku"]):
        good, res = part_a(task)
        ok &= good
        print(f"[A] {'PASS' if good else 'FAIL'} {json.dumps(res)}", flush=True)
    good, res = part_b()
    ok &= good
    print(f"[B] {'PASS' if good else 'FAIL'} {json.dumps(res)}", flush=True)
    good, res = part_c()
    ok &= good
    print(f"[C] {'PASS' if good else 'FAIL'} {json.dumps(res)}", flush=True)
    print("MAPG ROUNDS", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
