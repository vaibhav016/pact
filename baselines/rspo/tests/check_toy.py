"""Checks on the toy runs A (uninterrupted) and B (resumed) written by run_toy_tests.sh (RSPO; adapted from
baselines/d1/tests/check_toy.py, read-only there: with --G 1 (DAM, no prompt groups) the group-advantage check is skipped). Exits 1 on any failure.
  round accounting: generation only at global_step % mu == 0, accum generations per rank per round, mu*accum loss calls per
                    rank per round, checkpoints (adapter + ROUND.json) at every round boundary, nothing off-round;
  group integrity:  every generated micro-batch is G copies of ONE prompt (per_device == G), group advantages sum to 0,
                    each round draws nproc*accum distinct prompts, each epoch draws every row exactly once;
  sync:             ParamSyncGuard reported spread 0 at every check in A and B;
  resume:           B's prompts for rounds resume_round+1..rounds equal A's on every rank (across the epoch boundary),
                    B's losses equal A's, and the final adapters of A and B are identical.
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict


def load(prefix, nproc):
    return {r: [json.loads(l) for l in open(f"{prefix}.rank{r}.jsonl")] for r in range(nproc)}


def main():
    ap = argparse.ArgumentParser()
    for k in ("mu", "rounds", "resume_round", "accum", "nproc", "G"):
        ap.add_argument(f"--{k}", type=int, required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--rows", type=int, default=8)
    a = ap.parse_args()
    W, mu, acc, npr, G = a.work, a.mu, a.accum, a.nproc, a.G
    ok, notes = True, []

    def check(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS " if cond else "FAIL ") + msg, flush=True)

    for tag in ("A", "B"):
        log = open(os.path.join(W, f"{tag}.log")).read()
        spreads = re.findall(r"rank spread=([0-9.e+-]+)", log)
        check(spreads and all(float(s) == 0.0 for s in spreads), f"{tag}: ParamSyncGuard spread 0 at all {len(spreads)} checks")
        check("Traceback" not in log, f"{tag}: no traceback in the training log")
        rg = re.search(r"\[RoundGuard\] mu=(\d+) max_steps=(\d+) -> (\d+) rollout rounds", log)
        check(rg and int(rg.group(3)) == a.rounds, f"{tag}: RoundGuard reports {rg.group(3) if rg else '?'} rounds")

    A = load(os.path.join(W, "A"), npr)
    pps_round = npr * acc  # prompts per round (per_device == G -> one prompt per micro-batch)
    epoch_rounds = a.rows // pps_round
    by_round = defaultdict(list)
    for r in range(npr):
        gens = [e for e in A[r] if e["ev"] == "gen"]
        losses = [e for e in A[r] if e["ev"] == "loss"]
        check(all(e["global_step"] % mu == 0 for e in gens), f"A rank {r}: generation only at round starts (global_step % mu == 0)")
        cnt = defaultdict(int)
        for e in gens:
            cnt[e["global_step"] // mu] += 1
        check(sorted(cnt) == list(range(a.rounds)) and set(cnt.values()) == {acc},
              f"A rank {r}: {acc} generations per round in every one of {a.rounds} rounds ({dict(cnt)})")
        check(len(losses) == a.rounds * mu * acc, f"A rank {r}: {len(losses)} loss calls = rounds*mu*accum = {a.rounds * mu * acc}")
        itr = [e["itr"] for e in losses[: mu * acc]]
        notes.append(f"rank {r} round-1 iteration-index sequence (self._step % mu at compute_loss): {itr}")
        for e in gens:
            by_round[e["global_step"] // mu].append(e["q"][0])
        check(all(len(e["q"]) == G and len(set(e["q"])) == 1 for e in gens), f"A rank {r}: every micro-batch is {G} copies of one prompt")
        G > 1 and check(all(abs(sum(e["adv"])) < 1e-4 for e in gens), f"A rank {r}: every group's advantages sum to 0 (rewards - group mean)")
    check(all(len(set(v)) == pps_round for v in by_round.values()),
          f"A: each round draws {pps_round} distinct prompts across ranks")
    for ep in range(a.rounds // epoch_rounds):
        qs = [q for rd in range(ep * epoch_rounds, (ep + 1) * epoch_rounds) for q in by_round[rd]]
        check(len(qs) == a.rows and len(set(qs)) == a.rows, f"A: epoch {ep} draws each of the {a.rows} rows exactly once")
    if a.rounds // epoch_rounds >= 2:
        e0 = [by_round[rd] for rd in range(epoch_rounds)]
        e1 = [by_round[rd] for rd in range(epoch_rounds, 2 * epoch_rounds)]
        check(e0 != e1, "A: epoch 1 uses a different permutation than epoch 0")

    for s in range(mu, a.rounds * mu + 1, mu):
        ck = os.path.join(W, "A", f"checkpoint-{s}")
        good = all(os.path.exists(os.path.join(ck, f)) for f in ("ROUND.json", "adapter_model.safetensors", "adapter_config.json",
                                                                "trainer_state.json"))
        check(good, f"A: checkpoint-{s} complete (adapter, adapter_config, trainer_state, ROUND.json)")
    off = [p for p in glob.glob(os.path.join(W, "A", "checkpoint-*")) if int(p.rsplit("-", 1)[1]) % mu]
    check(not off, "A: no off-round checkpoint")

    Bl = load(os.path.join(W, "B"), npr)
    start = a.resume_round * mu
    for r in range(npr):
        ga = [(e["global_step"], e["q"]) for e in A[r] if e["ev"] == "gen" and e["global_step"] >= start]
        gb = [(e["global_step"], e["q"]) for e in Bl[r] if e["ev"] == "gen"]
        check(ga == gb and len(gb) == (a.rounds - a.resume_round) * acc,
              f"B rank {r}: prompts of rounds {a.resume_round + 1}-{a.rounds} identical to A ({len(gb)} generations)")
        la = [(e["global_step"], e["_step"], e["loss"]) for e in A[r] if e["ev"] == "loss" and e["global_step"] >= start]
        lb = [(e["global_step"], e["loss"]) for e in Bl[r] if e["ev"] == "loss"]
        same = [x[0] for x in la] == [x[0] for x in lb] and max(abs(x[2] - y[1]) for x, y in zip(la, lb)) == 0.0
        check(same, f"B rank {r}: {len(lb)} losses after the resume equal A's bit for bit"
              + ("" if same else f" (max |diff| {max(abs(x[2] - y[1]) for x, y in zip(la, lb)):.3e})"))
        ia = [e["itr"] for e in A[r] if e["ev"] == "loss" and e["global_step"] >= start]
        ib = [e["itr"] for e in Bl[r] if e["ev"] == "loss"]
        check(ia == ib, f"B rank {r}: iteration indices (mask-seed selection) after the resume equal A's")
    from safetensors.torch import load_file
    fa = load_file(os.path.join(W, "A", f"checkpoint-{a.rounds * mu}", "adapter_model.safetensors"))
    fb = load_file(os.path.join(W, "B", f"checkpoint-{a.rounds * mu}", "adapter_model.safetensors"))
    md = max((fa[k].double() - fb[k].double()).abs().max().item() for k in fa)
    check(fa.keys() == fb.keys() and md == 0.0, f"final adapters A vs B: {len(fa)} tensors, max |diff| {md:.3e}")
    blog = open(os.path.join(W, "B.log")).read()
    check(re.search(r"\[SamplerEpochReplay\] epoch 1 \(global_step %d" % start, blog) is not None,
          "B: SamplerEpochReplay re-entered epoch 1 at the resume step")
    check(re.search(r"\[SamplerEpochReplay\] epoch 2 \(global_step %d" % (2 * epoch_rounds * mu), blog) is not None,
          "B: SamplerEpochReplay advanced to epoch 2 at its boundary")
    for n in notes:
        print("NOTE", n)
    print("TOY CHECKS", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
