"""CPU tests on a tiny 2-layer LLaDA from the pinned modeling_llada.py (venv_d1; one step in PACT's main venv).

    python test_mapg_tiny.py <workdir>
1 LOSS PARITY  upstream vs repro: the same rollout (generate + _generate_and_score_completions) and the same compute_loss /
               backward through each tree's own map/config.py + map/trainer.py -> inputs, loss and every LoRA gradient
               bitwise equal. (trainer.py, policy_losses.py, position_likelihood.py are also checked byte-identical.)
2 GRAD SYNC    torchrun 2 x gloo, per-device 1, G=2 (each group spans both ranks, as in the research runs): DDP-averaged gradients ==
               (g_rank0 + g_rank1) / 2 from single-process replays of each rank's inputs, bitwise; both ranks identical; every
               LoRA tensor's .grad is populated on every rank (no rank-local graph cut). Run twice: with the official clips
               (a sequence whose GSPO ratio leaves the 3e-4/4e-4 band legitimately has zero gradient: the no-grad old
               log-probs are taken in train mode, LoRA dropout active, as in the real Trainer) and without clipping (both
               ranks nonzero, so the average is a real two-term average).
3 EVAL LOAD    the adapter written by PeftModel.save_pretrained (what HF Trainer._save writes) loads in PACT's main venv
               with agrpo/eval.py's call PeftModel.from_pretrained and reproduces the training venv's logits.
"""
import hashlib
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.abspath(os.path.join(HERE, ".."))
UP, RE = os.path.join(M, "upstream"), os.path.join(M, "repro")


def sh(cmd, env=None):
    print("$", cmd, flush=True)
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, env=env)
    out = "\n".join(l for l in (r.stdout + r.stderr).splitlines() if l.startswith(("[tiny]", "[eval-load]", "EVAL LOAD", "Traceback"))
                    or "Error" in l)
    print(out, flush=True)
    if r.returncode:
        print((r.stdout + r.stderr)[-4000:])
        raise SystemExit(f"command failed: {cmd}")


def same(a, b, path=""):
    if isinstance(a, dict):
        return set(a) == set(b) and all(same(a[k], b[k], f"{path}.{k}") for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y, path) for x, y in zip(a, b))
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    return a == b


def main():
    w = sys.argv[1]
    os.makedirs(w, exist_ok=True)
    ok = True
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    ident = {f: sha(os.path.join(UP, "map", f)) == sha(os.path.join(RE, "map", f))
             for f in ("trainer.py", "policy_losses.py", "position_likelihood.py", "reward_func.py", "math500_utils.py", "data_utils.py")}
    print(f"[1] byte-identical algorithm files upstream vs repro: {ident}")
    ok &= all(ident.values())
    py = sys.executable
    sh(f"cd {HERE} && {py} _tiny_mapg_run.py --root {UP} --out {w}/up --mode single")
    sh(f"cd {HERE} && {py} _tiny_mapg_run.py --root {RE} --out {w}/re --mode single")
    u, r = torch.load(f"{w}/up/single.pt", weights_only=False), torch.load(f"{w}/re/single.pt", weights_only=False)
    p1 = same(u["inputs"], r["inputs"]) and torch.equal(u["loss"], r["loss"]) and same(u["grads"], r["grads"])
    nz = sum(int(g.abs().sum() > 0) for g in r["grads"].values())
    print(f"[1] LOSS PARITY {'PASS' if p1 else 'FAIL'}: loss upstream {u['loss'].item():.10e} repro {r['loss'].item():.10e}; "
          f"inputs/loss/{len(r['grads'])} grads bitwise equal = {p1}; nonzero grads {nz}/{len(r['grads'])}; "
          f"position loss logged = {'position/policy_loss' in r['metrics']}")
    ok &= p1 and nz == len(r["grads"])

    port = 29500 + os.getpid() % 2000
    for variant, flag in (("official clips 3e-4/4e-4", ""), ("no clipping", " --noclip")):
        d = f"{w}/ddp{'_noclip' if flag else ''}"
        sh(f"cd {HERE} && {os.path.join(os.path.dirname(py), 'torchrun')} --nproc_per_node 2 --master_port {port} "
           f"_tiny_mapg_run.py --root {RE} --out {d} --mode ddp{flag}")
        port += 1
        for k in (0, 1):
            sh(f"cd {HERE} && {py} _tiny_mapg_run.py --root {RE} --out {d} --mode replay --rank {k}{flag}")
        d0, d1 = (torch.load(f"{d}/ddp_rank{k}.pt", weights_only=False) for k in (0, 1))
        g0, g1 = (torch.load(f"{d}/replay_rank{k}.pt", weights_only=False) for k in (0, 1))
        ranks_equal = same(d0["grads"], d1["grads"])
        hand = {n: (g0["grads"][n] + g1["grads"][n]) / 2 for n in g0["grads"]}
        exact = same(d0["grads"], hand)
        maxd = max((d0["grads"][n] - hand[n]).abs().max().item() for n in hand)
        n_lora = len(hand)
        populated = min(len(x["grads"]) for x in (g0, g1)) == n_lora  # every LoRA tensor reached by backward on every rank
        nz = [sum(int(g.abs().sum() > 0) for g in x["grads"].values()) for x in (g0, g1)]
        adv = [d0["inputs"]["advantages"].tolist(), d1["inputs"]["advantages"].tolist()]
        differ = not torch.equal(d0["inputs"]["completion_ids"], d1["inputs"]["completion_ids"])
        p2 = ranks_equal and exact and populated and differ and max(nz) == n_lora and (not flag or min(nz) == n_lora)
        print(f"[2] GRAD SYNC ({variant}) {'PASS' if p2 else 'FAIL'}: DDP grads rank0 == rank1 {ranks_equal}; DDP == (g0+g1)/2 "
              f"bitwise {exact} (max |diff| {maxd:.3e}); LoRA grads populated on both ranks {populated} ({n_lora} tensors); "
              f"nonzero per rank {nz}; group completions differ across ranks {differ}; advantages per rank {adv}; "
              f"token GSPO ratio / clipped per rank {[(x['metrics'].get('policy/gspo_partial/importance_ratio_mean'), x['metrics'].get('policy/gspo_partial/clipped_fraction')) for x in (g0, g1)]}")
        ok &= p2

    main_env = os.environ.get("PACT_ENV_ACTIVATE", "")  # activate script of the PACT stack (requirements.txt); empty = current env
    sh((f"source {main_env} >/dev/null 2>&1 && " if main_env else "") + f"cd {HERE} && python _tiny_eval_load.py {w}/re")
    print("MAPG TINY", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
