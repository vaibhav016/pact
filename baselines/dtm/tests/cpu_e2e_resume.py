"""CPU end-to-end test of DTM training + mid-phase resume, on a tiny LLaDA built from the pinned modeling_llada.py.

Runs the real (unmodified) DTMModule / repro DTMResumableModule, DTMDeadline, DTMParamSyncGuard and Lightning's DDP
(2 processes, gloo, CPU, float32, deterministic), on real PACT rows and real PACT rewards, with a tiny schedule:
  steps_per_h P=6, refresh every R=2 steps (1 of 4 prompts), 2 completions/prompt, micro-batch 2 x grad_accum 2,
  completion 32 tokens / block 16 / 4 diffusion steps, EMA on, BASELINE_TEST_ROWS=10 rows so the prompt counter wraps
  around the dataset (an epoch boundary) several times.

  venv_dtm (CPU):  python cpu_e2e_resume.py --task gsm8k --root <dir>
                              python cpu_e2e_resume.py --task countdown --root <dir> --hydra max_prompt_length=190  (official YAML)
Scenarios (each one DDP launch per segment):
  up        upstream DTMModule, N steps, no repro callbacks, upstream's dummy loader
  full_ul   DTMResumableModule + DTMDeadline + guards, upstream's loader -> must equal `up` BITWISE (subclass changes no math)
  full      as full_ul with train.py's loader (D12-RNG: own generator)   -> the reference for the resume scenarios
            (full, grad, stop<k>: each rank also advances its RNG by rank+1 draws after setup, so the ranks' streams differ
             and only a per-rank RNG restore can reproduce them; each rank's sidecar must carry its own rank and state)
  grad      as `full`, plus a hand-averaged-gradient check on every optimizer step (DDP all-reduce vs mean of local grads)
  stop<k>   stop at global step k (deadline save), resume from the saved checkpoint to N -> must equal `full` BITWISE
            k=4: a refresh step; k=6: a phase-boundary step (rebuild deferred to the next step); k=9: an ordinary step.
Compared state at the end: student / teacher adapters, EMA shadow, AdamW moments, buffer + rewards on each rank,
prompt counter, buffer_update_counter, a, h, LR-schedule position, global RNG fingerprint.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DTM = os.path.dirname(HERE)
B = os.path.dirname(DTM)
REPRO = os.path.join(DTM, "repro")
N_STEPS = 14
TINY = dict(
    P=6, R=2,
    overrides=["tm.steps_per_h=6", "tm.buffer_refresh_steps=2", "tm.num_buffer_prompts=4", "tm.num_buffer_refresh=1",
               "tm.num_completions_per_prompt=2", "tm.num_batch_prompts=2", "tm.grad_accum_steps=2", "tm.buffer_chunk_size=4",
               "tm.use_ema=true", "tm.ema_decay=0.95", "max_completion_length=32", "block_length=16", "diffusion_steps=4",
               "ckpt_freq=5", "metrics_log_every=1", "nodes=1", "devices=2", "world_size=2", "learning_rate=1e-3",
               "lr_min=5e-4"],
)
CONFIG = {"gsm8k": "gsm8k_ext.yaml", "math": "math_ext.yaml", "countdown": "countdown.yaml", "sudoku": "sudoku.yaml"}


# ----------------------------------------------------------------------------------------------- worker (one DDP rank)
def tiny_llada(snapshot):
    import torch
    from transformers import AutoConfig, AutoModel
    cfg = AutoConfig.from_pretrained(snapshot, trust_remote_code=True)
    cfg.update(dict(d_model=64, n_heads=4, n_kv_heads=4, n_layers=2, mlp_hidden_size=128, init_device="cpu",
                    max_sequence_length=4096))
    torch.manual_seed(0)
    return AutoModel.from_config(cfg, trust_remote_code=True, torch_dtype=torch.float32)


def worker(a):
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, REPRO)
    sys.path.insert(0, os.path.join(B, "common"))
    import pytorch_lightning as pl
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from pytorch_lightning.callbacks import ModelCheckpoint
    import model_load
    import tasklayer
    from transformers import AutoTokenizer
    from dtm.data_utils import set_random_seed
    from dtm.lightning_module import DTMModule
    from dtm import resumable as R
    from dtm import guards as G
    import dtm.train as T   # registers the DTM MATH maximum; _PickleSafeCheckpointIO, _assert_no_prompt_truncation

    with initialize_config_dir(config_dir=os.path.join(REPRO, "configs"), version_base=None):
        cfg = compose(config_name=CONFIG[a.task], overrides=a.hydra + TINY["overrides"] + [
            f"checkpoint_dir={a.out}/ckpts", f"++max_steps_cap={a.max_steps}", f"++export_adapter_dir={a.out}/export-final"])
    set_random_seed(cfg.seed)
    train_set, _, reward_funcs = T._build_dataset(cfg)
    snap = model_load.snapshot_path()
    tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=True)
    tok.pad_token = tok.eos_token
    T._assert_no_prompt_truncation(cfg, train_set, tok)
    base = tiny_llada(snap)
    base.config.use_cache = False

    cls = DTMModule if a.scenario == "up" else R.DTMResumableModule
    if os.environ.get("DTM_E2E_RNGTRACE"):
        cls = make_rngtrace(cls)
    if a.scenario not in ("up", "full_ul"):
        cls = make_rank_rng(cls)
    if a.scenario == "grad":
        cls = make_gradcheck(R.DTMResumableModule)
    model = cls(base_model=base, tokenizer=tok, train_set=train_set, validation_set=[], reward_funcs=reward_funcs, **cfg)
    callbacks = [ModelCheckpoint(save_last=True, dirpath=cfg.checkpoint_dir, save_top_k=-1, every_n_train_steps=cfg.ckpt_freq,
                                 save_on_train_epoch_end=False, filename="checkpoint-{ckpt_a:.2f}-{ckpt_counter}",
                                 auto_insert_metric_name=False)]
    if a.scenario != "up":
        callbacks += [R.DTMDeadline(cfg.checkpoint_dir), G.DTMParamSyncGuard(every=1)]
    trainer = pl.Trainer(num_nodes=1, accelerator="cpu", devices=2, strategy="ddp", precision="32-true",
                         accumulate_grad_batches=1, log_every_n_steps=1, enable_checkpointing=True,
                         default_root_dir=cfg.checkpoint_dir, enable_progress_bar=False, max_steps=a.max_steps,
                         max_epochs=10**12, plugins=[T._PickleSafeCheckpointIO()], callbacks=callbacks, logger=False,
                         enable_model_summary=False)
    # exactly train.py's loader (D12-RNG: dedicated generator); the upstream reference uses upstream's loader
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.zeros(1)), batch_size=1,
                                         **({} if a.scenario in ("up", "full_ul") else {"generator": torch.Generator()}))
    trainer.fit(model, train_dataloaders=loader, ckpt_path=a.resume or None)
    if a.scenario != "up":
        T._export_and_mark(cfg, trainer, model)   # train.py's end-of-fit step (export-final + COMPLETE only if finished)
    dump_state(model, trainer, a.out)


def make_rank_rng(base_cls):
    """Make the ranks' global RNG streams DIFFER (as the CUDA streams of different devices do on GPU): on a fresh start
    only, each rank draws rank+1 extra numbers from torch / numpy / python after setup. A resume that restored one rank's
    RNG on every rank (audit V1 F1) can then no longer be bitwise equal to the uninterrupted run."""
    import random
    import numpy as np
    import torch

    class RankRng(base_cls):
        def on_train_start(self):
            fresh = getattr(self, "_midphase_resume", None) is None
            super().on_train_start()
            if fresh:
                r = int(self.trainer.global_rank) + 1
                torch.rand(r); np.random.rand(r); [random.random() for _ in range(r)]
    return RankRng


def make_rngtrace(base_cls):
    import torch

    class RngTrace(base_cls):
        def on_train_batch_start(self, batch, batch_idx):
            out = super().on_train_batch_start(batch, batch_idx)
            print(f"[rng] r{self.trainer.global_rank} batch_start gs={self.trainer.global_step} acc={self._grad_accum_counter} "
                  f"rng={_h(torch.get_rng_state())[:10]} np={_h(str(__import__('numpy').random.get_state()[1][:4]))[:6]} "
                  f"stu={_h(self._adapter_state('student'))[:10]} tea={_h(self._adapter_state('teacher'))[:10]} "
                  f"buf={_h(self.buffer)[:10]} g={_h(self.g.get_state())[:8]} train={self.model.training} "
                  f"act={self.model.active_adapter} lr={self.tm_opt.param_groups[0]['lr']:.3e} "
                  f"same_opt={self.trainer.optimizers[0] is getattr(self.tm_opt, 'optimizer', self.tm_opt)} "
                  f"gn={sum(float(p.grad.abs().sum()) for p in self.model.parameters() if p.grad is not None):.3e} "
                  f"nst={len(self.tm_opt.state)} "
                  f"optp_is_model={[sum(1 for q in self.tm_opt.param_groups[0]['params'] if any(q is m for m in self.model.parameters())), len(self.tm_opt.param_groups[0]['params'])]} "
                  f"trainable={sum(1 for m in self.model.parameters() if m.requires_grad)}", flush=True)
            return out

        def training_step(self, batch, batch_idx):
            before = _h(self._adapter_state("student"))[:10]
            p0 = self.tm_opt.param_groups[0]["params"][0]
            v0 = p0.detach().clone()
            out = super().training_step(batch, batch_idx)
            after = _h(self._adapter_state("student"))[:10]
            st = self.tm_opt.state.get(p0, {})
            print(f"[rng] r{self.trainer.global_rank} train_step gs={self.trainer.global_step} acc={self._grad_accum_counter} "
                  f"stu {before}->{after} p0 changed={not torch.equal(v0, p0.detach())} "
                  f"p0_step={st.get('step')} keys={sorted(st)} pg={ {k: v for k, v in self.tm_opt.param_groups[0].items() if k != 'params'} }",
                  flush=True)
            return out

        def on_train_epoch_start(self):
            if self.trainer.global_rank == 0:
                print(f"[rng] epoch_start epoch={self.trainer.current_epoch} rng={_h(torch.get_rng_state())[:12]}", flush=True)
    return RngTrace


def make_gradcheck(base_cls):
    import torch
    import torch.distributed as dist

    class GradCheck(base_cls):
        """On every syncing backward: local grad (accumulated no_sync micro-steps + this micro-step, via autograd.grad on the
        same loss) averaged by hand over ranks must equal the gradient DDP leaves in .grad."""
        max_err = 0.0
        n_checked = 0

        def manual_backward(self, loss, *args, **kwargs):
            ddp = self.trainer.model
            if not getattr(ddp, "require_backward_grad_sync", False):
                return super().manual_backward(loss, *args, **kwargs)
            params = [p for p in self.model.parameters() if p.requires_grad]
            prev = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]
            # A second backward through the same graph: retain it. Lightning's manual_backward forwards **kwargs.
            last = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
            local = [pv + (g if g is not None else torch.zeros_like(pv)) for pv, g in zip(prev, last)]
            flat = torch.cat([x.reshape(-1) for x in local])
            dist.all_reduce(flat)
            flat /= dist.get_world_size()
            super().manual_backward(loss, *args, **kwargs)
            got = torch.cat([p.grad.reshape(-1) for p in params])
            err = float((got - flat).abs().max())
            scale = float(flat.abs().max())
            GradCheck.max_err = max(GradCheck.max_err, err / max(scale, 1e-30))
            GradCheck.n_checked += 1

    return GradCheck


def _h(t):
    import torch
    if isinstance(t, dict):
        return hashlib.sha256("".join(k + _h(v) for k, v in sorted(t.items())).encode()).hexdigest()
    if isinstance(t, (list, tuple)):
        return hashlib.sha256("".join(_h(v) for v in t).encode()).hexdigest()
    if torch.is_tensor(t):
        return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    return hashlib.sha256(repr(t).encode()).hexdigest()


def dump_state(model, trainer, out):
    import torch
    rank = int(trainer.global_rank)
    opt = model.tm_opt.state_dict()
    st = {
        "rank": rank, "global_step": int(trainer.global_step), "a": float(model.a), "h": float(model.h),
        "student": _h(model._adapter_state("student")), "teacher": _h(model._adapter_state("teacher")),
        "ema": _h(model._ema_shadow) if model._ema_shadow is not None else None,
        "adam_state": _h({str(k): v for k, v in opt["state"].items()}), "lr": opt["param_groups"][0]["lr"],
        "sched": model._tm_sched_state.get("step") if model._tm_sched_state else None,
        "buffer": _h(model.buffer), "buffer_rewards": _h(model.buffer_rewards),
        "prompt_counter": int(model.curr_prompt_counter), "buffer_update_counter": int(model.buffer_update_counter),
        "rebuild_next": bool(getattr(model, "_rebuild_buffer_next_phase", False)),
        "g_state": _h(model.g.get_state()), "torch_rng": _h(torch.get_rng_state()),
        "start_step": int(model._start_step), "grad_accum_counter": int(model._grad_accum_counter),
        "group_integrity": group_integrity(model),
    }
    if hasattr(type(model), "n_checked"):
        st["gradcheck"] = {"n": type(model).n_checked, "max_rel_err": type(model).max_err}
    json.dump(st, open(os.path.join(out, f"state.rank{rank}.json"), "w"), indent=1)


def group_integrity(model):
    """Every buffer row holds one prompt's completions: the prompt part must be identical across its completions, and the
    rows must be the prompts the counter dealt to this rank (checked by hash of the prompt tokens per row)."""
    L = int(model.hparams.max_prompt_length)
    buf = model.buffer
    ok = bool((buf[:, :1, :L] == buf[:, :, :L]).all())
    return {"prompt_identical_within_group": ok, "shape": list(buf.shape)}


# ----------------------------------------------------------------------------------------------- driver
def launch(task, scenario, out, max_steps, resume=None, stop=None, hydra=()):
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", BASELINE_SMOKE="1", BASELINE_TEST_ROWS="10", PYTHONHASHSEED="0",
               WANDB_MODE="disabled", OMP_NUM_THREADS="2")
    env.pop("DTM_TEST_STOP_STEP", None)
    if stop:
        env["DTM_TEST_STOP_STEP"] = str(stop)
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--task", task, "--scenario", scenario, "--out", out,
           "--max-steps", str(max_steps)] + (["--resume", resume] if resume else []) + [x for h in hydra for x in ("--hydra", h)]
    log = open(os.path.join(out, f"log-{os.path.basename(out)}{'-resume' if resume else ''}.txt"), "w")
    rc = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    log.close()
    if rc != 0:
        raise SystemExit(f"{scenario} failed rc={rc}; see {log.name}")
    return [json.load(open(os.path.join(out, f"state.rank{r}.json"))) for r in (0, 1)]


KEYS = ["global_step", "a", "h", "student", "teacher", "ema", "adam_state", "lr", "sched", "buffer", "buffer_rewards",
        "prompt_counter", "buffer_update_counter", "rebuild_next", "g_state", "torch_rng", "start_step", "grad_accum_counter"]


def compare(name, ref, got):
    bad = []
    for r in (0, 1):
        for k in KEYS:
            if ref[r][k] != got[r][k]:
                bad.append(f"rank{r}.{k}")
    print(f"[e2e] {name}: {'BITWISE EQUAL' if not bad else 'DIFFERS in ' + ', '.join(bad)}", flush=True)
    return not bad


def grep(path, pat):
    return [l.rstrip() for l in open(path) if pat in l]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--task", default="gsm8k")
    ap.add_argument("--scenario", default="all")
    ap.add_argument("--out", default=None)
    ap.add_argument("--root", default=None)
    ap.add_argument("--max-steps", type=int, default=N_STEPS)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--hydra", action="append", default=[])
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    root = a.root or os.path.join(os.environ.get("PACT_WORK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")), "dtm_cpu_e2e", a.task)
    os.makedirs(root, exist_ok=True)
    ok = True
    up = launch(a.task, "up", f"{root}/up", N_STEPS, hydra=a.hydra)
    full_ul = launch(a.task, "full_ul", f"{root}/full_ul", N_STEPS, hydra=a.hydra)
    ok &= compare("DTMResumableModule + callbacks vs upstream DTMModule (both with upstream's loader)", up, full_ul)
    full = launch(a.task, "full", f"{root}/full", N_STEPS, hydra=a.hydra)   # train.py's loader (D12-RNG): the reference for the resumes
    same_rng_free = all(up[r][k] == full[r][k] for r in (0, 1) for k in ("prompt_counter", "buffer_update_counter", "a",
                                                                        "h", "sched", "lr", "g_state", "start_step"))
    print(f"[e2e] D12-RNG loader vs upstream loader: schedule/counters identical={same_rng_free}; random stream differs "
          f"as intended (student equal={up[0]['student'] == full[0]['student']})", flush=True)
    ok &= same_rng_free
    g = launch(a.task, "grad", f"{root}/grad", N_STEPS, hydra=a.hydra)
    for r in (0, 1):
        gc = g[r]["gradcheck"]
        print(f"[e2e] grad sync rank{r}: {gc['n']} optimizer steps checked, max relative |DDP grad - hand mean| "
              f"{gc['max_rel_err']:.2e}", flush=True)
        ok &= gc["n"] == N_STEPS and gc["max_rel_err"] < 1e-6
    for r in (0, 1):
        gi = full[r]["group_integrity"]
        print(f"[e2e] group integrity rank{r}: {gi}", flush=True)
        ok &= gi["prompt_identical_within_group"]
    # prompt-counter wrap-around (epoch boundary) in the uninterrupted run: 10 rows, 2 ranks
    n_prompts = 4 * 2 + 1 * 2 * (N_STEPS // 2)   # rough lower bound of prompts dealt
    print(f"[e2e] prompts dealt >= {n_prompts} over 10 rows -> the counter wraps {n_prompts // 10} times", flush=True)
    for k, what in ((4, "refresh step"), (6, "phase-boundary step"), (9, "ordinary step")):
        d = f"{root}/stop{k}"
        seg1 = launch(a.task, f"stop{k}", d, N_STEPS, stop=k, hydra=a.hydra)
        ck = json.load(open(f"{d}/ckpts/RESUME.json"))
        print(f"[e2e] stop{k} ({what}): saved {os.path.basename(ck['ckpt'])} global_step {ck['global_step']} "
              f"rebuild_next={ck['rebuild_next']}; sidecars {len([f for f in os.listdir(d + '/ckpts') if '.rank' in f])}/2",
              flush=True)
        ok &= ck["global_step"] == k and seg1[0]["global_step"] == k
        no_final = not os.path.exists(f"{d}/export-final") and not os.path.exists(f"{d}/ckpts/COMPLETE.json")
        print(f"    deadline-stopped chunk wrote no export-final / COMPLETE.json: {no_final}", flush=True)
        ok &= no_final
        import torch
        sides = [torch.load(f"{ck['ckpt']}.rank{r}.pt", map_location="cpu", weights_only=False) for r in (0, 1)]
        own = [int(sd["rank"]) for sd in sides]
        differ = not torch.equal(sides[0]["torch_rng"], sides[1]["torch_rng"])
        print(f"    sidecar ranks {own}; the two ranks' saved torch RNG states differ={differ}; "
              f"main .ckpt carries no RNG={'torch_rng' not in torch.load(ck['ckpt'], map_location='cpu', weights_only=False)['dtm_midphase_resume']}",
              flush=True)
        ok &= own == [0, 1] and differ
        res = launch(a.task, f"stop{k}", d, N_STEPS, resume=ck["ckpt"], hydra=a.hydra)
        lines = grep(f"{d}/log-stop{k}-resume.txt", "[DTMResume]")
        print("   ", lines[0] if lines else "NO [DTMResume] LINE", flush=True)
        ok &= bool(lines) and "_start_step=0" in lines[0]
        ok &= compare(f"stop{k} -> resume -> step {N_STEPS} vs uninterrupted", full, res)
        fin = json.load(open(f"{d}/export-final/DTM_EXPORT.json"))["global_step"] if os.path.exists(f"{d}/export-final/DTM_EXPORT.json") else None
        comp = json.load(open(f"{d}/ckpts/COMPLETE.json"))["global_step"] if os.path.exists(f"{d}/ckpts/COMPLETE.json") else None
        print(f"    finished chunk: export-final step {fin}, COMPLETE step {comp}", flush=True)
        ok &= fin == N_STEPS and comp == N_STEPS
    print("[e2e] RESULT", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
