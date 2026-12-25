"""Audit 2026-09-09 C1 (notes/TRAFL_AUDIT.md): the loss TraFLTrainer.compute_loss returns to the HF Trainer must carry a gradient
that DDP all-reduces. DDP decides at FORWARD time (no_sync) whether the backward synchronises, so the returned micro-batch's
forward must run outside no_sync even when trafl_updates_per_iter == 1. 2-process gloo on CPU, mocked accelerator.
Asserts: after loss.backward() every rank holds the SAME gradient, and it equals the mean over ranks of each rank's local
full-batch gradient (Alg. 1's mean over |D_b| x G completions). Also checks that log Z is identical for completions of the
same prompt (audit C2) and that the mask generator is re-seeded per step (audit C4)."""
import os, sys, types, contextlib, collections, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pact"))
import torch, torch.nn as nn
import torch.distributed as dist, torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
import trafl_loss as TL
from trafl_trainer import TraFLTrainer, TraFLZHead

V, D, C, P = 17, 6, 8, 4
MASK, EOS, PAD = 16, 15, 0


class MixStub(nn.Module):
    """Bidirectional mean-mixing stub with a key-padding mask (strip-invariant, like LLaDA) and a switchable 'adapter'."""
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V + 1, D)
        self.mix = nn.Linear(D, D, bias=False)
        self.transformer = nn.ModuleDict({"ln_f": nn.Identity(), "ff_out": nn.Linear(D, V, bias=False)})
        self.lora_h = nn.Parameter(0.3 * torch.randn(D)); self.lora_delta = nn.Parameter(0.5 * torch.randn(V))
        self._on = True
        self.config = types.SimpleNamespace(d_model=D, vocab_size=V, eos_token_id=EOS)

    @contextlib.contextmanager
    def disable_adapter(self):
        prev = self._on; self._on = False
        try:
            yield
        finally:
            self._on = prev

    def forward(self, input_ids, attention_mask=None):
        e = self.emb(input_ids)
        am = torch.ones(input_ids.shape) if attention_mask is None else attention_mask.float()
        ctx = (e * am.unsqueeze(-1)).sum(1, keepdim=True) / am.sum(1, keepdim=True).unsqueeze(-1)
        h = e + torch.tanh(self.mix(ctx))
        h = h + self.lora_h if self._on else h
        logits = self.transformer["ff_out"](self.transformer["ln_f"](h))
        return types.SimpleNamespace(logits=logits + self.lora_delta if self._on else logits)


class Cfg:
    trafl_beta = 2.0; trafl_k = 4; trafl_antithetic = True; trafl_micro = 2; trafl_center_rewards = True
    trafl_updates_per_iter = 1; trafl_z_clip = 5.0; trafl_ref = "base"


def make_model():
    torch.manual_seed(0)
    m = MixStub(); zh = TraFLZHead(D, 8)
    with torch.no_grad():
        zh.net[2].weight.normal_(); zh.net[2].bias.fill_(0.2)
    m.transformer.add_module("trafl_zhead", zh)
    return m, zh


def rank_batch(rank, B=6, G=3):
    torch.manual_seed(100 + rank)
    comp = torch.randint(1, 15, (B, C)); comp[1, 4:] = EOS; comp[2, 2:] = EOS
    pids = torch.randint(1, 15, (B, P)); pmask = torch.ones(B, P, dtype=torch.bool)
    for b in range(B):
        npad = 1 + (b + rank) % 3; pids[b, :npad] = PAD; pmask[b, :npad] = False
    gid = torch.arange(B) // G
    for b in range(B):                                        # rows of a group share the prompt (as in training)
        pids[b] = pids[G * (b // G)]; pmask[b] = pmask[G * (b // G)]
    r = (torch.rand(B) > 0.5).float()
    return {"prompt_ids": pids, "prompt_mask": pmask, "completion_ids": comp, "trafl_rc": TL.center_rewards_by_group(r, gid),
            "last_pos": TL.last_non_eos_pos(comp, EOS)}


class Acc:
    def __init__(self, world):
        rk = dist.get_rank() if dist.is_initialized() else 0
        self.device = "cpu"; self.num_processes = world; self.process_index = rk; self.is_main_process = rk == 0
    def no_sync(self, m): return m.no_sync()
    def backward(self, l): l.backward()
    def gather(self, t):
        out = [torch.zeros_like(t) for _ in range(self.num_processes)]; dist.all_gather(out, t); return torch.cat(out)


def fake_trainer(ddp, zh, world, rank, step=3, M=1):
    cfg = Cfg(); cfg.trafl_updates_per_iter = M
    t = types.SimpleNamespace(trafl=cfg, lfpo=cfg, args=types.SimpleNamespace(mask_token_id=MASK, fast_paths=True, max_grad_norm=0.0, seed=333, num_generations=3),
                              eos_token_id=EOS, trafl_zhead=zh, accelerator=Acc(world), _lfpo_gen=torch.Generator().manual_seed(0),
                              model=ddp, _metrics={"train": collections.defaultdict(list)}, optimizer=torch.optim.SGD(ddp.parameters(), lr=0.0),
                              state=types.SimpleNamespace(global_step=step))
    for name in ("_ref_context", "_trafl_micro_loss", "compute_loss"):
        setattr(t, name, types.MethodType(getattr(TraFLTrainer, name), t))
    return t


def _worker(rank, world, port, out_q):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    res = {}
    for M in (1, 2):
        m, zh = make_model(); ddp = DDP(m)
        t = fake_trainer(ddp, zh, world, rank, M=M)
        inputs = rank_batch(rank)
        loss = t.compute_loss(ddp, inputs)
        loss.backward()
        flat = torch.cat([p.grad.flatten() for _, p in m.named_parameters()])
        allg = [torch.zeros_like(flat) for _ in range(world)]; dist.all_gather(allg, flat)
        res[f"rank_spread_M{M}"] = max((allg[0] - allg[r]).abs().max().item() for r in range(1, world))
        # local full-batch reference gradient, averaged over ranks (masks reproduced by re-seeding the same (seed, rank, step))
        m2, zh2 = make_model()
        t2 = fake_trainer(m2, zh2, world, rank, M=1)
        t2._lfpo_gen.manual_seed(333 + 17 + 1000 * rank + 1000003 * 3)
        B = inputs["completion_ids"].size(0)
        part, st = t2._trafl_micro_loss(m2, list(range(B)), inputs["prompt_ids"], inputs["prompt_mask"], inputs["completion_ids"], inputs["trafl_rc"], inputs["last_pos"], float(B))
        part.backward()
        loc = torch.cat([p.grad.flatten() for _, p in m2.named_parameters()])
        avg = loc.clone(); dist.all_reduce(avg); avg /= world
        res[f"vs_mean_M{M}"] = (flat - avg).abs().max().item()
        res[f"logz_std_M{M}"] = t._metrics["train"]["trafl/logZ_std_in_rank"][0]
        res[f"logz_group_std_M{M}"] = float(torch.tensor(st["logz_list"]).view(-1, 3).std(dim=1).max())   # rows of a group share the prompt
    if rank == 0:
        out_q.put(res)
    dist.barrier(); dist.destroy_process_group()


def test_returned_loss_gradient_is_all_reduced_and_logz_is_prompt_only():
    world = 2; port = random.randint(20000, 40000)
    ctx = mp.get_context("spawn"); q = ctx.Queue()
    mp.start_processes(_worker, args=(world, port, q), nprocs=world, join=True, start_method="spawn")
    res = q.get(timeout=60)
    for M in (1, 2):
        assert res[f"rank_spread_M{M}"] < 1e-7, ("gradients differ across ranks (forward under no_sync?)", M, res)
        assert res[f"logz_group_std_M{M}"] < 1e-6, ("log Z differs between completions of the same prompt", M, res)
        assert res[f"logz_std_M{M}"] >= 0.0
    # M == 1 (production): the returned loss carries the whole batch, so the synced gradient is the mean over ranks of each
    # rank's full-batch gradient. For M == 2 the first block is consumed by its own optimizer step + zero_grad, so the returned
    # loss carries only the last block by design (no full-batch identity to assert).
    assert res["vs_mean_M1"] < 1e-5, ("gradient != mean over ranks of local full-batch gradient", res)


def test_mask_generator_is_reseeded_per_step():
    m, zh = make_model()
    def masks_at(step):
        t = fake_trainer(m, zh, 1, 0, step=step)
        t.accelerator = types.SimpleNamespace(device="cpu", num_processes=1, process_index=0, is_main_process=True,
                                              no_sync=lambda mm: contextlib.nullcontext(), backward=lambda l: l.backward(),
                                              gather=lambda x: x)
        t.compute_loss(m, rank_batch(0))
        return t._lfpo_gen.initial_seed()
    assert masks_at(3) == masks_at(3) and masks_at(3) != masks_at(4)
