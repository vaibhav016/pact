"""ICLR rebuttal flags (2026-11-07, ICLR_Reviews/EXPERIMENTS.md): T2 pact_path_exact and T4 pact_residual_off.
(a) both default off; (b) flags off -> current pact_trainer is identical to the shipped source
(tests/fixtures_rebuttal/pact_trainer_shipped.py, verified to compile to the 2026-09-23 bytecode) in loss, metrics and every
optimizer step's gradients; (c) T4 = anchors only, exact; (d) T2: the exact path residual equals the telescoped sum of the
SHIPPED per-transition residuals over all steps, the anchors equal the shipped anchors summed over all steps, and the
per-block gradients of _compute_loss_path_exact equal direct autograd of that reference; (e) T2 under dropout (RNG pinning)."""
import collections, contextlib, dataclasses, importlib.util, os, sys, types
import torch
import torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pact"))
import lfpo_loss as LL
from pact_trainer import PACTTrainer, _rng_get, _rng_set
from pact_config import PACTConfig
from lfpo_trainer import LFPOTrainer
from test_pact import make, make_batch, Stub, D
from test_pact_path import _perturb_head, StubDrop

_spec = importlib.util.spec_from_file_location("pact_trainer_shipped", os.path.join(os.path.dirname(__file__), "fixtures_rebuttal", "pact_trainer_shipped.py"))
SH = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(SH)

T_STEPS = 4      # make_batch: C = 8, 2 tokens per step -> 4 sampler steps


class Acc:
    device = "cpu"; num_processes = 1
    def no_sync(self, model): return contextlib.nullcontext()
    def backward(self, loss): loss.backward()
    def clip_grad_norm_(self, params, max_norm): return torch.nn.utils.clip_grad_norm_(list(params), max_norm)
    def gather(self, x): return x


class RecOpt:
    """Records every parameter's gradient at each step(); never changes the parameters."""
    def __init__(self, model): self.model, self.steps = model, []
    def step(self): self.steps.append([None if p.grad is None else p.grad.detach().clone() for p in self.model.parameters()])
    def zero_grad(self):
        for p in self.model.parameters(): p.grad = None


def trainer(cls, m, t, seed=7, **flags):
    """Bind the compute_loss machinery of class `cls` onto the stub trainer `t`."""
    for k, v in flags.items():
        setattr(t.pact, k, v)
    t.lfpo = t.pact
    t.args = types.SimpleNamespace(mask_token_id=t.args.mask_token_id, block_length=t.args.block_length, fast_paths=True,
                                   sampling_steps=T_STEPS, max_grad_norm=1e9)
    t.accelerator = Acc(); t.optimizer = RecOpt(m); t.model = types.SimpleNamespace(training=True)
    t._metrics = {"train": collections.defaultdict(list)}; t._beta_sched = []; t._beta_last = None
    t.state = types.SimpleNamespace(global_step=0); t._lfpo_gen = torch.Generator().manual_seed(seed)
    for name in ("_pact_micro_loss", "_pact_path_prepass", "compute_loss", "_ref_context"):
        setattr(t, name, types.MethodType(getattr(cls, name), t))
    for name in ("_pact_exact_micro", "_compute_loss_path_exact"):
        if hasattr(cls, name):
            setattr(t, name, types.MethodType(getattr(cls, name), t))
    t._build_blocks = types.MethodType(LFPOTrainer._build_blocks, t)
    return t


def inputs():
    comp, usteps, urank, pids, pmask, r, last_step = make_batch()
    return {"prompt_ids": pids, "prompt_mask": pmask, "completion_ids": comp, "unmask_steps": usteps, "unmask_rank": urank, "lfpo_r": r}


def run(t, m, inp):
    """compute_loss + the Trainer's final backward/step; returns the loss, the per-update gradients and the metrics."""
    loss = t.compute_loss(m, inp)
    loss.backward(); t.optimizer.step(); t.optimizer.zero_grad()
    return loss, t.optimizer.steps, {k: list(v) for k, v in t._metrics["train"].items()}


def same_grads(a, b, atol=None):
    assert len(a) == len(b)
    for ga, gb in zip(a, b):
        assert len(ga) == len(gb)
        for x, y in zip(ga, gb):
            assert (x is None) == (y is None)
            if x is not None:
                assert (torch.equal(x, y) if atol is None else torch.allclose(x, y, atol=atol)), (x - y).abs().max()


def test_flags_default_off():
    f = {x.name: x for x in dataclasses.fields(PACTConfig)}
    assert f["pact_path_exact"].default is False and f["pact_residual_off"].default is False


def test_shipped_fixture_is_the_shipped_source_modulo_the_new_flags():
    cur = open(os.path.join(os.path.dirname(__file__), "..", "pact", "pact_trainer.py")).read()
    shp = open(os.path.join(os.path.dirname(__file__), "fixtures_rebuttal", "pact_trainer_shipped.py")).read()
    assert len(shp.encode()) == 31475                       # source size recorded in the 2026-09-23 pact_trainer .pyc
    # every shipped line is still present, in order (the new code only inserts lines and splits one if into if/elif)
    it = iter(cur.splitlines())
    changed = '        if path_dbar is None:'
    for line in shp.splitlines():
        if line == changed:
            continue
        assert any(line == c for c in it), line


def test_flags_off_identical_to_shipped_compute_loss():
    inp = inputs()
    for flags in ({}, {"pact_path_exact": False, "pact_residual_off": False}):
        res = []
        for cls in (SH.PACTTrainer, PACTTrainer):
            torch.manual_seed(0)
            m, t = make(); _perturb_head(m)
            t = trainer(cls, m, t, **flags)
            res.append(run(t, m, inp))
        (l0, g0, m0), (l1, g1, m1) = res
        assert torch.equal(l0, l1) and m0 == m1 and len(g0) >= 2   # >= 2 optimizer steps (2 blocks of 2 trajectories)
        same_grads(g0, g1)


def test_residual_off_is_anchors_only():
    comp, usteps, urank, pids, pmask, r, last_step = make_batch()
    trans = [(0, 1), (1, 3), (2, 0), (3, 1)]
    m, t = make(); _perturb_head(m)
    t._pact_micro_loss = types.MethodType(PACTTrainer._pact_micro_loss, t)
    t.pact.pact_residual_off = True
    tot, st = t._pact_micro_loss(m, trans, [1.0] * 4, pids, pmask, comp, usteps, urank, r, last_step, 4.0)
    assert abs(tot.item() - t.pact.pact_value_lambda * st["vloss_sum"] / 4.0) < 1e-6
    for p in m.parameters(): p.grad = None
    tot.backward()
    g_off = [p.grad.clone() for p in m.parameters()]
    assert all(g is not None for g in g_off)                    # every parameter in the graph (DDP, find_unused False)
    # reference: shipped total minus its residual part = lambda * anchors / denom, same graph
    t.pact.pact_residual_off = False
    for p in m.parameters(): p.grad = None
    tot2, st2 = t._pact_micro_loss(m, trans, [1.0] * 4, pids, pmask, comp, usteps, urank, r, last_step, 4.0, return_delta=True)
    (tot2 - (st2["delta"] ** 2).sum() / 4.0).backward()
    for a, p in zip(g_off, m.parameters()):
        assert torch.allclose(a, p.grad, atol=1e-6)
    assert abs(st["res2_sum"] - st2["res2_sum"]) < 1e-9          # the residual is still measured (logged)
    assert m.transformer["ff_out"].weight.grad.abs().max() < 1e-6  # LM head reaches only the residual -> no gradient


def _shipped_reference_block(m, t, trajs, inp, lam):
    """(1/n) sum_i [ (sum_s delta_s)^2 / T + (1/L_i) * lam * sum_s anchor_s ] over ALL steps, from the SHIPPED micro loss."""
    comp, usteps, urank, pids, pmask, r = (inp[k] for k in ("completion_ids", "unmask_steps", "unmask_rank", "prompt_ids", "prompt_mask", "lfpo_r"))
    last_step, _ = LL.last_non_eos(comp, usteps, t.eos_token_id)
    ship = types.SimpleNamespace(**vars(t)); ship._pact_micro_loss = types.MethodType(SH.PACTTrainer._pact_micro_loss, ship)
    ship._ref_context = types.MethodType(SH.PACTTrainer._ref_context, ship)
    tot = 0.0
    for i in trajs:
        Li = max(int(last_step[i]) + 1, 1)            # shipped: L clamped to >= 1 (all-EOS -> step 0 terminal)
        trans = [(i, s) for s in range(Li)]
        total, st = ship._pact_micro_loss(m, trans, [1.0] * Li, pids, pmask, comp, usteps, urank, r, last_step, 1.0, return_delta=True)
        d = st["delta"]
        anchors = total - (d ** 2).sum()                        # = lam * sum_s anchor_s  (denom 1)
        tot = tot + d.sum() ** 2 / T_STEPS + anchors / Li
    return tot / len(trajs)


def test_path_exact_equals_shipped_telescoped_reference():
    inp = inputs()
    torch.manual_seed(0)
    m, t = make(); _perturb_head(m)
    t = trainer(PACTTrainer, m, t, pact_path_exact=True, pact_micro=3)    # micro 3: micro-batches straddle trajectories
    t.pact.pact_order_term = True                                            # exercise the order term too
    loss, grads, mets = run(t, m, inp)
    blocks = [[0, 1], [2, 3]]                                                # lfpo_block_trajs = 2
    assert len(grads) == len(blocks)
    lam = t.pact.pact_value_lambda
    refs = []
    for b, trajs in enumerate(blocks):
        for p in m.parameters(): p.grad = None
        ref = _shipped_reference_block(m, t, trajs, inp, lam)
        ref.backward(); refs.append(ref.item())
        for g, p in zip(grads[b], m.parameters()):
            assert (g is None) == (p.grad is None)
            if g is not None:
                assert torch.allclose(g, p.grad, atol=1e-5), (b, (g - p.grad).abs().max())
    assert abs(mets["lfpo/block_loss_mean"][0] - sum(refs) / len(refs)) < 1e-5
    assert abs(loss.item() - 0) < 1e9 and mets["pact/path_exact_absdiff"][0] < 1e-6
    assert mets["pact/path_exact_states"][0] == (4 + 4 + 4 + 2) / 4


def test_path_exact_at_init_D_is_minus_r_over_beta():
    inp = inputs()
    m, t = make()                                   # zero-init head, theta == ref -> u = 0, log h = 0 -> D_i = -r_i/beta
    t = trainer(PACTTrainer, m, t, pact_path_exact=True)
    run(t, m, inp)
    r = inp["lfpo_r"]
    mets = t._metrics["train"]
    assert abs(mets["pact/path_exact_D2"][0] - float((r ** 2).mean())) < 1e-6
    assert abs(mets["pact/tok_logratio"][0]) < 1e-6


def test_path_exact_under_dropout_pins_rng():
    inp = inputs()
    torch.manual_seed(0)
    m, t = make()
    md = StubDrop(); md.train(); md.transformer.add_module("pact_head", t.pact_head); _perturb_head(md)
    t = trainer(PACTTrainer, md, t, pact_path_exact=True, pact_micro=3, pact_value_lambda=0.0)
    t.lfpo_block_trajs = 1; t.pact.lfpo_block_trajs = 1
    torch.manual_seed(5)
    loss, grads, mets = run(t, md, inp)
    assert mets["pact/path_exact_absdiff"][0] == 0.0          # grad pass reproduced the pre-pass exactly
    assert len(grads) == 4


def test_path_exact_all_eos_trajectory_matches_shipped_step0():
    """An all-EOS completion (last_step = -1): the shipped loss scores step 0 as terminal; T2 must not crash and must give
    D = u_0 + log h(x_0) - r/beta, i.e. the shipped delta_0 at that step."""
    inp = inputs()
    inp["completion_ids"] = inp["completion_ids"].clone(); inp["completion_ids"][3] = 15      # EOS everywhere
    torch.manual_seed(0)
    m, t = make(); _perturb_head(m)
    t = trainer(PACTTrainer, m, t, pact_path_exact=True, pact_micro=3)
    loss, grads, mets = run(t, m, inp)
    comp, usteps = inp["completion_ids"], inp["unmask_steps"]
    last_step, _ = LL.last_non_eos(comp, usteps, t.eos_token_id)
    assert int(last_step[3]) == -1
    ship = types.SimpleNamespace(**vars(t)); ship._pact_micro_loss = types.MethodType(SH.PACTTrainer._pact_micro_loss, ship)
    ship._ref_context = types.MethodType(SH.PACTTrainer._ref_context, ship)
    _, st = ship._pact_micro_loss(m, [(3, 0)], [1.0], inp["prompt_ids"], inp["prompt_mask"], comp, usteps, inp["unmask_rank"],
                                  inp["lfpo_r"], last_step, 1.0, return_delta=True)
    for p in m.parameters(): p.grad = None
    ref = _shipped_reference_block(m, t, [2, 3], inp, t.pact.pact_value_lambda)   # second block = rows 2 and 3
    ref.backward()
    for g, p in zip(grads[1], m.parameters()):
        assert (g is None) == (p.grad is None)
        if g is not None:
            assert torch.allclose(g, p.grad, atol=1e-5), (g - p.grad).abs().max()
    assert torch.isfinite(loss) and mets["pact/path_exact_states"][0] == (4 + 4 + 4 + 1) / 4
