"""pact_path_residual (2026-09-23, insight experiment E4): the trajectory-blind ablation squares the MEAN residual of a
trajectory instead of each residual. These tests pin down (a) the surrogate's value/gradient identity, (b) that the flag-off
path is byte-identical to the shipped loss, (c)/(d) exactness of the pre-pass + surrogate against direct autograd, with and
without a micro-batch straddling two trajectories, and (e) that RNG pinning makes the pre-pass and grad-pass dropout masks
identical (with a negative control)."""
import dataclasses, os, sys, types
import torch
import torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pact"))
from pact_trainer import PACTTrainer, _rng_get, _rng_set
from pact_config import PACTConfig
from test_pact import make, make_batch, Stub, Cfg, D, P, V


def _bind(mt):
    m, t = mt
    t._pact_path_prepass = types.MethodType(PACTTrainer._pact_path_prepass, t)
    return m, t


def _perturb_head(m, seed=11):
    """Zero-init head gives log h == 0 everywhere (residuals 0 off the terminal); give it a non-trivial last layer."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        m.transformer["pact_head"].net[2].weight.copy_(torch.randn(1, 8, generator=g) * 0.5)
        m.transformer["pact_head"].net[2].bias.fill_(0.1)


def _grads(m):
    return [None if p.grad is None else p.grad.detach().clone() for p in m.parameters()]


def _zero(m):
    for p in m.parameters():
        p.grad = None


def test_config_default_off():
    f = {x.name: x for x in dataclasses.fields(PACTConfig)}["pact_path_residual"]
    assert f.default is False


def test_surrogate_value_and_gradient_equal_dbar_squared():
    torch.manual_seed(0)
    A, b = torch.randn(5, 3), torch.randn(5)
    theta = torch.randn(3, requires_grad=True)
    delta = A @ theta + b                                  # K = 5 residuals of one trajectory
    true = delta.mean() ** 2
    g_true, = torch.autograd.grad(true, theta, retain_graph=True)
    d0 = delta.mean().detach()
    sur = (2.0 * d0 * delta - d0 * d0).sum() / 5.0
    assert torch.allclose(sur, true)
    g_sur, = torch.autograd.grad(sur, theta)
    assert torch.allclose(g_sur, g_true, atol=1e-6)
    # accumulated over chunks of 2 (as gradient accumulation over micro-batches)
    theta.grad = None
    delta = A @ theta + b
    for a in range(0, 5, 2):
        ((2.0 * d0 * delta[a:a + 2] - d0 * d0).sum() / 5.0).backward(retain_graph=True)
    assert torch.allclose(theta.grad, g_true, atol=1e-6)


def test_flag_off_path_identical():
    m, t = _bind(make()); _perturb_head(m)
    comp, usteps, urank, pids, pmask, r, last_step = make_batch()
    trans = [(0, 1), (1, 3), (2, 0), (3, 1)]
    l1, s1 = t._pact_micro_loss(m, trans, [1.0] * 4, pids, pmask, comp, usteps, urank, r, last_step, 4.0)
    l2, s2 = t._pact_micro_loss(m, trans, [1.0] * 4, pids, pmask, comp, usteps, urank, r, last_step, 4.0,
                                path_dbar=None, path_delta=None, return_delta=False)
    assert torch.equal(l1, l2) and s1 == s2
    l3, s3 = t._pact_micro_loss(m, trans, [1.0] * 4, pids, pmask, comp, usteps, urank, r, last_step, 4.0, return_delta=True)
    d = s3.pop("delta")
    assert torch.equal(l1, l3) and s3 == s1 and d.shape == (4,)


def test_k1_path_equals_flag_off():
    comp, usteps, urank, pids, pmask, r, last_step = make_batch()
    trans = [(0, 1), (1, 3), (2, 0), (3, 1)]             # four trajectories, one transition each -> Dbar_i == delta_i
    m, t = _bind(make()); _perturb_head(m)
    l_off, s_off = t._pact_micro_loss(m, trans, [1.0] * 4, pids, pmask, comp, usteps, urank, r, last_step, 4.0)
    _zero(m); l_off.backward(); g_off = _grads(m)
    pre = t._pact_path_prepass(m, [(trans, [1.0] * 4)], 4, pids, pmask, comp, usteps, urank, r, last_step)
    idx = torch.tensor([i for i, _ in trans])
    assert torch.allclose(pre["dbar"][idx], pre["delta"][0])
    assert abs(pre["within"]) < 1e-12
    l_on, s_on = t._pact_micro_loss(m, trans, [1.0] * 4, pids, pmask, comp, usteps, urank, r, last_step, 4.0,
                                    path_dbar=pre["dbar"], path_delta=pre["delta"][0])
    _zero(m); l_on.backward(); g_on = _grads(m)
    assert torch.allclose(l_on, l_off, atol=1e-6)
    assert abs(s_on["res2_sum"] - s_off["res2_sum"]) < 1e-6 and s_on["path_absdiff_sum"] < 1e-6
    for a, b in zip(g_on, g_off):
        assert (a is None and b is None) or torch.allclose(a, b, atol=1e-6)


def test_chunked_prepass_matches_direct_dbar_squared():
    comp, usteps, urank, pids, pmask, r, last_step = make_batch()
    m, t = _bind(make()); _perturb_head(m); t.pact.pact_value_lambda = 0.0
    trans = [(0, 0), (0, 1), (0, 3), (2, 0), (2, 1), (2, 3)]   # rows 0 and 2, three transitions each
    mbs = [(trans[:4], [1.0] * 4), (trans[4:], [1.0] * 2)]      # micro = 4 straddles the trajectory boundary
    # reference: direct (mean delta)^2 per trajectory, averaged over the two trajectories
    _, st = t._pact_micro_loss(m, trans, [1.0] * 6, pids, pmask, comp, usteps, urank, r, last_step, 6.0, return_delta=True)
    d = st["delta"]
    ref = (d[:3].mean() ** 2 + d[3:].mean() ** 2) / 2.0
    _zero(m); ref.backward(); g_ref = _grads(m)
    # candidate: pre-pass + chunked surrogate with denom = 6
    pre = t._pact_path_prepass(m, mbs, 4, pids, pmask, comp, usteps, urank, r, last_step)
    _zero(m); val = 0.0; res2 = 0.0
    for j, (mb, mw) in enumerate(mbs):
        _rng_set(pre["rng"][j], comp.device)
        part, s = t._pact_micro_loss(m, mb, mw, pids, pmask, comp, usteps, urank, r, last_step, 6.0,
                                     path_dbar=pre["dbar"], path_delta=pre["delta"][j])
        part.backward(); val += part.item(); res2 += s["res2_sum"]
        assert s["path_absdiff_sum"] < 1e-6
    assert abs(val - ref.item()) < 1e-6
    for a, b in zip(_grads(m), g_ref):
        assert (a is None and b is None) or torch.allclose(a, b, atol=1e-6)
    # identity: (1/K) sum delta^2 = Dbar^2 + Var  ->  res2_sum == pathres2 + within
    assert abs(pre["pathres2"] + pre["within"] - res2) < 1e-5
    assert abs(pre["pathres2"] / 6.0 - ref.item()) < 1e-6


class StubDrop(Stub):
    def __init__(self):
        super().__init__()
        self.drop = nn.Dropout(0.5)

    def forward(self, input_ids, attention_mask=None):
        h = self.emb(input_ids) + self.pos(torch.arange(input_ids.size(1), device=input_ids.device)).unsqueeze(0)
        h = self.drop(h)
        h = self.transformer["ln_f"](h)
        return types.SimpleNamespace(logits=self.transformer["ff_out"](h))


def _make_drop():
    m, t = make()
    md = StubDrop(); md.train()
    md.transformer.add_module("pact_head", t.pact_head)
    _perturb_head(md)
    return _bind((md, t))


def test_rng_pinning_with_dropout():
    comp, usteps, urank, pids, pmask, r, last_step = make_batch()
    md, t = _make_drop(); t.pact.pact_value_lambda = 0.0
    trans = [(0, 0), (0, 1), (0, 3)]
    mbs = [(trans[:2], [1.0, 1.0]), (trans[2:], [1.0])]
    torch.manual_seed(5)
    pre = t._pact_path_prepass(md, mbs, 4, pids, pmask, comp, usteps, urank, r, last_step)
    # pinned: the grad pass reproduces the pre-pass residuals exactly
    for j, (mb, mw) in enumerate(mbs):
        _rng_set(pre["rng"][j], comp.device)
        _, s = t._pact_micro_loss(md, mb, mw, pids, pmask, comp, usteps, urank, r, last_step, 3.0,
                                  path_dbar=pre["dbar"], path_delta=pre["delta"][j], return_delta=True)
        assert torch.equal(s["delta"].detach(), pre["delta"][j]) and s["path_absdiff_sum"] == 0.0
    # negative control: without pinning the dropout masks differ and so do the residuals
    torch.manual_seed(999)
    diffs = 0.0
    for j, (mb, mw) in enumerate(mbs):
        _, s = t._pact_micro_loss(md, mb, mw, pids, pmask, comp, usteps, urank, r, last_step, 3.0,
                                  path_dbar=pre["dbar"], path_delta=pre["delta"][j], return_delta=True)
        diffs += s["path_absdiff_sum"]
    assert diffs > 1e-4
    # exactness under dropout: direct autograd of Dbar^2 with the same per-micro-batch masks == pinned chunked surrogate
    ds = []
    for j, (mb, mw) in enumerate(mbs):
        _rng_set(pre["rng"][j], comp.device)
        _, s = t._pact_micro_loss(md, mb, mw, pids, pmask, comp, usteps, urank, r, last_step, 3.0, return_delta=True)
        ds.append(s["delta"])
    ref = torch.cat(ds).mean() ** 2
    _zero(md); ref.backward(); g_ref = _grads(md)
    _zero(md); val = 0.0
    for j, (mb, mw) in enumerate(mbs):
        _rng_set(pre["rng"][j], comp.device)
        part, _ = t._pact_micro_loss(md, mb, mw, pids, pmask, comp, usteps, urank, r, last_step, 3.0,
                                     path_dbar=pre["dbar"], path_delta=pre["delta"][j])
        part.backward(); val += part.item()
    assert abs(val - ref.item()) < 1e-6
    for a, b in zip(_grads(md), g_ref):
        assert (a is None and b is None) or torch.allclose(a, b, atol=1e-6)
