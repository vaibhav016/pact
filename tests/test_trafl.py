"""TraFL (arXiv:2605.13935): pure helpers + trainer wiring on a tiny LLaDA-shaped CPU stub (pattern: tests/test_pact.py)."""
import contextlib, math, os, sys, types
import torch
import torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pact"))
import trafl_loss as TL
from trafl_trainer import TraFLTrainer, TraFLZHead
from fast_paths import forward_logits_hidden_at

V, C, P, B, D = 17, 8, 3, 4, 6
MASK, EOS = 16, 15


# ---------------------------------------------------------------------------------------------- pure helpers
def test_last_non_eos_pos():
    comp = torch.tensor([[1, 2, EOS, EOS], [EOS, EOS, EOS, EOS], [1, 2, 3, 4]])
    assert TL.last_non_eos_pos(comp, EOS).tolist() == [1, -1, 3]


def test_antithetic_masks_are_complements_on_non_eos_prefix():
    g = torch.Generator().manual_seed(0)
    last_pos = torch.tensor([7, 3, 0, -1])           # L = 8, 4, 1, 1(clamped)
    for _ in range(50):
        m = TL.sample_antithetic_masks(last_pos, C, 4, g, antithetic=True)
        assert m.shape == (4, 4, C)
        for b, L in enumerate([8, 4, 1, 1]):
            assert not m[:, b, L:].any(), "masking must stay inside the non-EOS prefix"
            for j in (0, 2):
                a, c = m[j, b, :L], m[j + 1, b, :L]
                assert a.any() and c.any(), "both halves non-empty"
                if L > 1:
                    assert not (a & c).any() and (a | c).all(), "complementary pair over the prefix"
                    assert 1 <= int(a.sum()) <= L - 1
                else:
                    assert a.tolist() == c.tolist() == [True]
    # non-antithetic: l in 1..L, independent
    m = TL.sample_antithetic_masks(last_pos, C, 3, g, antithetic=False)
    assert m.shape == (3, 4, C) and all(1 <= int(m[k, 0].sum()) <= 8 for k in range(3))


def test_masked_mean_logprob_matches_loop():
    torch.manual_seed(1)
    logits = torch.randn(7, V); tgt = torch.randint(0, V, (7,)); row_of = torch.tensor([0, 0, 1, 2, 2, 2, 0])
    out = TL.masked_mean_logprob(logits, tgt, row_of, 4)
    lp = torch.log_softmax(logits, -1).gather(-1, tgt.unsqueeze(1)).squeeze(1)
    for r in range(3):
        assert torch.allclose(out[r], lp[row_of == r].mean(), atol=1e-6)
    assert out[3].item() == 0.0                       # row without masked positions


def test_center_rewards_by_group_sums_to_zero():
    r = torch.tensor([1.0, 0.0, 0.5, 1.0, 0.0, 0.0]); gid = torch.tensor([0, 0, 0, 1, 1, 1])
    rc = TL.center_rewards_by_group(r, gid)
    assert torch.allclose(rc[:3], r[:3] - 0.5) and torch.allclose(rc[3:], r[3:] - 1 / 3)
    assert abs(rc[:3].sum()) < 1e-6 and abs(rc[3:].sum()) < 1e-6


# ---------------------------------------------------------------------------------------------- wiring on a stub
class Stub(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V + 1, D)
        self.pos = nn.Embedding(64, D)
        self.transformer = nn.ModuleDict({"ln_f": nn.Identity(), "ff_out": nn.Linear(D, V, bias=False)})
        self.config = types.SimpleNamespace(d_model=D, vocab_size=V, eos_token_id=EOS)
        self.training = True

    @contextlib.contextmanager
    def disable_adapter(self):
        yield

    def forward(self, input_ids, attention_mask=None):
        h = self.emb(input_ids) + self.pos(torch.arange(input_ids.size(1), device=input_ids.device)).unsqueeze(0)
        return types.SimpleNamespace(logits=self.transformer["ff_out"](self.transformer["ln_f"](h)))


class Cfg:
    trafl_beta = 2.0; trafl_k = 4; trafl_antithetic = True; trafl_micro = 2; trafl_center_rewards = True; trafl_updates_per_iter = 1
    trafl_z_clip = 5.0; trafl_ref = "base"; lfpo_gen_chunk = 0


def make(seed=3):
    torch.manual_seed(seed)
    m = Stub()
    zh = TraFLZHead(D, 8)
    m.transformer.add_module("trafl_zhead", zh)
    t = types.SimpleNamespace(trafl=Cfg(), lfpo=Cfg(), args=types.SimpleNamespace(mask_token_id=MASK, fast_paths=True), eos_token_id=EOS,
                              trafl_zhead=zh, accelerator=types.SimpleNamespace(device="cpu"), _lfpo_gen=torch.Generator().manual_seed(seed))
    t._ref_context = types.MethodType(TraFLTrainer._ref_context, t)
    t._trafl_micro_loss = types.MethodType(TraFLTrainer._trafl_micro_loss, t)
    return m, t


def make_batch():
    torch.manual_seed(5)
    comp = torch.randint(0, 15, (B, C)); comp[3, 4:] = EOS; comp[1, 7] = EOS
    pids = torch.randint(0, 15, (B, P)); pmask = torch.ones(B, P, dtype=torch.bool); pmask[2, 0] = False   # one left-padded prompt
    r = torch.tensor([1.0, 0.0, 0.5, 1.0])
    gid = torch.tensor([0, 0, 1, 1])
    rc = TL.center_rewards_by_group(r, gid)
    last_pos = TL.last_non_eos_pos(comp, EOS)
    return comp, pids, pmask, rc, last_pos


def test_residual_at_init_is_minus_beta_rc_and_loss_matches():
    m, t = make()
    comp, pids, pmask, rc, last_pos = make_batch()
    # theta == ref (no adapter) and log Z == 0 at init -> delta = -beta * rc exactly, loss = sum(delta^2)/denom
    part, st = t._trafl_micro_loss(m, [0, 1, 2, 3], pids, pmask, comp, rc, last_pos, 4.0)
    exp = (Cfg.trafl_beta * rc) ** 2
    assert abs(st["res2_sum"] - exp.sum().item()) < 1e-5
    assert abs(part.item() - exp.sum().item() / 4.0) < 1e-5
    assert abs(st["lr_sum"]) < 1e-5 and abs(st["logz_sum"]) < 1e-7
    assert st["n"] == 4.0


def test_microbatched_gradient_equals_full_batch():
    comp, pids, pmask, rc, last_pos = make_batch()
    # full batch, one call
    m1, t1 = make(); t1.trafl.trafl_beta = 2.0
    zw = m1.transformer["trafl_zhead"].net[2]; nn.init.constant_(zw.bias, 0.3)      # non-zero log Z so its gradient path is exercised
    part, _ = t1._trafl_micro_loss(m1, [0, 1, 2, 3], pids, pmask, comp, rc, last_pos, 4.0)
    part.backward()
    g_full = m1.transformer["ff_out"].weight.grad.clone(); gz_full = zw.bias.grad.clone()
    # same masks (same generator seed) in two micro-batches of 2, gradients accumulated
    m2, t2 = make(); nn.init.constant_(m2.transformer["trafl_zhead"].net[2].bias, 0.3)
    for mb in ([0, 1], [2, 3]):
        p, _ = t2._trafl_micro_loss(m2, mb, pids, pmask, comp, rc, last_pos, 4.0)
        p.backward()
    g_split = m2.transformer["ff_out"].weight.grad; gz_split = m2.transformer["trafl_zhead"].net[2].bias.grad
    # mask draws consume the generator in the same order (rows 0..3 sequentially in both), so the objective is identical
    assert torch.allclose(g_full, g_split, atol=1e-6), (g_full - g_split).abs().max()
    assert torch.allclose(gz_full, gz_split, atol=1e-6)


def test_z_head_input_is_detached_from_backbone():
    m, t = make()
    comp, pids, pmask, rc, last_pos = make_batch()
    ids = torch.cat((pids, comp), 1)
    pool = lambda h: h[:, :P].float().mean(1)
    sel = lambda h: h[:, -C:][torch.ones(B, C, dtype=torch.bool)]
    nn.init.normal_(m.transformer["trafl_zhead"].net[2].weight)
    _, logz = forward_logits_hidden_at(m, ids, sel, pool, value_head=m.transformer["trafl_zhead"])
    g = torch.autograd.grad(logz.sum(), [m.emb.weight, m.transformer["trafl_zhead"].net[0].weight], allow_unused=True)
    assert g[0] is None or g[0].abs().max() == 0.0, "backbone must receive no gradient through log Z"
    assert g[1] is not None and g[1].abs().sum() > 0, "Z head parameters must be trained"


def test_descent_moves_logratio_toward_target_sign():
    # A rewarded-above-mean completion (rc > 0) has delta = -beta*rc < 0 at init; descent must INCREASE its lp_theta.
    m, t = make(); t.trafl.trafl_k = 2
    comp, pids, pmask, rc, last_pos = make_batch()
    row = int(torch.argmax(rc))
    part, _ = t._trafl_micro_loss(m, [row], pids, pmask, comp, rc, last_pos, 1.0)
    part.backward()
    W = m.transformer["ff_out"].weight
    with torch.no_grad():
        W -= 1e-2 * W.grad
    t2 = make()[1]; t2._lfpo_gen = torch.Generator().manual_seed(3); t2.trafl.trafl_k = 2
    _, st_after = t2._trafl_micro_loss(m, [row], pids, pmask, comp, rc, last_pos, 1.0)
    # with theta moved and ref (== the same stub, no adapter) evaluated on the SAME moved weights the logratio stays 0 by
    # construction on this stub; check instead that the surrogate log-prob of the true tokens went UP under the same masks
    m0, _ = make(); t0 = make()[1]; t0._lfpo_gen = torch.Generator().manual_seed(3); t0.trafl.trafl_k = 2
    _, st_before = t0._trafl_micro_loss(m0, [row], pids, pmask, comp, rc, last_pos, 1.0)
    assert st_after["lp_th_sum"] > st_before["lp_th_sum"]


def test_z_callback_round_trip_resolves_true_and_hard_fails_without_file(tmp_path):
    """TraFLZCallback: on_save writes checkpoint-N/trafl_zhead.pt; on_train_begin restores it from an explicit path or from
    resume_from_checkpoint='true' (last checkpoint in output_dir); a checkpoint without the file is a hard error."""
    import pytest
    from trafl_trainer import TraFLZCallback
    zh = TraFLZHead(6, 8)
    with torch.no_grad():
        for p in zh.parameters():
            p.normal_()
    tr = types.SimpleNamespace(trafl_zhead=zh, accelerator=types.SimpleNamespace(is_main_process=True))
    cb = TraFLZCallback(tr)
    args = types.SimpleNamespace(output_dir=str(tmp_path), resume_from_checkpoint=None)
    state = types.SimpleNamespace(global_step=25)
    cb.on_save(args, state, None)
    f = tmp_path / "checkpoint-25" / "trafl_zhead.pt"
    assert f.is_file()
    saved = {k: v.clone() for k, v in zh.state_dict().items()}
    assert any(v.abs().sum() > 0 for v in saved.values())
    for resume in (str(tmp_path / "checkpoint-25"), "true"):
        with torch.no_grad():
            for p in zh.parameters():
                p.zero_()
        args.resume_from_checkpoint = resume
        cb.on_train_begin(args, state, None)
        for k, v in zh.state_dict().items():
            assert torch.equal(v, saved[k]), (resume, k)
    f.unlink()
    args.resume_from_checkpoint = str(tmp_path / "checkpoint-25")
    with pytest.raises(RuntimeError):
        cb.on_train_begin(args, state, None)


def test_logz_depends_on_prompt_only_and_is_evaluated_for_each_row():
    """Audit C2: on a bidirectional model the prompt columns of a forward on prompt+corrupted completion encode the completion,
    so log Z must be pooled from a forward with the completion fully masked. Two completions of the same prompt -> same log Z."""
    m, t = make()
    with torch.no_grad():
        t.trafl_zhead.net[2].weight.normal_(); t.trafl_zhead.net[2].bias.fill_(0.3)     # non-zero head so a leak would show
    comp, pids, pmask, rc, last_pos = make_batch()
    pids[1] = pids[0].clone(); pmask[1] = pmask[0].clone()                                # rows 0, 1: same prompt, different completions
    _, st = t._trafl_micro_loss(m, [0, 1], pids, pmask, comp, rc, last_pos, 2.0)
    z = st["logz_list"]
    assert len(z) == 2 and abs(z[0] - z[1]) < 1e-6, z
