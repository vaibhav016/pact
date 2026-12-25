"""CPU tests for agrpo/fast_paths.py (exact fast paths): deferred LM head == full forward, padding strip logic."""
import os, sys, types
import torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pact"))
import fast_paths as FP

torch.manual_seed(0)


class _Transformer(nn.Module):
    def __init__(self, d=8, V=11):
        super().__init__()
        self.ln_f = nn.LayerNorm(d)
        self.ff_out = nn.Linear(d, V, bias=False)
        self.blocks = nn.ModuleList([nn.Linear(d, d) for _ in range(2)])
        for i, b in enumerate(self.blocks):
            b.ff_out = nn.Linear(d, d)   # per-block ff_out (MLP down-proj) must NOT be picked up as the LM head


class _Inner(nn.Module):        # ~ LLaDAModel
    def __init__(self):
        super().__init__()
        self.transformer = _Transformer()
        self.emb = nn.Embedding(50, 8)

    def forward(self, input_ids, attention_mask=None):
        x = self.emb(input_ids)
        for b in self.transformer.blocks:
            x = torch.tanh(b(x))
        x = self.transformer.ln_f(x)
        return types.SimpleNamespace(logits=self.transformer.ff_out(x))


class _LM(nn.Module):           # ~ LLaDAModelLM
    def __init__(self):
        super().__init__()
        self.model = _Inner()

    def forward(self, input_ids, attention_mask=None):
        return self.model(input_ids, attention_mask=attention_mask)


def test_forward_hidden_and_head_reproduce_full_logits_and_restore_head():
    m = _LM()
    ids = torch.randint(0, 50, (3, 7))
    full = m(ids).logits
    head = FP.lm_head(m)
    assert head is m.model.transformer.ff_out
    h = FP.forward_hidden(m, ids)
    assert h.shape == (3, 7, 8)
    assert torch.allclose(head(h), full, atol=1e-6)
    # head restored after the context, and selective application matches the full logits at those positions
    assert isinstance(m.model.transformer.ff_out, nn.Linear) and m(ids).logits.shape == full.shape
    pos = torch.zeros(3, 7, dtype=torch.bool); pos[0, 2] = True; pos[2, 6] = True
    assert torch.allclose(head(h[pos]), full[pos], atol=1e-6)


def test_deferred_head_restores_on_exception():
    m = _LM()
    try:
        with FP.deferred_lm_head(m):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert isinstance(m.model.transformer.ff_out, nn.Linear)


def test_strip_left_padding():
    ids = torch.tensor([[0, 0, 5, 6, 7], [0, 0, 0, 8, 9]])
    mask = torch.tensor([[0, 0, 1, 1, 1], [0, 0, 0, 1, 1]])
    out, m, n = FP.strip_left_padding(ids, mask)
    assert n == 2 and out.shape == (2, 3) and m is not None and m.tolist() == [[True, True, True], [False, True, True]]
    # all rows same length -> mask dropped entirely
    ids2 = torch.tensor([[0, 0, 5, 6], [0, 0, 8, 9]]); mask2 = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1]])
    out2, m2, n2 = FP.strip_left_padding(ids2, mask2)
    assert n2 == 2 and m2 is None and out2.tolist() == [[5, 6], [8, 9]]
    # no padding at all -> unchanged, mask None
    out3, m3, n3 = FP.strip_left_padding(ids2, torch.ones_like(mask2))
    assert n3 == 0 and m3 is None and torch.equal(out3, ids2)
    # attention_mask None passthrough
    assert FP.strip_left_padding(ids2, None)[1] is None


def test_forward_logits_at_matches_full_logits_and_restores_head():
    m = _LM()
    ids = torch.randint(0, 50, (3, 7))
    full = m(ids).logits
    pos = torch.zeros(3, 7, dtype=torch.bool); pos[0, 2] = True; pos[2, 6] = True; pos[1, 0] = True
    out = FP.forward_logits_at(m, ids, lambda h: h[pos])
    assert out.shape == (3, 11) and torch.allclose(out, full[pos], atol=1e-6)
    out2 = FP.forward_logits_at(m, ids, lambda h: h[:, 2:5])
    assert out2.shape == (3, 3, 11) and torch.allclose(out2, full[:, 2:5], atol=1e-6)
    assert isinstance(m.model.transformer.ff_out, nn.Linear)          # head restored
    # gradients flow to the head through the selective path (used INSIDE forward)
    m.zero_grad(); FP.forward_logits_at(m, ids, lambda h: h[pos]).sum().backward()
    assert m.model.transformer.ff_out.weight.grad is not None and m.model.transformer.ff_out.weight.grad.abs().sum() > 0
