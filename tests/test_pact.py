"""PACT (notes/NOVEL_METHOD.md): pure helpers + trainer wiring on a tiny LLaDA-shaped CPU stub."""
import contextlib, itertools, math, os, sys, types
import torch
import torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pact"))
import pact_loss as DL
import lfpo_loss as LL
from pact_trainer import PACTTrainer, PACTValueHead


def test_plackett_luce_matches_bruteforce_and_topk_limit():
    torch.manual_seed(0)
    scores = torch.randn(1, 5); scores[0, 3] = float("-inf")           # 4 candidates
    tau = 0.7
    order = torch.tensor([[1, 4]])
    lp = DL.plackett_luce_logprob(scores, order, tau)
    # brute force: P(pick 1) * P(pick 4 | 1 removed)
    s = (scores[0] / tau)
    p1 = torch.softmax(s, 0)[1]
    s2 = s.clone(); s2[1] = float("-inf"); p2 = torch.softmax(s2, 0)[4]
    assert torch.allclose(lp, (p1 * p2).log(), atol=1e-6)
    # sum over all ordered pairs of distinct candidates = 1
    cands = [0, 1, 2, 4]; tot = 0.0
    for a, b in itertools.permutations(cands, 2):
        tot += DL.plackett_luce_logprob(scores, torch.tensor([[a, b]]), tau).exp().item()
    assert abs(tot - 1.0) < 1e-5
    # tau -> 0: the top-k order has log-prob -> 0, others -> -inf
    top = torch.argsort(scores[0], descending=True)[:2].unsqueeze(0)
    assert DL.plackett_luce_logprob(scores, top, 1e-3).item() > -1e-6
    assert DL.plackett_luce_logprob(scores, order, 1e-3).item() < -50 or top.tolist() == order.tolist()
    # pads ignored
    assert torch.allclose(DL.plackett_luce_logprob(scores, torch.tensor([[1, 4, -1]]), tau), lp)


def test_transition_sets_and_entropy():
    usteps = torch.tensor([[0, 0, 1, 1, 2, 2], [1, 0, 0, 2, 2, 1]])
    urank = torch.tensor([[1, 0, 0, 1, 1, 0], [0, 1, 0, 0, 1, 1]])
    S, block, order = DL.transition_sets(usteps, urank, torch.tensor([1, 0]), block_length=6)
    assert S.tolist() == [[False, False, True, True, False, False], [False, True, True, False, False, False]]
    assert block.tolist() == [0, 0]
    assert order.tolist() == [[2, 3], [2, 1]]                            # by within-step rank: row1 rank0 at pos 2, rank1 at pos 1
    H = DL.order_entropy(torch.tensor([[0.0, 0.0, float("-inf")]]), 1.0)
    assert abs(H.item() - math.log(2)) < 1e-6
    assert DL.order_entropy(torch.full((1, 3), float("-inf")), 1.0).item() == 0.0


# ---- wiring on a LLaDA-shaped stub: transformer.ff_out (LM head) + transformer.ln_f, disable_adapter(), config.d_model
V, C, P, B, D, BL = 17, 8, 3, 4, 6, 4
MASK, EOS = 16, 15
torch.manual_seed(3)


class Stub(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V + 1, D)
        self.pos = nn.Embedding(64, D)      # positional term: without it all masked slots share one hidden vector and
                                            # the PL order gradient is exactly zero by softmax shift-invariance
        self.transformer = nn.ModuleDict({"ln_f": nn.Identity(), "ff_out": nn.Linear(D, V, bias=False)})
        self.config = types.SimpleNamespace(d_model=D, vocab_size=V, eos_token_id=EOS)
        self.training = True

    @contextlib.contextmanager
    def disable_adapter(self):
        yield

    def forward(self, input_ids, attention_mask=None):
        h = self.emb(input_ids) + self.pos(torch.arange(input_ids.size(1), device=input_ids.device)).unsqueeze(0)
        h = self.transformer["ln_f"](h)
        return types.SimpleNamespace(logits=self.transformer["ff_out"](h))


class Cfg:
    pact_tau_order = 0.3; pact_beta = 1.0; pact_k = 3; pact_micro = 4; pact_value_lambda = 0.5; pact_token_term = True; pact_order_term = True
    pact_ref = "base"; pact_stopgrad_next = False; pact_value_log_scale = True; pact_head_clip = 5.0; lfpo_block_reduction = "mean"; lfpo_update_mode = "per_block"; lfpo_block_trajs = 2; lfpo_block_mode = "trajs"


def make():
    m = Stub()
    head = PACTValueHead(D, 8)
    m.transformer.add_module("pact_head", head)
    t = types.SimpleNamespace(pact=Cfg(), lfpo=Cfg(), args=types.SimpleNamespace(mask_token_id=MASK, block_length=BL, fast_paths=True), eos_token_id=EOS,
                              pact_head=head, pact_ordhead=None, accelerator=types.SimpleNamespace(device="cpu"))
    t._ref_context = types.MethodType(PACTTrainer._ref_context, t)
    t._pact_micro_loss = types.MethodType(PACTTrainer._pact_micro_loss, t)
    return m, t


def make_batch():
    # 4 trajectories of C=8 with 2 blocks of 4; UM=2 per step -> 4 steps; row 3 ends early (EOS from position 4)
    comp = torch.randint(0, 15, (B, C)); comp[3, 4:] = EOS
    usteps = torch.tensor([[0, 1, 0, 1, 2, 3, 3, 2], [1, 0, 1, 0, 3, 2, 2, 3], [0, 0, 1, 1, 2, 2, 3, 3], [1, 1, 0, 0, 2, 2, 2, 2]])
    urank = torch.tensor([[0, 1, 1, 0, 0, 0, 1, 1], [1, 0, 0, 1, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 0, 0, 0]])
    pids = torch.randint(0, 15, (B, P)); pmask = torch.ones(B, P, dtype=torch.bool)
    r = torch.tensor([1.0, 0.0, 0.5, 1.0])
    last_step, _ = LL.last_non_eos(comp, usteps, EOS)
    return comp, usteps, urank, pids, pmask, r, last_step


def test_pact_residual_is_zero_at_theta_equals_ref_with_zero_head_and_terminal_carries_reward():
    m, t = make()
    comp, usteps, urank, pids, pmask, r, last_step = make_batch()
    trans = [(0, 1), (1, 3), (2, 0), (3, 1)]          # (row, step); row 1 step 3 is terminal (last_step 3); row 3 last_step = 1 -> terminal too
    total, st = t._pact_micro_loss(m, trans, [1.0] * 4, pids, pmask, comp, usteps, urank, r, last_step, 4.0)
    # theta == ref (no adapter) -> tok_lr = ord_lr = 0; head zero-init -> log h = 0 -> residual = -(logh_next - 0) = 0 or -r/beta at terminal
    exp_res2 = (0.0 ** 2 + (-r[1] / 1.0) ** 2 + 0.0 ** 2 + (-r[3] / 1.0) ** 2)
    assert abs(st["res2_sum"] - exp_res2) < 1e-5 and abs(st["tok_lr_sum"]) < 1e-6 and abs(st["ord_lr_sum"]) < 1e-6
    assert st["n_term"] == 2.0
    # value regression (log scale) with log h = 0: (0 - r)^2 per state (2 states per non-terminal transition, 1 per terminal)
    exp_v = sum(2 * (0 - float(r[i])) ** 2 for i in (0, 2)) + sum((0 - float(r[i])) ** 2 for i in (1, 3))
    assert abs(st["vloss_sum"] - exp_v) < 1e-4
    assert abs(total.item() - (exp_res2 + 0.5 * exp_v) / 4.0) < 1e-5


def test_pact_gradient_raises_probability_of_rewarded_terminal_transition():
    m, t = make()
    comp, usteps, urank, pids, pmask, r, last_step = make_batch()
    trans = [(0, 3)]                                   # row 0, terminal step, reward 1 -> residual = -1 -> increase log-ratio
    total, _ = t._pact_micro_loss(m, trans, [1.0], pids, pmask, comp, usteps, urank, r, last_step, 1.0)
    total.backward()
    # gradient descent on the LM head should increase the committed tokens' logits at the committed positions of x_t
    x_t = LL.state_at_step(comp[:1], usteps[:1], torch.tensor([3]), MASK)
    S = usteps[0] == 3
    W = m.transformer["ff_out"].weight
    h = m.emb(torch.cat((pids[0], x_t[0]))).detach()      # [P+C, D]
    committed = [(int(pos), int(comp[0, pos])) for pos in S.nonzero(as_tuple=True)[0]]
    for pos, tok in committed:
        # d(logit_tok at pos)/dW = h_pos on row tok; descent direction = -grad; its effect on that logit:
        dlogit = -(W.grad[tok] @ h[P + pos]).item()
        assert dlogit > 0, (pos, tok, dlogit)


def test_pact_stopgrad_and_flags():
    m, t = make(); t.pact.pact_order_term = False
    comp, usteps, urank, pids, pmask, r, last_step = make_batch()
    trans = [(2, 1)]
    total, st = t._pact_micro_loss(m, trans, [1.0], pids, pmask, comp, usteps, urank, r, last_step, 1.0)
    assert st["ord_lr_sum"] == 0.0 or abs(st["ord_lr_sum"]) < 1e-6
    total.backward()                                   # runs


def test_order_head_zero_init_matches_no_head_and_grads_only_reach_head():
    m, t = make(); import torch.nn as nn
    oh = nn.Linear(D, 1); nn.init.zeros_(oh.weight); nn.init.zeros_(oh.bias)
    m.transformer.add_module("pact_ordhead", oh)
    t.pact_ordhead = oh
    comp, usteps, urank, pids, pmask, r, last_step = make_batch()
    trans = [(0, 1), (2, 0)]
    tot_h, st_h = t._pact_micro_loss(m, trans, [1.0, 1.0], pids, pmask, comp, usteps, urank, r, last_step, 2.0)
    t2_m, t2 = make(); t2.pact_ordhead = None
    tot_0, st_0 = t2._pact_micro_loss(t2_m, trans, [1.0, 1.0], pids, pmask, comp, usteps, urank, r, last_step, 2.0)
    assert abs(st_h["ord_lr_sum"] - st_0["ord_lr_sum"]) < 1e-5          # g == 0 at init -> identical order log-ratio
    # order gradient reaches the head; with token term off it must NOT reach the LM head through the order scores.
    # Use a TERMINAL transition of a rewarded trajectory: at the symmetric init the residual there is -r/beta != 0
    # (a non-terminal one has delta == 0 exactly, hence zero gradient d(delta^2) — not a wiring failure).
    t.pact.pact_token_term = False; t.pact.pact_value_lambda = 0.0
    trans = [(0, 3), (2, 0)]
    m.transformer['ff_out'].weight.grad = None
    tot, _ = t._pact_micro_loss(m, trans, [1.0, 1.0], pids, pmask, comp, usteps, urank, r, last_step, 2.0)
    tot.backward()
    assert oh.weight.grad is not None and oh.weight.grad.abs().sum() > 0
    lm_grad = m.transformer["ff_out"].weight.grad
    assert lm_grad is None or lm_grad.abs().max() < 1e-7                # confidences detached in the order score
    t.pact.pact_token_term = True; t.pact.pact_value_lambda = 0.5
