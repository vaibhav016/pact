"""
fast_paths.py — EXACT (implementation-only) speed/memory optimizations for LLaDA rollouts and losses (LFPO-repro,
2026-08-18; DEVIATIONS D15). Nothing here changes the algorithm: the same logits are computed at the positions that
are actually used; everything else is skipped.

1. `deferred_lm_head(model)` / `forward_hidden(...)`: run the LLaDA transformer WITHOUT its LM head (ff_out, 4096×126464,
   ~10 % of the FLOPs and 5–11 GB of logits per forward at our batch sizes) and return the post-`ln_f` hidden states; the
   (LoRA-wrapped) head is then applied by the caller ONLY to the positions it needs — the 12 positions of the current
   block in the sampler, the UM tokens unmasked at an MC timestep in AGRPO's ratio, the masked completion positions in
   LFPO's CE. Implemented by temporarily swapping `transformer.ff_out` for `nn.Identity()` around the forward call
   (LLaDA computes `logits = ff_out(ln_f(x))`, `scale_logits=false`), so the returned "logits" ARE the hidden states.
2. `strip_left_padding(...)`: drop the leading columns that are padding in EVERY row of a (micro-)batch and pass
   attention_mask=None when nothing is masked. Exact for LLaDA (bidirectional attention with a key-padding mask + RoPE,
   which depends on relative positions only); it removes wasted tokens and lets LLaDA's forward take the mask-free path,
   where torch SDPA dispatches to its FlashAttention kernel (LLaDA only builds an attention bias if the mask contains a 0).
"""
import contextlib
import torch
import torch.nn as nn


def _unwrap(model):
    m = model
    for _ in range(6):
        if hasattr(m, "module"):            # DistributedDataParallel
            m = m.module
        elif hasattr(m, "base_model") and hasattr(m.base_model, "model"):   # PeftModel -> LoraModel -> LLaDAModelLM
            m = m.base_model.model
        else:
            break
    return m


def find_transformer(model):
    """The LLaDA `transformer` ModuleDict (holds ff_out = LM head, ln_f, blocks)."""
    for name, mod in _unwrap(model).named_modules():
        if name.endswith("transformer") and hasattr(mod, "ff_out") and hasattr(mod, "ln_f"):
            return mod
    raise RuntimeError("fast_paths: could not find the LLaDA transformer module (expected …transformer with ff_out/ln_f)")


def lm_head(model):
    """The (possibly LoRA-wrapped) LM head module."""
    return find_transformer(model).ff_out


@contextlib.contextmanager
def deferred_lm_head(model):
    """Inside this context the model's forward returns post-ln_f hidden states in `.logits` (LM head not applied)."""
    tr = find_transformer(model)
    head = tr.ff_out
    tr.ff_out = nn.Identity()
    try:
        yield head
    finally:
        tr.ff_out = head


def _head_weight_dtype(head):
    base = getattr(head, "base_layer", head)          # PEFT lora.Linear -> its frozen base nn.Linear
    w = getattr(base, "weight", None)
    return w.dtype if w is not None else None


def forward_hidden(model, input_ids, attention_mask=None):
    """Hidden states [B, L, d_model] after the final layer norm, i.e. logits = lm_head(hidden).
    Returned in the LM head's weight dtype (bf16): accelerate's mixed-precision wrapper converts model OUTPUTS to fp32
    (that is why the full logits were fp32 tensors), and outside autocast (the sampler) an fp32 input would not match the
    bf16 head weight. Inside autocast the cast is a no-op for the matmul's precision (autocast computes in bf16)."""
    with deferred_lm_head(model) as head:
        out = model(input_ids, attention_mask=attention_mask)
    h = out.logits
    wdtype = _head_weight_dtype(head)
    if wdtype is not None and h.dtype != wdtype:
        h = h.to(wdtype)
    return h


class _SelectiveHead(nn.Module):
    """Stand-in for `transformer.ff_out` that applies the real (LoRA-wrapped) LM head only to `select(hidden)`.
    Lives INSIDE the model's forward, so the head parameters are used within the DDP-wrapped forward (DDP's reducer
    otherwise reports 'Expected to mark a variable ready only once' when a parameter is first seen as unused in forward
    and then receives a gradient from an outside call — as happened with the deferred-head variant under
    find_unused_parameters=True)."""
    def __init__(self, head, select):
        super().__init__()
        self.head = head
        self.select = select

    def forward(self, x):
        h = self.select(x) if self.select is not None else x
        wdtype = _head_weight_dtype(self.head)
        if wdtype is not None and h.dtype != wdtype:
            h = h.to(wdtype)
        return self.head(h)


@contextlib.contextmanager
def selective_lm_head(model, select):
    tr = find_transformer(model)
    head = tr.ff_out
    tr.ff_out = _SelectiveHead(head, select)
    try:
        yield
    finally:
        tr.ff_out = head


def forward_logits_at(model, input_ids, select, attention_mask=None):
    """Logits of the LM head applied ONLY to `select(hidden)` where hidden = ln_f(x) [B, L, d]; e.g.
    select = lambda h: h[:, a:b]  ->  [B, b-a, V]      (sampler: current block)
    select = lambda h: h[:, -C:][mask]  ->  [N, V]      (loss positions).
    Exact: identical to model(...).logits at those positions; the B×L×V logits are never materialized."""
    with selective_lm_head(model, select):
        out = model(input_ids, attention_mask=attention_mask)
    return out.logits


def strip_left_padding(input_ids, attention_mask):
    """Remove leading columns that are padding (mask 0) in ALL rows; return (input_ids, attention_mask_or_None, n_stripped)."""
    if attention_mask is None:
        return input_ids, None, 0
    m = attention_mask.bool()
    if bool(m.all()):
        return input_ids, None, 0
    first_real = m.float().argmax(dim=1)          # index of the first non-pad token per row (masks are left-padded)
    n = int(first_real.min().item())
    if n > 0:
        input_ids, m = input_ids[:, n:], m[:, n:]
    if bool(m.all()):
        return input_ids, None, n
    return input_ids, m, n


class _SelectiveHeadCapture(_SelectiveHead):
    """_SelectiveHead that additionally evaluates a value head on pool(hidden) (hidden = ln_f output [B, L, d]) INSIDE the
    model forward (PACT): the value head's parameters are then used within the DDP-wrapped forward like the LM head's."""
    def __init__(self, head, select, pool, value_head=None):
        super().__init__(head, select)
        self.pool = pool
        self.value_head = value_head
        self.captured = None

    def forward(self, x):
        pooled = self.pool(x)
        self.captured = self.value_head(pooled) if self.value_head is not None else pooled
        return super().forward(x)


def forward_logits_hidden_at(model, input_ids, select, pool, attention_mask=None, value_head=None):
    """Like forward_logits_at, additionally returns value_head(pool(hidden)) (or pool(hidden) if no value head) computed
    inside the forward: (logits_at_select, captured)."""
    tr = find_transformer(model)
    head = tr.ff_out
    cap = _SelectiveHeadCapture(head, select, pool, value_head)
    tr.ff_out = cap
    try:
        out = model(input_ids, attention_mask=attention_mask)
    finally:
        tr.ff_out = head
    return out.logits, cap.captured
