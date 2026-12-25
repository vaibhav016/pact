import torch
import torch.nn.functional as F
from trl.trainer.utils import selective_log_softmax


def gumbel_sample(logits, config):
    '''
    Samples from logits (B x L x V) using the Gumbel-max trick with float64 for stability.
    Additionally, keeps track of the masks used for top-p/top-k sampling.
    '''
    mask = torch.ones_like(logits, dtype=torch.bool)
    if config.temperature == 0.0:
        return logits.argmax(dim=-1), mask
    logits /= config.temperature
    if config.top_k:
        remove_mask = logits < logits.topk(config.top_k)[0][..., -1, None]
        logits[remove_mask] = -torch.inf
        mask &= ~remove_mask
    if config.top_p < 1.0:
        sorted_logits, sorted_idx = logits.sort(descending=True)
        sorted_remove_mask = sorted_logits.softmax(dim=-1).cumsum(dim=-1) > config.top_p
        sorted_remove_mask[..., 0] = False
        remove_mask = torch.zeros_like(mask).scatter(-1, sorted_idx, sorted_remove_mask)
        logits[remove_mask] = -torch.inf
        mask &= ~remove_mask
    # use float64 for Gumbel-max, as mentioned in arXiv:2409.02908
    gumbel_noise = -torch.rand_like(logits, dtype=torch.float64).log()
    return (logits.exp() / gumbel_noise).argmax(dim=-1), mask


@torch.no_grad()
def generate(model, input_ids, config, attention_mask=None, mode="default", fast_head=False):
    '''
    dLLM generation based on https://github.com/ML-GSAI/LLaDA/blob/main/generate.py, with modifications for online RL
    (keeping track of top-p/top-k masks, unmasking steps, and token logprobs/entropies). Note this does NOT support
    arbitrary prompting, only left-to-right semi-AR generation (for now).

    `mode` can be one of two values, intended for finer memory control in different (train vs eval) settings:
    - "default": return ids along with sampling masks, unmask_steps, token_logps, and token_entropies
    - "ids_only": only return token ids
    `fast_head=True` (LFPO-repro, fast_paths.py; EXACT): compute the LM head only for the current block's positions
    instead of the full sequence (same logits at those positions; ~10 % fewer FLOPs, no B×L×V logits tensor).
    '''
    if fast_head:
        from fast_paths import forward_logits_at
    if config.unmasking not in ["low_confidence", "random", "entropy", "stochastic_confidence", "confidence_head"]:
        raise ValueError(f"{config.unmasking=} not recognized.")
    # PACT (notes/NOVEL_METHOD.md): 'stochastic_confidence' = the ORDER is a policy: positions are drawn sequentially without
    # replacement from softmax(c/tau) over the block's masked positions, c(x,i) = max_a log pi(a|x,i) at temperature 1
    # (tau = config.pact_tau_order; tau -> 0 recovers the low-confidence top-k rule up to sampled-vs-max confidence). The
    # within-step pick order is recorded in `unmask_rank` (6th output) so the Plackett-Luce log-probability of the taken
    # order can be evaluated later under any model.
    pact_order = config.unmasking == "stochastic_confidence"
    pact_tau = float(getattr(config, "pact_tau_order", 0.2))
    # decoupled order head (PACT Part V #3): order score = clean confidence + g_psi(x)_i; used by the stochastic order
    # (rollouts) and by 'confidence_head' (deterministic eval ranking by c + g). The head lives at transformer.pact_ordhead.
    ordhead = None
    if getattr(config, "pact_order_head", False) or config.unmasking == "confidence_head":
        from fast_paths import find_transformer, forward_logits_hidden_at as _flh
        tr_ = find_transformer(model)
        ordhead = getattr(tr_, "pact_ordhead", None)
        if config.unmasking == "confidence_head" and ordhead is None:
            raise ValueError("unmasking='confidence_head' needs transformer.pact_ordhead (load it before generate())")
    if mode not in ["default", "ids_only"]:
        raise ValueError(f"{mode=} not a valid mode for generate().")
    device = model.device
    B, P = input_ids.size()
    C = config.max_completion_length
    BL = config.block_length
    MASK_ID = config.mask_token_id
    EOS_ID = model.config.eos_token_id
    UM = C // config.sampling_steps

    x = torch.cat((input_ids, torch.full((B, C), MASK_ID, dtype=torch.long, device=device)), dim=1)

    if attention_mask is not None:
        attention_mask = torch.cat((attention_mask, torch.ones((B, C), dtype=torch.bool, device=device)), dim=1)
    
    unmask_steps = -torch.ones((B, C), dtype=torch.long, device=device)
    unmask_rank = -torch.ones((B, C), dtype=torch.long, device=device) if pact_order else None
    if mode == "default":
        sampling_masks = torch.ones((B, C, model.config.vocab_size), dtype=torch.bool, device=device)
        token_logps = torch.zeros_like(unmask_steps, dtype=torch.float)
        token_entropies = torch.zeros_like(token_logps)

    # performs a single unmasking step on the given block for masked rows only
    def unmask(block, step, row_mask):
        i, j = block * BL, (block + 1) * BL
        attn_mask = attention_mask[row_mask] if attention_mask is not None else None
        g_block = None
        if ordhead is not None:
            logits_block, hid_block = _flh(model, x[row_mask], lambda h: h[:, P+i:P+j], lambda h: h[:, P+i:P+j], attention_mask=attn_mask)
            logits_block = logits_block.float()
            g_block = ordhead(hid_block.float()).squeeze(-1)                            # [b, BL]
        elif fast_head:
            logits_block = forward_logits_at(model, x[row_mask], lambda h: h[:, P+i:P+j], attention_mask=attn_mask).float()
        else:
            logits_block = model(x[row_mask], attention_mask=attn_mask).logits[:, P+i:P+j].float()

        if pact_order:   # clean (T=1) confidences BEFORE gumbel_sample modifies the logits in place
            clean_conf = F.log_softmax(logits_block, dim=-1).max(dim=-1).values          # [b, BL]
        # note gumbel_sample modifies logits (temperature, top-k, top-p)
        sampled_tokens, mask = gumbel_sample(logits_block, config)

        if mode == "default" or config.unmasking == "entropy":
            logps = F.log_softmax(logits_block, dim=-1)
            entropies = -torch.where(logps.isfinite(), logps.exp() * logps, 0.0).sum(dim=-1)
        sampled_logps = selective_log_softmax(logits_block, sampled_tokens)
        
        if config.unmasking == "confidence_head":
            scores = sampled_logps + g_block                                            # deterministic: rank by c + g
        elif config.unmasking == "low_confidence":
            scores = sampled_logps
        elif config.unmasking == "random":
            scores = torch.rand_like(sampled_logps)
        else:
            scores = -entropies

        scores[unmask_steps[row_mask, i:j] != -1] = -torch.inf  # ignore already unmasked tokens
        row_idx = torch.arange(B, device=device).unsqueeze(1)[row_mask]
        if pact_order:
            avail = unmask_steps[row_mask, i:j] == -1
            score_o = clean_conf if g_block is None else clean_conf + g_block            # + decoupled head, if present
            logit_o = (score_o / pact_tau).masked_fill(~avail, -torch.inf)               # [b, BL]
            b_ = logit_o.size(0); col_idx = torch.empty((b_, UM), dtype=torch.long, device=device)
            ar = torch.arange(b_, device=device)
            for rnk in range(UM):                                                          # sequential sampling w/o replacement
                probs = torch.softmax(logit_o.double(), dim=-1)
                pick = torch.multinomial(probs, 1).squeeze(1)
                col_idx[:, rnk] = pick
                logit_o[ar, pick] = -torch.inf
            unmask_rank[row_idx, i + col_idx] = torch.arange(UM, device=device).unsqueeze(0).expand(b_, -1)
        else:
            col_idx = scores.topk(UM, sorted=False)[1]

        x[row_idx, P+i+col_idx] = sampled_tokens.gather(-1, col_idx)
        unmask_steps[row_idx, i+col_idx] = step
        if mode == "default":
            row_range = torch.arange(mask.size(0), device=device).unsqueeze(1)
            sampling_masks[row_idx, i+col_idx] = mask[row_range, col_idx]
            token_logps[row_idx, i+col_idx] = sampled_logps.gather(-1, col_idx)
            token_entropies[row_idx, i+col_idx] = entropies.gather(-1, col_idx)

    step = 0
    removed_rows = torch.zeros(B, dtype=torch.bool, device=device)
    for block in range(C // BL):
        # if the previous block is all eos, we can remove that row from the batch
        prev_eos_rows = ~removed_rows & (x[:, P + (block - 1) * BL : P + block * BL] == EOS_ID).all(dim=1)
        removed_rows |= prev_eos_rows

        # set remaining tokens to eos
        x[prev_eos_rows, P + block * BL:] = EOS_ID
        unmask_steps[prev_eos_rows, block * BL:] = step
        
        if removed_rows.all():
            break

        while step < (block + 1) * BL // UM:
            unmask(block, step, ~removed_rows)
            step += 1

    if mode == "default":
        if pact_order:
            return x, sampling_masks, unmask_steps, token_logps, token_entropies, unmask_rank
        return x, sampling_masks, unmask_steps, token_logps, token_entropies
    else:
        return x
