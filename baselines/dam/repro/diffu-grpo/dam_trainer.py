# [BASELINE-REPRO] DAM (So et al., ICLR 2026, arXiv:2602.07132 v2) built from the paper on d1's TRL stack. New file; see
# ../../SPEC.md (§1.4 derives the per-sample form used here).
#
# One optimizer step (USER 2026-10-08: L = 1 inner step per rollout round; per GPU micro-batch = ONE training state with
# K = 12 continuations; 2 accumulation micro-batches; 8 GPUs):
#   Alg. 1 line 2-3  d1's generate (inherited) writes one rollout X1 for this rank's prompt; the round's buffer is that rollout
#   line 5           t ~ U[0,1]; X_t = X1 with each completion token kept w.p. t (reciprocal projection, linear schedule)
#   line 6           K continuations from X_t under ubar = stopgrad(current model) at temperature 1, d1's blocks filled
#                    left to right, uniformly random positions inside a block (USER 2026-10-09); every written token's
#                    log-prob under ubar and under the base (adapter disabled)
#   line 7           (Y_k, Z_k) = (first jump, end point) of trajectory k; all K used (USER 2026-10-09, dam_use_all_k)
#   line 8           c_k = (pi_base(Y_k)/pi_ubar(Y_k)) * a_hat_t(Y_k; Z_k, {X1^(j)}) = K * softmax_j(log w_j + r_j)_k (Eq. 13, 41)
#   line 9           Eq. 11 with gKL (Eq. 14): w_t [rho - c + c log c - c log rho], rho = pi_theta(Y)/pi_ubar(Y) (position
#                    factor 1/|M| cancels); gradient w_t (rho - c) grad log pi_theta(Y | X_t)
# Inherited unchanged from DiffuGRPOTrainer: generate, add_gumbel_noise, get_num_transfer_tokens, _prepare_inputs, rewards.
import math

import torch
import torch.nn.functional as F
from accelerate.utils import gather_object  # noqa: F401  (kept for parity with d1's imports)
from trl.data_utils import is_conversational
from trl.models import unwrap_model_for_generation
from trl.trainer.grpo_trainer import RepeatRandomSampler

from diffu_grpo_trainer import DiffuGRPOTrainer


def reciprocal_projection(L, t, generator):
    """p^base_{t|0,1}(. | X0 = all masks, X1) for a masked model with kappa_t = t: each of the L completion tokens of X1 is
    kept (unmasked) independently w.p. t. Returns a bool [L] mask of positions that are MASKED in X_t."""
    return torch.rand(L, generator=generator) >= t


def block_schedule(n_masked, tokens_per_step, first_one):
    """Tokens written per decode step for one block with n_masked masked positions: d1 writes `tokens_per_step` per step
    (N/2 steps for N tokens). With first_one, the very first step writes one token (a Q_mask jump, SPEC D10) and the rest
    follows at the d1 rate. Remainders go to the earliest steps, as d1's get_num_transfer_tokens does."""
    sched = []
    n = int(n_masked)
    if n <= 0:
        return sched
    if first_one:
        sched.append(1)
        n -= 1
    if n > 0:
        steps = math.ceil(n / tokens_per_step)
        base, rem = divmod(n, steps)
        sched += [base + (1 if i < rem else 0) for i in range(steps)]
    return sched


def dam_coefficients(logw, r):
    """c_k = K softmax_j(log w_j + r_j)_k: Eq. 13's importance-weighted adjoint times pi_base(Y_k)/pi_ubar(Y_k), with
    g = -r, numerator path ratio from Y_k and denominator self-normalised over the K trajectories from X_t (SPEC §1.4)."""
    ell = logw + r
    return ell.numel() * torch.softmax(ell, dim=0)


def dam_gkl_loss(lp_theta, lp_ubar, c, weight=1.0):
    """Eq. 11 + Eq. 14 per sampled first jump, divided by the jump-rate factor lambda^base_t unless weight carries it:
    (1/Q^ubar) D_gKL(Q^theta, Q^base a_hat) = rho - c + c log c - c log rho, rho = exp(lp_theta - lp_ubar)."""
    log_rho = lp_theta - lp_ubar.detach()
    rho = torch.exp(log_rho)
    c = c.detach()
    return weight * (rho - c + torch.xlogy(c, c) - c * log_rho)


def assert_no_prompt_truncation(trainer, inputs):
    """[BASELINE-REPRO] d1 left-slices prompt_ids to max_prompt_length (diffu_grpo_trainer.py:399-401) silently; tokenize the
    prompts exactly as the parent does (l. 386-395) and refuse to train on a prompt that would be cut."""
    from trl.data_utils import maybe_apply_chat_template
    if trainer.max_prompt_length is None:
        return
    texts = [maybe_apply_chat_template(ex, trainer.processing_class)["prompt"] for ex in inputs]
    lens = [len(x) for x in trainer.processing_class(text=texts, add_special_tokens=False)["input_ids"]]
    if max(lens) > trainer.max_prompt_length:
        raise RuntimeError(f"prompt of {max(lens)} tokens > max_prompt_length {trainer.max_prompt_length}: it would be truncated")


class DAMTrainer(DiffuGRPOTrainer):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        if self.num_iterations != 1:
            raise ValueError(f"[DAM] num_iterations (L) must be 1 (user decision 2026-10-08), got {self.num_iterations}")
        if self.beta != 0.0:
            raise ValueError("[DAM] beta must be 0 (Eq. 11 has no extra KL term)")
        if self.args.per_device_train_batch_size != 1:
            raise ValueError("[DAM] per_device_train_batch_size must be 1: one training state per GPU micro-batch "
                             "(user decision 2026-10-08); its K continuations are the paper's batch of 12")
        if self.args.dam_cont_order not in ("random", "low_confidence"):
            raise ValueError(f"[DAM] dam_cont_order must be 'random' or 'low_confidence', got {self.args.dam_cont_order!r}")

    def _get_train_sampler(self):
        # DAM uses no prompt groups: every rank's micro-batch is a distinct prompt (TRL's sampler with mini_repeat_count 1).
        # num_generations stays a nominal value only to pass TRL's divisibility check; nothing in the loss reads it.
        eff = self.args.per_device_train_batch_size * self.accelerator.num_processes * self.args.gradient_accumulation_steps
        return RepeatRandomSampler(data_source=self.train_dataset, mini_repeat_count=1, batch_size=eff,
                                   repeat_count=self.num_iterations, seed=self.args.seed)

    def _generate_and_score_completions(self, inputs):
        assert_no_prompt_truncation(self, inputs)
        out = super()._generate_and_score_completions(inputs)  # d1 rollout + rewards (logging); advantages unused
        out["dam_examples"] = inputs
        return out

    def _local_generator(self):
        s = (int(self.args.seed) * 1_000_003 + int(self.state.global_step) * 10_007
             + int(self.accelerator.process_index) * 101
             + int(self._step) % int(self.args.gradient_accumulation_steps)) % (2**63 - 1)  # resume-invariant (TRL resets _step)
        return torch.Generator().manual_seed(s)

    @torch.no_grad()
    def continue_from(self, model, base_ctx, x_t, prompt_len, K):
        """Alg. 1 line 6: K continuations of x_t [1, P+L]. Returns X1 [K, P+L], first-jump (pos, tok, lp_ubar, lp_base) [K],
        log w [K] = sum over every written token of log pi_base - log pi_ubar (Eq. 41). Blocks are filled left to right
        (d1's semi-AR structure); inside a block the written positions are uniformly random (dam_cont_order="random",
        USER 2026-10-09), the first step writes one token (the first jump Y: a uniformly random masked position of the
        earliest masked block), later steps dam_cont_tokens_per_step tokens."""
        args = self.args
        mask_id, T, bl = args.mask_id, args.dam_cont_temperature, args.block_length
        x = x_t.repeat(K, 1)
        L = x.size(1) - prompt_len
        if L % bl:
            raise ValueError(f"completion length {L} is not a multiple of block_length {bl}")
        logw = torch.zeros(K, dtype=torch.float64, device=x.device)
        first = None
        rows = torch.arange(K, device=x.device)
        for b in range(L // bl):
            s, e = prompt_len + b * bl, prompt_len + (b + 1) * bl
            n_b = int((x[0, s:e] == mask_id).sum())
            if bool(((x[:, s:e] == mask_id).sum(1) != n_b).any()):
                raise RuntimeError("continuations disagree on the masked count of a block")
            for n_tok in block_schedule(n_b, args.dam_cont_tokens_per_step, args.dam_first_jump_one_token and first is None):
                # only the current block can be written (earlier blocks are complete); .clone() + del frees the full
                # [K, P+L, V] outputs at once (audit B N2: a slice view would keep both alive)
                out = model(x).logits
                logits = out[:, s:e].clone()
                del out
                with base_ctx():
                    out = model(x).logits
                    base_logits = out[:, s:e].clone()
                    del out
                # D13 (USER 2026-10-12): [MASK] is in LLaDA's vocabulary and a temperature-1 draw can pick it, which left a
                # masked token in a finished continuation (DAM Countdown, round ~564). Forbid it under both ubar and the base:
                # the gumbel noise of every real token is unchanged, so the draw differs only where [MASK] would have won, and
                # both log-probs are renormalised over real tokens.
                logits[..., mask_id] = -float("inf")
                base_logits[..., mask_id] = -float("inf")
                mask_b = x[:, s:e] == mask_id
                x0 = torch.argmax(self.add_gumbel_noise(logits, temperature=T, dtype=torch.float64), dim=-1)
                if args.dam_cont_order == "random":
                    # USER 2026-10-09: any-order inside d1's blocks — the written positions are a uniformly random subset
                    # of the block's masked positions, independent of the model, so the position factor is identical
                    # under ubar and the base and Eq. 41's token-only ratio (and the 1/Q weight) is exact
                    score = torch.rand(mask_b.shape, device=x.device, dtype=torch.float64)
                else:  # "low_confidence": d1's rule (positions depend on the model; ratio then approximate)
                    score = torch.gather(F.softmax(logits.to(torch.float64), dim=-1), -1, x0.unsqueeze(-1)).squeeze(-1)
                score = torch.where(mask_b, score, torch.full_like(score, -float("inf")))
                sel = torch.topk(score, k=n_tok, dim=-1).indices  # [K, n_tok], block coordinates
                tok = torch.gather(x0, 1, sel)
                r_ = rows.unsqueeze(1)
                lp_u = torch.log_softmax(logits[r_, sel].double() / T, -1).gather(-1, tok.unsqueeze(-1)).squeeze(-1)
                lp_b = torch.log_softmax(base_logits[r_, sel].double(), -1).gather(-1, tok.unsqueeze(-1)).squeeze(-1)
                del logits, base_logits
                logw += (lp_b - lp_u).sum(1)
                sel = sel + s
                if first is None:
                    first = (sel[:, 0].clone(), tok[:, 0].clone(), lp_u[:, 0].clone(), lp_b[:, 0].clone())
                x.scatter_(1, sel, tok)
        if first is None:
            raise RuntimeError("x_t has no masked completion token")
        if bool((x[:, prompt_len:] == mask_id).any()):
            raise RuntimeError("continuation left masked tokens")
        return x, first, logw

    def _score(self, x1, prompt_len, example):
        """Rewards of K continuations with the trainer's reward functions, called as d1's _generate_and_score_completions
        calls them (same kwargs, same nansum over components with reward_weights)."""
        K = x1.size(0)
        texts = self.processing_class.batch_decode(x1[:, prompt_len:], skip_special_tokens=True)
        prompt = example["prompt"]
        if is_conversational(example):
            completions = [[{"role": "assistant", "content": t}] for t in texts]
        else:
            completions = texts
        keys = [k for k in example if k not in ["prompt", "completion"]]
        kwargs = {k: [example[k]] * K for k in keys}
        dev = x1.device
        rpf = torch.zeros(K, len(self.reward_funcs), device=dev)
        for i, fn in enumerate(self.reward_funcs):
            vals = fn(prompts=[prompt] * K, completions=completions, step=self._step, run_name=self.args.output_dir, **kwargs)
            rpf[:, i] = torch.tensor([v if v is not None else torch.nan for v in vals], dtype=torch.float32, device=dev)
        return (rpf * self.reward_weights.to(dev).unsqueeze(0)).nansum(dim=1)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("The DAMTrainer does not support returning outputs")
        args = self.args
        prompt_ids, completion_ids = inputs["prompt_ids"], inputs["completion_ids"]
        if prompt_ids.size(0) != 1:
            raise RuntimeError("DAM expects one training state per micro-batch")
        P, L, K = prompt_ids.size(1), completion_ids.size(1), args.dam_K
        x1 = torch.cat([prompt_ids, completion_ids], dim=1)
        gen = self._local_generator()

        for _ in range(args.dam_max_resample):  # line 5
            t = torch.rand((), generator=gen).item()
            masked = reciprocal_projection(L, t, gen)
            if masked.any():
                break
        else:
            raise RuntimeError("could not draw an X_t with a masked completion token")
        masked = masked.to(x1.device)
        x_t = x1.clone()
        x_t[0, P:][masked] = args.mask_id

        with unwrap_model_for_generation(self.model_wrapped, self.accelerator) as unwrapped:  # lines 6-7, ubar = stopgrad
            peft_model = self.accelerator.unwrap_model(self.model)
            cont, (pos, tok, lp_u, lp_b), logw = self.continue_from(unwrapped, peft_model.disable_adapter, x_t, P, K)
        r = self._score(cont, P, inputs["dam_examples"][0]).double()
        c = dam_coefficients(logw, r)  # line 8

        if args.dam_use_all_k:
            ks = torch.arange(K, device=x1.device)
        else:
            ks = torch.randint(K, (1,), generator=gen).to(x1.device)
        logits = model(x_t).logits[0, pos[ks]].float()  # line 9: one gradient forward of theta on X_t
        lp_theta = torch.log_softmax(logits / args.dam_cont_temperature, dim=-1).gather(-1, tok[ks].unsqueeze(-1)).squeeze(-1)
        weight = float(masked.sum()) / max(1.0 - t, 1e-6) if args.dam_rate_weight else 1.0
        per = dam_gkl_loss(lp_theta.double(), lp_u[ks], c[ks], weight)
        loss = per.mean().float()

        mode = "eval" if self.control.should_evaluate else "train"
        g = self.accelerator.gather_for_metrics
        met = self._metrics[mode]
        sm = c / K

        def put(name, v):
            met[name].append(g(torch.as_tensor(float(v), device=x1.device).reshape(1)).mean().item())
        put("dam/t", t)
        put("dam/masked_tokens", masked.sum().item())
        put("dam/cont_reward_mean", r.mean().item())
        put("dam/logw_mean", logw.mean().item())
        put("dam/logw_std", logw.std().item() if K > 1 else 0.0)
        put("dam/ess_over_K", (1.0 / (sm * sm).sum()).item() / K)
        put("dam/c_selected", c[ks].mean().item())
        put("dam/log_rho_selected", (lp_theta.detach().double() - lp_u[ks]).mean().item())
        put("dam/lp_base_minus_ubar_first", (lp_b[ks] - lp_u[ks]).mean().item())
        return loss
