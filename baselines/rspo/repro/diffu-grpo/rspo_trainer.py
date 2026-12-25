# [BASELINE-REPRO] RSPO (Yu et al., arXiv:2605.10218 v1) built from the paper on d1's TRL stack. New file; see ../../SPEC.md.
# Inherited unchanged from d1's DiffuGRPOTrainer: generate (rollout sampler), reward computation, advantages r - group mean
# (= RSPO's unscaled advantage s_q = 1, App. F), _prepare_inputs. Overridden: compute_loss (Eq. 3.3 with the B.1 estimator).
import torch
import torch.nn.functional as F

from diffu_grpo_trainer import DiffuGRPOTrainer


def sample_rspo_masks(completion_mask, K, t_eps, generator, max_resample=100):
    """B.1 mask sets for every completion. completion_mask [B, L] (1 up to and including the first EOS).
    Returns is_mask [K, B, L] bool: within the completion, token masked w.p. t, t = (1 - eps) u + eps, u ~ U(0,1) per (k, i);
    a draw with no masked completion token is resampled (B.1, p. 15). Positions after the completion (post-EOS) are always
    masked and never scored (SPEC R4). Prompt tokens are never masked (SPEC R3)."""
    cm = completion_mask.bool().cpu()
    B, L = cm.shape
    out = torch.zeros(K, B, L, dtype=torch.bool)
    for k in range(K):
        for i in range(B):
            if not cm[i].any():
                raise RuntimeError("completion with no tokens")
            for _ in range(max_resample):
                t = (1 - t_eps) * torch.rand((), generator=generator).item() + t_eps
                m = (torch.rand(L, generator=generator) < t) & cm[i]
                if m.any():
                    break
            else:
                raise RuntimeError(f"no masked completion token after {max_resample} resamples")
            out[k, i] = m | ~cm[i]
    return out


def rspo_delta(lp_theta, lp_ref, scored):
    """Eq. 3.2 with the B.1 estimator: delta_i = (E_theta - E_ref) / L_c
       = (1/K) sum_k mean_{t in M_ik ∩ o_i} [log p_theta(x_t | .) - log p_ref(x_t | .)].
    lp_* [K, B, L] log-probabilities of the clean tokens; scored [K, B, L] bool = masked completion positions."""
    s = scored.to(lp_theta.dtype)
    per_k = ((lp_theta - lp_ref) * s).sum(-1) / s.sum(-1)
    return per_k.mean(0)


def rspo_loss(delta, adv, lam):
    """Eq. 3.3: delta_hat = delta - sg(mean_B delta), w = A - lambda sg(delta_hat), loss = -(1/N) sum w delta_hat."""
    delta_hat = delta - delta.mean().detach()
    w = adv - lam * delta_hat.detach()
    loss = -(w * delta_hat).mean()
    return loss, delta_hat, w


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


class RSPOTrainer(DiffuGRPOTrainer):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        args = self.args
        # USER 2026-10-08: mu = 1 (Algorithm 1 samples fresh completions every step)
        if self.num_iterations != 1:
            raise ValueError(f"[RSPO] num_iterations must be 1 (user decision 2026-10-08), got {self.num_iterations}")
        if self.beta != 0.0:
            raise ValueError("[RSPO] beta must be 0 (no KL term in Eq. 3.3)")
        # Lemma 1 / footnote 1: the loss micro-batch must be a union of complete prompt groups (TRL's RepeatRandomSampler
        # gives each rank consecutive runs of G copies).
        # USER 2026-10-09 (audit P N4): per_device == G, so a micro-batch is exactly one prompt group -> no left padding (the
        # model is called without an attention mask) and micro-batch centering = group centering.
        if args.per_device_train_batch_size != self.num_generations:
            raise ValueError(f"[RSPO] per_device_train_batch_size {args.per_device_train_batch_size} must equal "
                             f"num_generations {self.num_generations} (micro-batch = one complete prompt group)")

    def _generate_and_score_completions(self, inputs):
        assert_no_prompt_truncation(self, inputs)  # USER 2026-10-09 (audit R N4)
        return super()._generate_and_score_completions(inputs)

    def _mask_generator(self):
        s = (int(self.args.seed) * 1_000_003 + int(self.state.global_step) * 10_007
             + int(self.accelerator.process_index) * 101
             + int(self._step) % int(self.args.gradient_accumulation_steps)) % (2**63 - 1)  # resume-invariant (TRL resets _step)
        return torch.Generator().manual_seed(s)

    @staticmethod
    def _clean_token_logps(model, noisy, targets, prompt_len):
        logits = model(noisy).logits[:, prompt_len:, :].float()
        return torch.gather(F.log_softmax(logits, dim=-1), -1, targets.unsqueeze(-1)).squeeze(-1)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("The RSPOTrainer does not support returning outputs")
        args = self.args
        prompt_ids, completion_ids = inputs["prompt_ids"], inputs["completion_ids"]
        completion_mask, adv = inputs["completion_mask"], inputs["advantages"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        B, P = prompt_ids.shape
        L = completion_ids.size(1)
        K = args.rspo_K

        is_mask = sample_rspo_masks(completion_mask, K, args.rspo_t_eps, self._mask_generator(),
                                    args.rspo_max_resample).to(input_ids.device)
        noisy = input_ids.unsqueeze(0).repeat(K, 1, 1)
        comp = noisy[:, :, P:]
        comp[is_mask] = args.mask_id
        noisy[:, :, P:] = comp
        noisy = noisy.view(K * B, P + L)
        targets = completion_ids.unsqueeze(0).expand(K, B, L).reshape(K * B, L)

        # reference = the base model (adapter disabled), same masks (B.1 / App. F coupling), no gradient
        with torch.no_grad(), self.accelerator.unwrap_model(self.model).disable_adapter():
            lp_ref = self._clean_token_logps(self.model, noisy, targets, P).view(K, B, L)
        lp_theta = self._clean_token_logps(model, noisy, targets, P).view(K, B, L)

        scored = is_mask & completion_mask.bool().unsqueeze(0)
        delta = rspo_delta(lp_theta, lp_ref, scored)
        loss, delta_hat, w = rspo_loss(delta, adv.to(delta.dtype), args.rspo_lambda)

        mode = "eval" if self.control.should_evaluate else "train"
        g = self.accelerator.gather_for_metrics
        d = delta.detach()
        met = self._metrics[mode]
        met["rspo/var_B_delta"].append(g(d.var(unbiased=False).reshape(1)).mean().item())
        met["rspo/abs_batch_offset_raw"].append(g(d.mean().abs().reshape(1)).mean().item())
        met["rspo/abs_batch_offset_centered"].append(g(delta_hat.detach().mean().abs().reshape(1)).mean().item())
        met["rspo/mean_abs_w"].append(g(w.abs().mean().reshape(1)).mean().item())
        met["rspo/frac_w_opposes_A"].append(g((w * adv < 0).float().mean().reshape(1)).mean().item())
        frac = scored.float().sum(-1) / completion_mask.float().sum(-1).unsqueeze(0)
        met["rspo/masked_frac"].append(g(frac.mean().reshape(1)).mean().item())
        return loss
