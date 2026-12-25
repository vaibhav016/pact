"""trafl_trainer.py — TraFL (Ahmadi, Parthasarathi & Cui, arXiv:2605.13935), implemented as a third trainer beside PACT/PACT:
Trajectory Balance against the reward-tilted frozen reference, with a masked-reconstruction surrogate for the trajectory
log-probability and a learned prompt-level normaliser log Z(x). Built on LFPOTrainer's rollout/reward pipeline; no
PACT/LFPO/AGRPO code is modified. Opt-in via train_trafl.py + TraFLConfig (trafl_* flags).

Per completion y of prompt x (Alg. 1, Eq. 2-4):
    lp_theta(y) = (1/K) sum_k (1/l_k) sum_{i in m_k} log pi_theta(y_i | y^{m_k}, x)     m_k: K antithetic masks, non-EOS only
    lp_ref(y)   = the same with the LoRA adapters disabled (no grad), SAME masks
    delta(y)    = lp_theta - lp_ref - beta * (r - mean_group r) + log Z_phi(x)
    L           = mean over the device's completions of delta^2      (DDP averages across devices)
One gradient update per rollout batch (Alg. 1, "exactly one gradient update"): micro-batches accumulate under no_sync and the
last one is returned to the HF Trainer, whose backward reduces and steps. trafl_updates_per_iter > 1 switches to PACT's
per-block manual stepping (ablation only).
log Z_phi(x): 2-layer MLP on the mean-pooled prompt hidden states with the backbone DETACHED (Sec. 4.1), evaluated inside the
DDP-wrapped forward of replicate 0 through fast_paths._SelectiveHeadCapture (the PACT-proven DDP-safe path)."""
import contextlib
import copy
import os

import torch
import torch.nn as nn
from transformers import TrainerCallback
from trl import GRPOTrainer
from trl.models.utils import unwrap_model_for_generation
from trl.data_utils import is_conversational
from trl.extras.profiling import profiling_context

import trafl_loss as TL
from fast_paths import forward_logits_at, forward_logits_hidden_at, strip_left_padding, find_transformer
from generate import generate
from lfpo_trainer import LFPOTrainer, LFPOCallback
from trafl_config import TraFLConfig


class TraFLZHead(nn.Module):
    """log Z_phi(x) = MLP(mean-pooled prompt hidden states) -> scalar (fp32). The pooled features are DETACHED inside the
    head (Sec. 4.1: "backbone features detached so that optimizing the partition head does not alter the backbone's prompt
    representations"). Last layer zero-initialised: log Z = 0 at init."""
    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[2].weight); nn.init.zeros_(self.net[2].bias)

    def forward(self, pooled):
        return self.net(pooled.detach().float()).squeeze(-1)


class TraFLZCallback(TrainerCallback):
    """Save/restore the Z head with checkpoints (PEFT saves adapters only). Resuming without the file is a hard error."""
    def __init__(self, trainer):
        self.trainer = trainer

    def on_train_begin(self, args, state, control, **kwargs):
        ckpt = args.resume_from_checkpoint
        if isinstance(ckpt, str) and ckpt.lower() == "true":
            ckpt = True
        if ckpt is True:
            from transformers.trainer_utils import get_last_checkpoint
            ckpt = get_last_checkpoint(args.output_dir)
        if isinstance(ckpt, str) and ckpt:
            f = os.path.join(ckpt, "trafl_zhead.pt")
            if not os.path.isfile(f):
                raise RuntimeError(f"TraFL: resuming from {ckpt} but it has no trafl_zhead.pt (log Z head would silently reset)")
            self.trainer.trafl_zhead.load_state_dict(torch.load(f, map_location="cpu"))
            if self.trainer.accelerator.is_main_process:
                print(f"[TraFL] restored log Z head from {f}")

    def on_save(self, args, state, control, **kwargs):
        if self.trainer.accelerator.is_main_process:
            d = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            os.makedirs(d, exist_ok=True)
            torch.save({k: v.detach().cpu() for k, v in self.trainer.trafl_zhead.state_dict().items()}, os.path.join(d, "trafl_zhead.pt"))


class TraFLSyncCheck(TrainerCallback):
    """Runtime guard for audit C1: right before the optimizer step (every `every` steps), gather the rank-local squared norm of
    the policy gradient and log its spread across ranks (max/min - 1). Synchronised DDP gradients give exactly 0; a forward
    that ran under no_sync gives O(1). Logged as trafl/grad_sync_spread; a warning is printed if it exceeds 1e-3."""
    def __init__(self, trainer, every=25):
        self.trainer, self.every = trainer, max(1, int(every))

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if int(state.global_step) % self.every:
            return
        acc = self.trainer.accelerator
        z_ids = {id(p) for p in self.trainer.trafl_zhead.parameters()}
        sq = 0.0
        for p in self.trainer.model.parameters():
            if p.grad is not None and id(p) not in z_ids:
                sq += float(p.grad.detach().float().pow(2).sum())
        g = acc.gather(torch.tensor([sq], device=acc.device, dtype=torch.float64))
        gmin, gmax = float(g.min()), float(g.max())
        spread = 0.0 if gmax == 0.0 else (gmax / gmin - 1.0 if gmin > 0.0 else float("inf"))
        self.trainer._metrics["train"]["trafl/grad_sync_spread"].append(spread)
        if acc.is_main_process and spread > 1e-3:
            print(f"[TraFL] WARNING: policy gradient NOT synchronised across ranks at step {state.global_step}: spread {spread:.3g}")


class TraFLTrainer(LFPOTrainer):
    def __init__(self, *a, args: TraFLConfig = None, **kw):
        super().__init__(*a, args=args, **kw)
        self.trafl = args
        assert getattr(args, "fast_paths", False), "TraFL needs fast_paths=true (selective LM head + hidden capture)"
        assert args.trafl_ref == "base", args.trafl_ref
        assert args.lfpo_rollout_policy == "current", "TraFL rolls out from the current policy (Alg. 1)"
        assert args.trafl_k >= 1 and (not args.trafl_antithetic or args.trafl_k % 2 == 0), "antithetic replicates come in pairs: trafl_k must be even"
        assert args.trafl_updates_per_iter >= 1 and args.trafl_micro >= 1
        assert float(getattr(args, "lfpo_dyn_oversample", 1.0)) <= 1.0 and args.lfpo_doca_mode == "off" and args.lfpo_target_mode == "implicit", \
            "TraFL: no LFPO research extensions"
        # TraFL has no theta_old: drop LFPO's EMA callback (no per-step parameter copy, no lfpo_old_params.pt in checkpoints)
        self.remove_callback(LFPOCallback)
        tr = find_transformer(self.model)
        d_model = getattr(self.model.config, "d_model", None) or getattr(self.model.config, "hidden_size", None)
        zh = TraFLZHead(int(d_model), int(args.trafl_z_hidden))
        zh.to(self.accelerator.device)
        for p_ in zh.parameters():
            p_.requires_grad_(True)
        tr.add_module("trafl_zhead", zh)       # part of the model -> DDP-wrapped, optimizer sees it
        self.trafl_zhead = zh
        self.add_callback(TraFLZCallback(self))
        self.add_callback(TraFLSyncCheck(self, every=25))
        if self.accelerator.is_main_process:
            print(f"[TraFL] beta={args.trafl_beta} K={args.trafl_k} antithetic={args.trafl_antithetic} micro={args.trafl_micro} "
                  f"z_hidden={args.trafl_z_hidden} z_lr={args.trafl_z_lr or args.learning_rate} center_rewards={args.trafl_center_rewards} "
                  f"updates_per_iter={args.trafl_updates_per_iter} ref={args.trafl_ref}")

    # ------------------------------------------------------------------ optimizer: the Z head is its own param group (no decay)
    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        opt_model = self.model
        decay_names = self.get_decay_parameter_names(opt_model)
        z_ids = {id(p) for p in self.trafl_zhead.parameters()}
        z_lr = float(self.trafl.trafl_z_lr) if self.trafl.trafl_z_lr is not None else float(self.args.learning_rate)
        groups = [
            {"params": [p for n, p in opt_model.named_parameters() if p.requires_grad and id(p) not in z_ids and n in decay_names], "weight_decay": self.args.weight_decay},
            {"params": [p for n, p in opt_model.named_parameters() if p.requires_grad and id(p) not in z_ids and n not in decay_names], "weight_decay": 0.0},
            {"params": [p for p in self.trafl_zhead.parameters() if p.requires_grad], "weight_decay": 0.0, "lr": z_lr},
        ]
        groups = [g for g in groups if g["params"]]
        optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)
        self.optimizer = optimizer_cls(groups, **optimizer_kwargs)
        return self.optimizer

    # ------------------------------------------------------------------ reference = frozen base (adapters off)
    @contextlib.contextmanager
    def _ref_context(self, model):
        base = model.module if hasattr(model, "module") else model
        with base.disable_adapter():
            yield

    # ------------------------------------------------------------------ rollouts: tolerate the 5- or 6-output sampler
    def _generate_one_chunk(self, prompts):
        """AGRPOTrainer._generate for either sampler signature (generate() returns 6 values under 'stochastic_confidence');
        returns the standard 7-tuple. unmask_rank is not needed by TraFL and is dropped."""
        device = self.accelerator.device
        prompts = copy.deepcopy(prompts)
        if is_conversational({"prompt": prompts[0]}):
            prompt_inputs = self.processing_class.apply_chat_template(conversation=prompts, add_generation_prompt=True, tokenize=True,
                                                                     padding=True, return_tensors="pt", return_dict=True, **self.chat_template_kwargs)
        else:
            prompt_inputs = self.processing_class(text=prompts, padding=True, padding_side="left", return_tensors="pt")
        prompt_inputs = super(GRPOTrainer, self)._prepare_inputs(prompt_inputs)
        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]
        with profiling_context(self, "generate"), unwrap_model_for_generation(self.model_wrapped, self.accelerator) as unwrapped_model, torch.no_grad():
            outs = generate(unwrapped_model, prompt_ids, self.args, attention_mask=prompt_mask, mode="default", fast_head=True)
        generation_ids, sampling_masks, unmask_steps, token_logps, token_entropies = outs[:5]
        completion_ids = generation_ids[:, prompt_ids.size(1):]
        is_eos = completion_ids == self.eos_token_id
        seq_idx = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        last_non_eos_idx = seq_idx.masked_fill(is_eos, -1).max(dim=1, keepdim=True)[0]
        completion_mask = seq_idx <= last_non_eos_idx
        mode = "train" if self.model.training else "eval"
        if mode == "train":
            input_tokens = prompt_mask.sum() + completion_mask.sum()
            self.state.num_input_tokens_seen += self.accelerator.gather_for_metrics(input_tokens).sum().item()
        self._metrics[mode]["num_tokens"] = [self.state.num_input_tokens_seen]
        agg_len = self.accelerator.gather_for_metrics(completion_mask.sum(1))
        self._metrics[mode]["completions/mean_length"].append(agg_len.float().mean().item())
        self._metrics[mode]["completions/min_length"].append(agg_len.float().min().item())
        self._metrics[mode]["completions/max_length"].append(agg_len.float().max().item())
        agg_term = self.accelerator.gather_for_metrics(is_eos.any(dim=1))
        term_len = agg_len[agg_term]
        self._metrics[mode]["completions/clipped_ratio"].append(1 - len(term_len) / len(agg_len))
        if len(term_len) == 0:
            term_len = torch.zeros(1, device=device)
        self._metrics[mode]["completions/mean_terminated_length"].append(term_len.float().mean().item())
        self._metrics[mode]["completions/min_terminated_length"].append(term_len.float().min().item())
        self._metrics[mode]["completions/max_terminated_length"].append(term_len.float().max().item())
        return prompt_ids, prompt_mask, completion_ids, sampling_masks, unmask_steps, token_logps, token_entropies

    def _generate_chunked(self, prompts):
        chunk = getattr(self.lfpo, "lfpo_gen_chunk", 0) or len(prompts)
        outs = [self._generate_one_chunk(prompts[s:s + chunk]) for s in range(0, len(prompts), chunk)]
        W = max(o[0].size(1) for o in outs)
        pad_id = self.processing_class.pad_token_id
        pids = torch.cat([torch.nn.functional.pad(o[0], (W - o[0].size(1), 0), value=pad_id) for o in outs], dim=0)
        pmask = torch.cat([torch.nn.functional.pad(o[1], (W - o[1].size(1), 0), value=0) for o in outs], dim=0)
        comp = torch.cat([o[2] for o in outs], dim=0)
        usteps = torch.cat([o[4] for o in outs], dim=0)
        return (pids, pmask, comp, None, usteps, None, None)

    # ------------------------------------------------------------------ batch dict: + centred reward, + last non-EOS position
    def _generate_and_score_completions(self, inputs):
        out = super()._generate_and_score_completions(inputs)
        r = out["lfpo_r"]
        out["trafl_rc"] = TL.center_rewards_by_group(r, out["group_id"]) if self.trafl.trafl_center_rewards else r
        out["last_pos"] = TL.last_non_eos_pos(out["completion_ids"], self.eos_token_id)
        return out

    # ------------------------------------------------------------------ the loss on one micro-batch of completions
    def _trafl_micro_loss(self, model, rows, prompt_ids, prompt_mask, completion_ids, rc, last_pos, denom):
        cfg = self.trafl
        dev = completion_ids.device
        idx = torch.tensor(rows, device=dev)
        y = completion_ids[idx]
        b, C = y.shape
        K = int(cfg.trafl_k)
        masks = TL.sample_antithetic_masks(last_pos[idx], C, K, self._lfpo_gen, cfg.trafl_antithetic).to(dev)   # [K, b, C]
        pids, pm = prompt_ids[idx], prompt_mask[idx]
        P = pids.size(1)
        lp_th_k, lp_ref_k = [], []
        log_z = None
        # log Z(x) must be a function of the prompt alone (Eq. 2). LLaDA is bidirectional, so the prompt columns of a forward on
        # prompt + CORRUPTED completion encode the completion and the mask draw (audit C2: the head could then fit -beta*r~ per
        # completion, a critic in a Z costume). Pool instead from a no-grad forward on prompt + FULLY MASKED completion (the x_T
        # state; dropout off), current backbone, detached; the Z head is still evaluated INSIDE the replicate-0 DDP forward on this
        # constant so DDP keeps tracking its parameters.
        with torch.no_grad():
            was_training = model.training
            model.eval()
            try:
                y_full = torch.full_like(y, self.args.mask_token_id)
                ids0 = torch.cat((pids, y_full), dim=1)
                am0 = torch.cat((pm.bool(), torch.ones_like(y_full, dtype=torch.bool)), dim=1)
                ids0, am0, n0 = strip_left_padding(ids0, am0)
                P0, pm0 = P - n0, pm[:, n0:].float()
                pool0 = (lambda pm0_, P0_: (lambda h: (h[:, :P0_].float() * pm0_.unsqueeze(-1)).sum(1) / pm0_.sum(1, keepdim=True).clamp(min=1.0)))(pm0, P0)
                _, z_feat = forward_logits_hidden_at(model, ids0, lambda h: h[:, 0], pool0, attention_mask=am0, value_head=None)
            finally:
                model.train(was_training)
        z_feat = z_feat.detach()
        for k in range(K):
            mk = masks[k]
            yk = y.masked_fill(mk, self.args.mask_token_id)
            ids = torch.cat((pids, yk), dim=1)
            am = torch.cat((pm.bool(), torch.ones_like(yk, dtype=torch.bool)), dim=1)
            ids, am, n_strip = strip_left_padding(ids, am)
            row_of = mk.nonzero(as_tuple=True)[0]
            tgt = y[mk]
            sel = (lambda mk_: (lambda h: h[:, -C:][mk_]))(mk)                  # [Nmask, V]; bind mk per replicate
            with torch.no_grad(), self._ref_context(model):
                lg_ref = forward_logits_at(model, ids, sel, attention_mask=am)
            lp_ref_k.append(TL.masked_mean_logprob(lg_ref, tgt, row_of, b))
            if k == 0:
                # Z head evaluated inside this DDP forward on the prompt-only features computed above (constant pool)
                lg_th, log_z = forward_logits_hidden_at(model, ids, sel, (lambda zf: (lambda h: zf))(z_feat), attention_mask=am, value_head=self.trafl_zhead)
            else:
                lg_th = forward_logits_at(model, ids, sel, attention_mask=am)
            lp_th_k.append(TL.masked_mean_logprob(lg_th, tgt, row_of, b))
        lp_th = torch.stack(lp_th_k, 0).mean(0)
        lp_ref = torch.stack(lp_ref_k, 0).mean(0)
        r_c = rc[idx].float()
        delta = TL.trafl_residual(lp_th, lp_ref, r_c, cfg.trafl_beta, log_z)
        part = (delta ** 2).sum() / denom
        with torch.no_grad():
            st = {"n": float(b), "res2_sum": float((delta ** 2).sum()), "lp_th_sum": float(lp_th.sum()), "lp_ref_sum": float(lp_ref.sum()),
                  "lr_sum": float((lp_th - lp_ref).sum()), "logz_sum": float(log_z.sum()), "brc_abs_sum": float((cfg.trafl_beta * r_c).abs().sum()),
                  "frac_masked_sum": float(masks.float().mean(dim=(0, 2)).sum()),
                   "logz_list": [float(v) for v in log_z]}
        return part, st

    # ------------------------------------------------------------------ one rollout batch -> one (or M) optimizer step(s)
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("TraFLTrainer does not support returning outputs")
        cfg = self.trafl
        prompt_ids, prompt_mask, completion_ids = inputs["prompt_ids"], inputs["prompt_mask"], inputs["completion_ids"]
        rc, last_pos = inputs["trafl_rc"], inputs["last_pos"]
        B = completion_ids.size(0)
        # masks are drawn from a generator re-seeded per (seed, rank, global step): deterministic, and a resumed run continues the
        # stream instead of repeating the sequence from step 0 (audit C4)
        self._lfpo_gen.manual_seed(int(self.args.seed) + 17 + 1000 * int(self.accelerator.process_index)
                                   + 1000003 * int(getattr(self.state, "global_step", 0)))
        ng = int(getattr(self.args, "num_generations", 1) or 1)
        assert B % ng == 0, f"TraFL: a rank's batch ({B}) must hold whole prompt groups (num_generations {ng}) for group-centred rewards"
        micro = max(1, int(cfg.trafl_micro))
        M = max(1, int(cfg.trafl_updates_per_iter))
        per = -(-B // M)
        blocks = [list(range(a, min(a + per, B))) for a in range(0, B, per)]
        M = len(blocks)
        agg = {"n": 0.0, "res2_sum": 0.0, "lp_th_sum": 0.0, "lp_ref_sum": 0.0, "lr_sum": 0.0, "logz_sum": 0.0, "brc_abs_sum": 0.0,
               "frac_masked_sum": 0.0, "block_loss_sum": 0.0, "grad_norm_sum": 0.0, "n_grad_norm": 0, "z_grad_norm_sum": 0.0}
        loss = None
        for m, block in enumerate(blocks):
            denom = float(len(block)) if M > 1 else float(B)          # Alg. 1: mean over the device's completions
            micro_batches = [block[a:a + micro] for a in range(0, len(block), micro)]
            block_loss_val = 0.0
            for j, mb in enumerate(micro_batches):
                last_micro = j == len(micro_batches) - 1
                last_block = m == M - 1
                # AUDIT 2026-09-09 (notes/TRAFL_AUDIT.md C1): DDP decides at FORWARD time whether the backward all-reduces, so the
                # last micro-batch of EVERY block -- including the one returned to the Trainer when M == 1 -- must run outside
                # no_sync. The shipped `sync = last_micro and M > 1` left every forward under no_sync for M == 1: 16 ranks
                # trained on their own prompt and never averaged (verified with a 2-process gloo test, tests/test_trafl_ddp.py).
                sync = last_micro
                ctx = contextlib.nullcontext() if sync else self.accelerator.no_sync(model)
                with ctx:
                    part, st = self._trafl_micro_loss(model, mb, prompt_ids, prompt_mask, completion_ids, rc, last_pos, denom)
                    for k in st:
                        if k == "logz_list":
                            agg.setdefault("logz_list", []).extend(st[k])
                        else:
                            agg[k] += st[k]
                    block_loss_val += part.item()
                    if last_block and last_micro:
                        loss = part                                  # the Trainer's backward performs the (last) update
                        break
                    self.accelerator.backward(part)
                if sync:
                    if self.args.max_grad_norm is not None and self.args.max_grad_norm > 0:
                        z_ids = {id(p_) for p_ in self.trafl_zhead.parameters()}
                        pol_params = [p_ for p_ in model.parameters() if p_.requires_grad and id(p_) not in z_ids]
                        gn = self.accelerator.clip_grad_norm_(pol_params, self.args.max_grad_norm)
                        gz = torch.nn.utils.clip_grad_norm_(list(self.trafl_zhead.parameters()), float(cfg.trafl_z_clip))
                        agg["grad_norm_sum"] += float(gn); agg["n_grad_norm"] += 1; agg["z_grad_norm_sum"] += float(gz)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                del part
            agg["block_loss_sum"] += block_loss_val
        mode = "train" if self.model.training else "eval"
        dev = completion_ids.device
        def gsum(x): return self.accelerator.gather(torch.tensor([float(x)], device=dev)).sum().item()
        n = max(gsum(agg["n"]), 1.0)
        self._metrics[mode]["trafl/residual_mse"].append(gsum(agg["res2_sum"]) / n)
        self._metrics[mode]["trafl/logratio"].append(gsum(agg["lr_sum"]) / n)
        self._metrics[mode]["trafl/lp_theta"].append(gsum(agg["lp_th_sum"]) / n)
        self._metrics[mode]["trafl/lp_ref"].append(gsum(agg["lp_ref_sum"]) / n)
        self._metrics[mode]["trafl/logZ"].append(gsum(agg["logz_sum"]) / n)
        self._metrics[mode]["trafl/beta_rc_abs"].append(gsum(agg["brc_abs_sum"]) / n)
        self._metrics[mode]["trafl/frac_masked"].append(gsum(agg["frac_masked_sum"]) / n)
        zl = agg.get("logz_list", [])
        if len(zl) > 1:   # within-rank std of log Z over the rank's completions (one prompt per rank): 0 iff Z = Z(x)
            self._metrics[mode]["trafl/logZ_std_in_rank"].append(gsum(float(torch.tensor(zl).std())) / self.accelerator.num_processes)
        self._metrics[mode]["lfpo/blocks_per_iter"].append(float(M))
        self._metrics[mode]["lfpo/block_loss_mean"].append(gsum(agg["block_loss_sum"]) / (M * self.accelerator.num_processes))
        if M > 1:
            self._metrics[mode]["lfpo/grad_norm_blocks"].append(gsum(agg["grad_norm_sum"]) / max(gsum(agg["n_grad_norm"]), 1.0))
            self._metrics[mode]["trafl/z_grad_norm"].append(gsum(agg["z_grad_norm_sum"]) / max(gsum(agg["n_grad_norm"]), 1.0))
        return loss
