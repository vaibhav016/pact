"""pact_trainer.py — PACT: Denoising-Order Flow Balance (notes/NOVEL_METHOD.md), built on LFPOTrainer without touching its
paths. Opt-in via train_pact.py + PACTConfig (pact_* flags).

Policy = the sampler's forward kernel: order (WHICH positions to commit next; the model's own confidences through a softmax
with temperature pact_tau_order, Plackett-Luce for the k picks of a step) x tokens (WHICH tokens; pi_theta at T=1).
Reference = the same kernel of the frozen base model (LoRA adapters disabled) — or LFPO's EMA theta_old (pact_ref='old').
Objective per sampled transition x_t -> x_{t+1} (Doob h-transform of the reference chain, local/detailed-balance form):
    delta_t = [log P_F^theta - log P_F^ref](x_{t+1} | x_t) - [log h_phi(x_{t+1}) - log h_phi(x_t)],   log h(terminal) = r/beta
    L = mean delta_t^2 + lambda_v * (h_phi(x) - e^{r/beta})^2  (MC value regression on the visited states)
where h_phi is a scalar head on the mean-pooled final hidden state of the completion region (evaluated INSIDE the model
forward through fast_paths._SelectiveHeadCapture, so DDP sees its parameters like the LM head's).
Rollouts: LLaDA sampler with the stochastic order (generate.py 'stochastic_confidence'), tokens at the usual T/top-p; the
within-step pick order is recorded (unmask_rank). Updates follow LFPO's per-block schedule (blocks of trajectories with all
their K transitions; one optimizer step per block)."""
import contextlib
import copy
import math
import os

import torch
import torch.nn as nn
from accelerate.utils import gather_object
from transformers import TrainerCallback
from trl import GRPOTrainer
from trl.models.utils import unwrap_model_for_generation
from trl.data_utils import is_conversational
from trl.extras.profiling import profiling_context

import lfpo_loss as LL
import pact_loss as DL
from fast_paths import forward_logits_at, forward_logits_hidden_at, strip_left_padding, find_transformer
from generate import generate
from lfpo_trainer import LFPOTrainer
from pact_config import PACTConfig


# ---------------------------------------------------------------------------------------------------------------------
# 2026-09-23 — pact_path_residual (insight experiment E4, notes/INSIGHT_EXPERIMENTS.md): the trajectory-blind ablation
# squares the MEAN residual of a trajectory instead of each residual. A no-grad pre-pass over the block computes that mean
# at the current parameters; the grad pass then minimises the first-order surrogate 2*Dbar*delta_t - Dbar^2, whose value
# sums to Dbar^2 and whose gradient is grad(Dbar^2) exactly. Dropout is the only RNG consumer inside the loss, so the CPU
# and CUDA generator states are captured before every micro-batch of the pre-pass and restored before the same micro-batch
# of the grad pass: both passes draw identical dropout masks, and Dbar is exactly the mean of the grad-pass residuals.
# Everything below is inert unless the flag is on (kwargs default to None; the default loss expression is untouched).
# ---------------------------------------------------------------------------------------------------------------------
def _rng_get(dev):
    return torch.get_rng_state(), (torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None)


def _rng_set(state, dev):
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1], dev)


class PACTValueHead(nn.Module):
    """log h_phi(x) = MLP(mean-pooled hidden of the completion region) -> scalar (fp32)."""
    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[2].weight); nn.init.zeros_(self.net[2].bias)     # log h = 0 at init (h = 1)

    def forward(self, pooled):
        return self.net(pooled.float()).squeeze(-1)


class PACTHeadCallback(TrainerCallback):
    """Save/restore the value head with checkpoints (PEFT saves adapters only)."""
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
            f = os.path.join(ckpt, "pact_head.pt")
            if not os.path.isfile(f):
                raise RuntimeError(f"PACT: resuming from {ckpt} but it has no pact_head.pt (the value head would silently reset)")
            sd = torch.load(f, map_location="cpu")
            self.trainer.pact_head.load_state_dict(sd)
            if getattr(self.trainer, "pact_ordhead", None) is not None:
                f2 = os.path.join(ckpt, "pact_ordhead.pt")
                if not os.path.isfile(f2):
                    raise RuntimeError(f"PACT: resuming from {ckpt} but it has no pact_ordhead.pt")
                self.trainer.pact_ordhead.load_state_dict(torch.load(f2, map_location="cpu"))
            if self.trainer.accelerator.is_main_process:
                print(f"[PACT] restored value head (and order head, if any) from {f}")

    def on_save(self, args, state, control, **kwargs):
        if self.trainer.accelerator.is_main_process:
            d = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            os.makedirs(d, exist_ok=True)
            torch.save({k: v.detach().cpu() for k, v in self.trainer.pact_head.state_dict().items()}, os.path.join(d, "pact_head.pt"))
            if getattr(self.trainer, "pact_ordhead", None) is not None:
                torch.save({k: v.detach().cpu() for k, v in self.trainer.pact_ordhead.state_dict().items()}, os.path.join(d, "pact_ordhead.pt"))


class PACTTrainer(LFPOTrainer):
    def __init__(self, *a, args: PACTConfig = None, **kw):
        super().__init__(*a, args=args, **kw)
        self.pact = args
        assert args.unmasking == "stochastic_confidence", "PACT rollouts need unmasking='stochastic_confidence'"
        assert getattr(args, "fast_paths", False), "PACT needs fast_paths=true (hidden-state capture)"
        assert args.lfpo_rollout_policy != "old" or args.pact_ref == "old", "PACT: rollouts from theta (lfpo_rollout_policy='theta') unless pact_ref='old'"
        assert float(getattr(args, "lfpo_dyn_oversample", 1.0)) <= 1.0 and args.lfpo_doca_mode == "off" and args.lfpo_target_mode == "implicit", \
            "PACT v1: no C3/DOCA/GCVT combination"
        assert args.pact_ref in ("base", "old"), args.pact_ref
        if getattr(args, "pact_path_residual", False):
            assert args.lfpo_block_mode == "trajs", "pact_path_residual: a block must hold whole trajectories (lfpo_block_mode='trajs')"
        tr = find_transformer(self.model)
        d_model = getattr(self.model.config, "d_model", None) or getattr(self.model.config, "hidden_size", None)
        head = PACTValueHead(int(d_model), int(args.pact_head_hidden))
        head.to(self.accelerator.device)
        for p_ in head.parameters():
            p_.requires_grad_(True)
        tr.add_module("pact_head", head)      # part of the model -> DDP-wrapped, optimizer sees it (requires_grad)
        self.pact_head = head
        self.pact_ordhead = None
        if getattr(args, "pact_order_head", False):
            assert args.pact_order_term, "pact_order_head needs pact_order_term=true (it is trained by the order log-ratio)"
            oh = nn.Linear(int(d_model), 1)
            nn.init.zeros_(oh.weight); nn.init.zeros_(oh.bias)          # g == 0 at init -> order policy == reference's
            oh.to(self.accelerator.device)
            for p_ in oh.parameters():
                p_.requires_grad_(True)
            tr.add_module("pact_ordhead", oh)
            self.pact_ordhead = oh
        # staged tilt annealing (pact_beta_schedule="step:beta,..."); empty -> constant pact_beta
        self._beta_sched = []
        _sched = str(getattr(args, "pact_beta_schedule", "") or "").strip()
        if _sched:
            for _part in _sched.split(","):
                _st, _bv = _part.split(":")
                self._beta_sched.append((int(_st.strip()), float(_bv.strip())))
            self._beta_sched.sort()
            assert self._beta_sched[0][0] == 0, "pact_beta_schedule must define a beta at step 0"
            assert all(b > 0 for _, b in self._beta_sched), "beta must be > 0"
        self._beta_last = None
        self._stash_rank = None
        self.add_callback(PACTHeadCallback(self))
        if self.accelerator.is_main_process:
            print(f"[PACT] tau_order={args.pact_tau_order} beta={args.pact_beta} K={args.pact_k} micro={args.pact_micro} "
                  f"value_lambda={args.pact_value_lambda} head_lr={args.pact_head_lr} tok={args.pact_token_term} ord={args.pact_order_term} "
                  f"ref={args.pact_ref} stopgrad_next={args.pact_stopgrad_next} lfpo_lambda={args.pact_lfpo_lambda} "
                  f"path_residual={getattr(args, 'pact_path_residual', False)}")

    # ------------------------------------------------------------------ optimizer: separate LR for the value head
    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        opt_model = self.model
        decay_names = self.get_decay_parameter_names(opt_model)
        head_ids = {id(p) for p in self.pact_head.parameters()}
        if self.pact_ordhead is not None:
            head_ids |= {id(p) for p in self.pact_ordhead.parameters()}
        groups = [
            {"params": [p for n, p in opt_model.named_parameters() if p.requires_grad and id(p) not in head_ids and n in decay_names], "weight_decay": self.args.weight_decay},
            {"params": [p for n, p in opt_model.named_parameters() if p.requires_grad and id(p) not in head_ids and n not in decay_names], "weight_decay": 0.0},
            {"params": [p for p in self.pact_head.parameters() if p.requires_grad], "weight_decay": 0.0, "lr": float(self.pact.pact_head_lr)},
        ]
        if self.pact_ordhead is not None:
            groups.append({"params": [p for p in self.pact_ordhead.parameters() if p.requires_grad], "weight_decay": 0.0, "lr": float(self.pact.pact_ordhead_lr)})
        groups = [g for g in groups if g["params"]]
        optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)
        self.optimizer = optimizer_cls(groups, **optimizer_kwargs)
        return self.optimizer

    # ------------------------------------------------------------------ rollouts with the stochastic order (records unmask_rank)
    def _generate_one_chunk(self, prompts):
        """AGRPOTrainer._generate with the 6-output sampler; returns the standard 7-tuple + unmask_rank."""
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
            generation_ids, sampling_masks, unmask_steps, token_logps, token_entropies, unmask_rank = generate(
                unwrapped_model, prompt_ids, self.args, attention_mask=prompt_mask, mode="default", fast_head=True)
        completion_ids = generation_ids[:, prompt_ids.size(1):]
        # length metrics (as AGRPOTrainer._generate)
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
        return prompt_ids, prompt_mask, completion_ids, sampling_masks, unmask_steps, token_logps, token_entropies, unmask_rank

    def _generate_chunked(self, prompts):
        chunk = getattr(self.lfpo, "lfpo_gen_chunk", 0) or len(prompts)
        outs = [self._generate_one_chunk(prompts[s:s + chunk]) for s in range(0, len(prompts), chunk)]
        W = max(o[0].size(1) for o in outs)
        pad_id = self.processing_class.pad_token_id
        pids = torch.cat([torch.nn.functional.pad(o[0], (W - o[0].size(1), 0), value=pad_id) for o in outs], dim=0)
        pmask = torch.cat([torch.nn.functional.pad(o[1], (W - o[1].size(1), 0), value=0) for o in outs], dim=0)
        comp = torch.cat([o[2] for o in outs], dim=0)
        usteps = torch.cat([o[4] for o in outs], dim=0)
        self._stash_rank = torch.cat([o[7] for o in outs], dim=0)
        return (pids, pmask, comp, None, usteps, None, None)

    def _generate_and_score_completions(self, inputs):
        out = super()._generate_and_score_completions(inputs)
        rank = self._stash_rank
        assert rank is not None and rank.size(0) == out["completion_ids"].size(0), "PACT: unmask_rank/rows mismatch"
        out["unmask_rank"] = rank
        self._stash_rank = None
        return out

    # ------------------------------------------------------------------ reference kernel
    @contextlib.contextmanager
    def _ref_context(self, model):
        if self.pact.pact_ref == "old":
            with self._swap_in_old_params():
                yield
        else:
            base = model.module if hasattr(model, "module") else model
            with base.disable_adapter():
                yield

    # ------------------------------------------------------------------ the PACT micro-batch loss
    def _pact_micro_loss(self, model, trans, weights, prompt_ids, prompt_mask, completion_ids, unmask_steps, unmask_rank, lfpo_r, last_step, denom,
                         path_dbar=None, path_delta=None, return_delta=False):
        """path_dbar / path_delta / return_delta (2026-09-23, pact_path_residual only; all None/False = the shipped loss):
        path_dbar [B] detached per-trajectory mean residual from the pre-pass -> the surrogate 2*Dbar*delta - Dbar^2 replaces
        delta^2; path_delta [b] the pre-pass residuals of this micro-batch -> st['path_absdiff_sum'] (exactness check, ~0);
        return_delta -> st['delta'] (the residuals; no graph when called under no_grad)."""
        cfg = self.pact
        dev = completion_ids.device
        idx = torch.tensor([i for i, _ in trans], device=dev)
        ts = torch.tensor([t for _, t in trans], device=dev)
        B_, C = len(trans), completion_ids.size(1)
        BL = int(self.args.block_length)
        comp = completion_ids[idx]; usteps = unmask_steps[idx]; urank = unmask_rank[idx]
        x_t = LL.state_at_step(comp, usteps, ts, self.args.mask_token_id)          # before step t
        x_n = LL.state_at_step(comp, usteps, ts + 1, self.args.mask_token_id)      # after step t
        S, block, order = DL.transition_sets(usteps, urank, ts, BL)                # [b, C], [b], [b, kmax]
        pos = torch.arange(C, device=dev).unsqueeze(0).expand(B_, -1)
        cand = (x_t == self.args.mask_token_id) & (pos // BL == block.unsqueeze(1))  # masked positions of the step's block
        assert bool((cand | ~S).all()), "PACT: committed position not masked in x_t"
        # ---- forwards
        ids_t = torch.cat((prompt_ids[idx], x_t), dim=1); am_t = torch.cat((prompt_mask[idx], torch.ones_like(x_t, dtype=torch.bool)), dim=1)
        ids_n = torch.cat((prompt_ids[idx], x_n), dim=1); am_n = am_t.clone()
        ids_t, am_t, _ = strip_left_padding(ids_t, am_t); ids_n, am_n, _ = strip_left_padding(ids_n, am_n)
        pool = lambda h: h[:, -C:].float().mean(dim=1)                                          # [b, d]
        sel = lambda h: h[:, -C:][cand]                                                          # [Ncand, V]
        with torch.no_grad(), self._ref_context(model):
            logits_ref = forward_logits_at(model, ids_t, sel, attention_mask=am_t).float()
        if getattr(self, 'pact_ordhead', None) is not None:
            # capture the candidate slots' hidden states in the same forward: combined head returns (log h, g at cand)
            pool_all = lambda h: h[:, -C:]
            combined = lambda hid: (self.pact_head(hid.float().mean(dim=1)), self.pact_ordhead(hid.float()).squeeze(-1)[cand])
            logits_th, (logh_t, g_cand) = forward_logits_hidden_at(model, ids_t, sel, pool_all, attention_mask=am_t, value_head=combined)
        else:
            g_cand = None
            logits_th, logh_t = forward_logits_hidden_at(model, ids_t, sel, pool, attention_mask=am_t, value_head=self.pact_head)
        logits_th = logits_th.float()
        terminal = ts >= last_step[idx]                                                          # after this step only EOS fill
        _, logh_n = forward_logits_hidden_at(model, ids_n, lambda h: h[:, -C:][:, :0], pool, attention_mask=am_n, value_head=self.pact_head)
        r_b = lfpo_r[idx].float()
        logh_next = torch.where(terminal, r_b / float(cfg.pact_beta), logh_n)
        if cfg.pact_stopgrad_next:
            logh_next = logh_next.detach()
        # ---- token log-ratio over the committed positions
        lp_th = torch.log_softmax(logits_th, dim=-1); lp_ref = torch.log_softmax(logits_ref, dim=-1)
        row_of = cand.nonzero(as_tuple=True)[0]; col_of = cand.nonzero(as_tuple=True)[1]
        isS = S[cand]
        tgt = comp[cand]
        tok_th = lp_th.gather(-1, tgt.unsqueeze(1)).squeeze(1); tok_ref = lp_ref.gather(-1, tgt.unsqueeze(1)).squeeze(1)
        tok_lr = torch.zeros(B_, device=dev).index_add(0, row_of[isS], (tok_th - tok_ref)[isS])
        # ---- order log-ratio (Plackett-Luce over the block's masked positions; scores = max log-prob)
        c_th = lp_th.max(dim=-1).values; c_ref = lp_ref.max(dim=-1).values                        # [Ncand]
        if g_cand is not None:
            c_th = c_th.detach() + g_cand              # decoupled order policy: gradient reaches ONLY g_psi (and the trunk through it)
        loc = col_of - block[row_of] * BL                                                        # local column in the block
        sc_th = torch.full((B_, BL), float("-inf"), device=dev); sc_ref = torch.full((B_, BL), float("-inf"), device=dev)
        sc_th[row_of, loc] = c_th; sc_ref[row_of, loc] = c_ref
        ord_lr = DL.plackett_luce_logprob(sc_th, order, cfg.pact_tau_order) - DL.plackett_luce_logprob(sc_ref, order, cfg.pact_tau_order)
        # ---- residual + value regression
        delta = DL.balance_residual(tok_lr, ord_lr, logh_t, logh_next, cfg.pact_token_term, cfg.pact_order_term)
        ls_ = bool(getattr(cfg, "pact_value_log_scale", True))
        vloss = DL.value_regression(logh_t, r_b, cfg.pact_beta, ls_) + torch.where(terminal, torch.zeros_like(logh_n), DL.value_regression(logh_n, r_b, cfg.pact_beta, ls_))
        w = torch.tensor(weights, device=dev, dtype=torch.float32)
        if path_dbar is None:
            per = delta ** 2 + float(cfg.pact_value_lambda) * vloss
        else:
            d0 = path_dbar[idx]                       # detached Dbar of each transition's trajectory (pre-pass, same dropout masks)
            per = 2.0 * d0 * delta - d0 * d0 + float(cfg.pact_value_lambda) * vloss   # sums to n_i*Dbar_i^2; grad = 2*Dbar_i*d(delta_t)
        total = (w * per).sum() / denom
        with torch.no_grad():
            H = DL.order_entropy(sc_th, cfg.pact_tau_order)
            st = {"n": float(w.sum().item()), "res2_sum": float((w * delta ** 2).sum()), "tok_lr_sum": float((w * tok_lr).sum()),
                  "ord_lr_sum": float((w * ord_lr).sum()), "logh_sum": float((w * logh_t).sum()), "vloss_sum": float((w * vloss).sum()),
                  "ent_sum": float((w * H).sum()), "n_term": float((w * terminal.float()).sum()),
                  "logh_src_sum": float((w * torch.where(ts == 0, logh_t, torch.zeros_like(logh_t))).sum()), "n_src": float((w * (ts == 0).float()).sum()),
                  "g_abs_sum": float(g_cand.detach().abs().mean().item() * w.sum()) if g_cand is not None else 0.0}
            if path_delta is not None:
                st["path_absdiff_sum"] = float((w * (delta - path_delta).abs()).sum())
        if return_delta:
            st["delta"] = delta
        return total, st

    def _pact_path_prepass(self, model, micro_batches, B, prompt_ids, prompt_mask, completion_ids, unmask_steps, unmask_rank, lfpo_r, last_step):
        """pact_path_residual: no-grad pass over the block's micro-batches at the CURRENT parameters -> per-trajectory mean
        residual Dbar_i (detached), the per-micro-batch residuals, and the RNG state before each micro-batch. The grad pass
        restores that state before the same micro-batch, so its dropout masks (the only RNG consumer in _pact_micro_loss)
        are identical and Dbar is exactly the mean of the grad-pass residuals. These stats are NOT fed into `agg`."""
        dev = completion_ids.device
        sums = torch.zeros(B, device=dev); cnts = torch.zeros(B, device=dev)
        deltas, idxs, ws, rng = [], [], [], []
        with torch.no_grad():
            for mb, mw in micro_batches:
                rng.append(_rng_get(dev))
                _, st = self._pact_micro_loss(model, mb, mw, prompt_ids, prompt_mask, completion_ids, unmask_steps, unmask_rank, lfpo_r, last_step, 1.0,
                                              return_delta=True)
                d = st["delta"].float()
                idx = torch.tensor([i for i, _ in mb], device=dev); w = torch.tensor(mw, device=dev, dtype=torch.float32)
                sums.index_add_(0, idx, w * d); cnts.index_add_(0, idx, w)
                deltas.append(d); idxs.append(idx); ws.append(w)
            dbar = sums / cnts.clamp(min=1.0)
            pathres2 = float((cnts * dbar ** 2).sum())
            within = float(sum((w * (d - dbar[idx]) ** 2).sum() for d, idx, w in zip(deltas, idxs, ws)))
        return {"dbar": dbar, "delta": deltas, "rng": rng, "pathres2": pathres2, "within": within}

    # ------------------------------------------------------------------ iteration (LFPO's per-block update schedule)
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("PACTTrainer does not support returning outputs")
        cfg = self.pact
        if self._beta_sched:                      # resolve the staged tilt for this step
            _step = int(getattr(self.state, "global_step", 0) or 0)
            _b = self._beta_sched[0][1]
            for _s0, _b0 in self._beta_sched:
                if _step >= _s0:
                    _b = _b0
            if _b != self._beta_last:
                cfg.pact_beta = _b
                self._beta_last = _b
                if self.accelerator.is_main_process:
                    print(f"[PACT] beta -> {_b} at step {_step}", flush=True)
            else:
                cfg.pact_beta = _b
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, unmask_steps, unmask_rank, lfpo_r = inputs["completion_ids"], inputs["unmask_steps"], inputs["unmask_rank"], inputs["lfpo_r"]
        B = completion_ids.size(0)
        last_step, _ = LL.last_non_eos(completion_ids, unmask_steps, self.eos_token_id)
        L = (last_step + 1).clamp(min=1).tolist()
        micro = max(1, int(cfg.pact_micro))
        path_on = bool(getattr(cfg, "pact_path_residual", False))
        agg = {"n": 0.0, "res2_sum": 0.0, "tok_lr_sum": 0.0, "ord_lr_sum": 0.0, "logh_sum": 0.0, "vloss_sum": 0.0, "ent_sum": 0.0, "n_term": 0.0,
               "logh_src_sum": 0.0, "n_src": 0.0, "block_loss_sum": 0.0, "grad_norm_sum": 0.0, "n_grad_norm": 0, "head_grad_norm_sum": 0.0, "g_abs_sum": 0.0}
        if path_on:
            agg.update({"pathres2_sum": 0.0, "within_sum": 0.0, "path_absdiff_sum": 0.0})
        loss = None
        n_pass = max(1, int(getattr(cfg, "pact_updates_per_iter", 1)))
        # passes over the same rollout batch (off-policy-valid balance objective): transitions re-sampled per pass; the
        # Trainer-driven final update happens only at the very end of the last pass
        sched = []
        for p_ in range(n_pass):
            ts_list = [LL.stratified_timesteps(Li, cfg.pact_k, self._lfpo_gen) if Li >= cfg.pact_k else torch.randint(0, Li, (cfg.pact_k,), generator=self._lfpo_gen).sort()[0] for Li in L]
            blocks_p, weights_p = self._build_blocks(ts_list, B)
            sched.extend(zip(blocks_p, weights_p))
        blocks = [b for b, _ in sched]; weights_per_block = [w for _, w in sched]
        M = len(blocks)
        for m, (block, w) in enumerate(zip(blocks, weights_per_block)):
            n_real = max(sum(w), 1.0)
            denom = n_real if cfg.lfpo_block_reduction == "mean" else 1.0
            if cfg.lfpo_update_mode == "accumulate":
                denom = denom * M
            micro_batches = [(block[a:a + micro], w[a:a + micro]) for a in range(0, len(block), micro)]
            pre = None
            if path_on:                                   # pact_path_residual: Dbar per trajectory at the current parameters
                pre = self._pact_path_prepass(model, micro_batches, B, prompt_ids, prompt_mask, completion_ids, unmask_steps, unmask_rank, lfpo_r, last_step)
                agg["pathres2_sum"] += pre["pathres2"]; agg["within_sum"] += pre["within"]
            block_loss_val = 0.0
            for j, (mb, mw) in enumerate(micro_batches):
                last_micro = j == len(micro_batches) - 1
                last_block = m == M - 1
                sync = last_micro and cfg.lfpo_update_mode == "per_block"
                ctx = contextlib.nullcontext() if sync else self.accelerator.no_sync(model)
                if pre is not None:
                    _rng_set(pre["rng"][j], completion_ids.device)   # same dropout masks as the pre-pass
                with ctx:
                    part, st = self._pact_micro_loss(model, mb, mw, prompt_ids, prompt_mask, completion_ids, unmask_steps, unmask_rank, lfpo_r, last_step, denom,
                                                     path_dbar=(pre["dbar"] if pre is not None else None),
                                                     path_delta=(pre["delta"][j] if pre is not None else None))
                    for k in st:
                        agg[k] += st[k]
                    block_loss_val += part.item()
                    if last_block and last_micro:
                        loss = part
                        break
                    self.accelerator.backward(part)
                if sync:
                    if self.args.max_grad_norm is not None and self.args.max_grad_norm > 0:
                        # clip the LoRA (policy) and the value head SEPARATELY: a fresh head must not scale the policy update down
                        head_ids = {id(p_) for p_ in self.pact_head.parameters()}
                        pol_params = [p_ for p_ in model.parameters() if p_.requires_grad and id(p_) not in head_ids]
                        gn = self.accelerator.clip_grad_norm_(pol_params, self.args.max_grad_norm)
                        gh = torch.nn.utils.clip_grad_norm_(list(self.pact_head.parameters()), float(getattr(cfg, "pact_head_clip", 5.0)))
                        agg["grad_norm_sum"] += float(gn); agg["n_grad_norm"] += 1; agg["head_grad_norm_sum"] += float(gh)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                del part
            agg["block_loss_sum"] += block_loss_val
        mode = "train" if self.model.training else "eval"
        dev = completion_ids.device
        def gsum(x): return self.accelerator.gather(torch.tensor([float(x)], device=dev)).sum().item()
        n = max(gsum(agg["n"]), 1.0)
        self._metrics[mode]["pact/residual_mse"].append(gsum(agg["res2_sum"]) / n)
        self._metrics[mode]["pact/tok_logratio"].append(gsum(agg["tok_lr_sum"]) / n)
        self._metrics[mode]["pact/ord_logratio"].append(gsum(agg["ord_lr_sum"]) / n)
        self._metrics[mode]["pact/logh_mean"].append(gsum(agg["logh_sum"]) / n)
        self._metrics[mode]["pact/logh_source"].append(gsum(agg["logh_src_sum"]) / max(gsum(agg["n_src"]), 1.0))
        self._metrics[mode]["pact/value_mse"].append(gsum(agg["vloss_sum"]) / n)
        self._metrics[mode]["pact/order_entropy"].append(gsum(agg["ent_sum"]) / n)
        self._metrics[mode]["pact/frac_terminal"].append(gsum(agg["n_term"]) / n)
        if path_on:
            self._metrics[mode]["pact/path_residual_mse"].append(gsum(agg["pathres2_sum"]) / n)      # mean_i Dbar_i^2 (the penalised quantity)
            self._metrics[mode]["pact/within_path_var"].append(gsum(agg["within_sum"]) / n)          # the dropped term; residual_mse = path + within
            self._metrics[mode]["pact/path_delta_absdiff"].append(gsum(agg["path_absdiff_sum"]) / n)  # pre-pass vs grad-pass delta; must be ~0
        self._metrics[mode]["lfpo/blocks_per_iter"].append(float(M))
        self._metrics[mode]["pact/passes"].append(float(n_pass))
        self._metrics[mode]["lfpo/block_loss_mean"].append(gsum(agg["block_loss_sum"]) / (M * self.accelerator.num_processes))
        self._metrics[mode]["lfpo/grad_norm_blocks"].append(gsum(agg["grad_norm_sum"]) / max(gsum(agg["n_grad_norm"]), 1.0))
        self._metrics[mode]["pact/head_grad_norm"].append(gsum(agg["head_grad_norm_sum"]) / max(gsum(agg["n_grad_norm"]), 1.0))
        if self.pact_ordhead is not None:
            self._metrics[mode]["pact/ordhead_g_abs"].append(gsum(agg["g_abs_sum"]) / n)
        return loss
