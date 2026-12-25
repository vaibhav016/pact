"""
lfpo_trainer.py — LFPO (Likelihood-Free Policy Optimization; Wei et al., arXiv:2603.01563) on top of the AGRPO codebase.

Minimal, isolated diff over AGRPOTrainer (agrpo_trainer.py): rollouts, rewards, the recorded trajectory (unmask_steps),
batching, checkpointing and logging are REUSED; what changes is exactly the AGRPO→LFPO diff of notes/METHOD.md §1.9:
  * rollouts come from the EMA reference π_old (Alg. 1 line 4)              -> _generate() swaps θ_old in for generation
  * raw reward r(τ) ∈ [0,1] instead of group-mean advantages (Eq. 10)     -> _generate_and_score_completions()
  * K stratified timesteps per trajectory (Eq. 11) instead of MC/IS steps  -> lfpo_loss.stratified_timesteps
  * loss = r·CE⁺ + (1−r)·CE⁻ at the trajectory's states x_t (Eqs. 8–10)     -> lfpo_loss.* (see notes/METHOD.md §3 A1–A3)
  * block-wise per-block optimizer updates θ ← θ − η∇L_B (Alg. 1 l.8–13)   -> compute_loss() block loop
  * EMA reference update θ_old ← αθ_old + (1−α)θ once per iteration (Eq. 12)-> LFPOCallback.on_step_end
No importance ratio, no clipping, no KL, no advantage normalization (METHOD §1.6).

LR schedule: one scheduler step per iteration (Trainer-driven); the M per-block updates of an iteration share the
iteration's LR (METHOD §3 A23).
Block composition (METHOD §3 A31): a block is a group of `lfpo_block_trajs` trajectories with ALL their K' stratified
timesteps (Alg. 1 lines 10-11: L_B = Σ_{(y,r)∈B_m} Σ_{t∈T_y}), so every update aggregates several trajectories/rewards
(§4.2). Memory: the block is computed in micro-batches of `lfpo_micro_states` states whose gradients accumulate locally
under DDP no_sync; the block's last micro-batch does the synchronizing backward, then ONE optimizer step per block.
Trainer-loop mechanics (why gradient_accumulation_steps must be 1): HF Trainer wraps all but the last micro-step in DDP
no_sync, so optimizer steps inside compute_loss would use un-synchronized gradients. With gas=1 the Trainer's own
backward synchronizes; blocks 1..M−1 are stepped manually here (backward → clip → optimizer.step → zero_grad; the LR scheduler is NOT
stepped per block) and the last micro-batch of block M is returned so the Trainer's backward/step IS the M-th update (no
dummy step). All ranks have the same number of blocks (same per-device batch) and exactly one synchronizing backward per
block (non-final micro-batches run forward+backward under DDP no_sync), so the DDP all-reduces stay aligned even when
ranks have different micro-batch counts (K' varies with trajectory length).
"""
import contextlib
import math
import os

import torch
from accelerate.utils import gather_object
from transformers import TrainerCallback
from trl.trainer.grpo_trainer import nanstd

import lfpo_loss as LL
from fast_paths import forward_logits_at, strip_left_padding
from agrpo_trainer import AGRPOTrainer
from lfpo_config import LFPOConfig


class LFPOCallback(TrainerCallback):
    """EMA update after each optimizer iteration (Eq. 12) + save/restore θ_old with checkpoints."""

    def __init__(self, trainer):
        self.trainer = trainer

    def on_train_begin(self, args, state, control, **kwargs):
        self.trainer._ensure_old_params()
        ckpt = args.resume_from_checkpoint
        if isinstance(ckpt, str) and ckpt.lower() == "true":
            ckpt = True
        if ckpt is True:
            from transformers.trainer_utils import get_last_checkpoint
            ckpt = get_last_checkpoint(args.output_dir)
        if isinstance(ckpt, str) and ckpt:
            f = os.path.join(ckpt, "lfpo_old_params.pt")
            if not os.path.isfile(f):
                raise RuntimeError(f"LFPO: resuming from {ckpt} but it has no lfpo_old_params.pt (θ_old would silently reset)")
            self.trainer._load_old_params(f)

    def on_step_end(self, args, state, control, **kwargs):
        # end of iteration (all blocks incl. the Trainer-driven last update are done): θ_old ← α θ_old + (1−α) θ  (Eq. 12)
        self.trainer.lfpo_ema_update()

    def on_save(self, args, state, control, **kwargs):
        # collective (gathers per-rank RNG states); rank 0 writes the file
        self.trainer._save_old_params(os.path.join(args.output_dir, f"checkpoint-{state.global_step}", "lfpo_old_params.pt"))


class LFPOTrainer(AGRPOTrainer):
    def __init__(self, *a, args: LFPOConfig = None, **kw):
        super().__init__(*a, args=args, **kw)
        self.lfpo = args
        assert args.gradient_accumulation_steps == 1, "LFPO needs gradient_accumulation_steps=1 (see module docstring)"
        assert args.num_iterations == 1 and args.steps_per_generation == 1, "LFPO: one rollout batch per iteration"
        assert args.lfpo_update_mode in ("per_block", "accumulate") and args.lfpo_block_mode in ("trajs", "states")
        self._old_params = None      # name -> tensor (EMA reference θ_old, Eq. 12); trainable (LoRA) params only
        self._swap_backup = None     # preallocated buffers for _swap_in_old_params
        self._lfpo_gen = torch.Generator(device="cpu")
        self._lfpo_gen.manual_seed(args.seed + 17 + 1000 * self.accelerator.process_index)   # per-rank stream
        self.add_callback(LFPOCallback(self))
        # ---- research extensions (notes/RESEARCH_GAPS.md): opt-in, validated here; defaults reproduce the paper objective
        assert args.lfpo_target_mode in ("implicit", "gcvt"), args.lfpo_target_mode
        if args.lfpo_doca_mode in (False, None, "false", "False", "no"):   # YAML 1.1 parses a bare `off` as boolean False
            args.lfpo_doca_mode = "off"
        assert args.lfpo_doca_mode in ("off", "cheap", "full"), args.lfpo_doca_mode
        assert args.lfpo_gcvt_neg_mode in ("excess", "raw") and args.lfpo_doca_value_policy in ("theta", "old")
        assert 0.0 <= args.lfpo_doca_mix <= 1.0 and 0.0 <= args.lfpo_doca_min_frac <= 1.0
        assert args.lfpo_gcvt_beta > 0 and args.lfpo_gcvt_lambda >= 0 and args.lfpo_gcvt_attract_mode in ("excess", "raw")
        if args.lfpo_doca_mode == "full":
            ds = str(args.dataset)
            assert ds.startswith(("gsm", "math")), "DOCA-full re-scores greedy fills with the reward functions; only datasets with an `answer` column (gsm*/math*) are supported"
            assert all(callable(f) and not isinstance(f, torch.nn.Module) for f in self.reward_funcs), "DOCA-full needs plain-function reward functions f(completions=..., answer=...)"
        if args.lfpo_target_mode == "gcvt" and self.accelerator.is_main_process:
            ignored = [k for k in ("lfpo_skip_old_for_r1",) if getattr(args, k)] + [k for k, d in (("lfpo_ce_mode", "nft"), ("lfpo_normalize_implicit", True), ("lfpo_beta", 1.0)) if getattr(args, k) != d]
            if ignored:
                print(f"[LFPO][research] NOTE: with lfpo_target_mode=gcvt the π± construction is not used; these flags have no effect: {ignored}")
        self._research_on = args.lfpo_target_mode != "implicit" or args.lfpo_doca_mode != "off"
        # ---- C3 informative-prompt sampling (BEYOND_LFPO.md): rank-local prompt reservoir for the over-generated groups
        self._dyn_on = float(getattr(args, "lfpo_dyn_oversample", 1.0)) > 1.0
        if self._dyn_on:
            assert args.steps_per_generation == 1 and args.num_iterations == 1, "lfpo_dyn_oversample needs steps_per_generation=1 and num_iterations=1"
            self._dyn_iter = self._dyn_reservoir()
        if self.accelerator.is_main_process:
            print(f"[LFPO] beta={args.lfpo_beta} K={args.lfpo_k} alpha={args.lfpo_alpha} block_size={args.lfpo_block_size} "
                  f"update_mode={args.lfpo_update_mode} ce_mode={args.lfpo_ce_mode} normalize={args.lfpo_normalize_implicit} "
                  f"positions={args.lfpo_positions} pos_red={args.lfpo_position_reduction} block_red={args.lfpo_block_reduction} "
                  f"loss_terms={args.lfpo_loss_terms} reward_scale={args.lfpo_reward_scale} rollout={args.lfpo_rollout_policy}")
            if self._dyn_on:
                print(f"[LFPO][C3] informative-prompt sampling: oversample={args.lfpo_dyn_oversample} min_std={args.lfpo_dyn_min_std} (pool metrics under reward/*, selected batch under lfpo/dyn_*)")
            if float(args.lfpo_align_lambda) > 0.0:
                print(f"[LFPO][C4] context-aligned group contrast: lambda={args.lfpo_align_lambda} n={args.lfpo_align_ngram} beta={args.lfpo_align_beta} repel_lambda={args.lfpo_align_repel_lambda} max_cands={args.lfpo_align_max_cands} include_self={args.lfpo_align_include_self}")
            if self._research_on:
                print(f"[LFPO][research] target_mode={args.lfpo_target_mode} gcvt(beta={args.lfpo_gcvt_beta}, lambda={args.lfpo_gcvt_lambda}, "
                      f"attract={args.lfpo_gcvt_attract_mode}, neg={args.lfpo_gcvt_neg_mode}) doca={args.lfpo_doca_mode} (value_policy={args.lfpo_doca_value_policy}, "
                      f"min_frac={args.lfpo_doca_min_frac}, mix={args.lfpo_doca_mix})")

    # ------------------------------------------------------------------ C3: informative-prompt sampling helpers
    def _dyn_reservoir(self):
        """Infinite iterator over train-set row indices, reshuffled every pass, seeded per rank (ranks draw different prompts)."""
        import random
        n = len(self.train_dataset)
        rng = random.Random(int(self.args.seed) * 7919 + 104729 * int(self.accelerator.process_index) + int(self.lfpo.lfpo_dyn_reservoir_seed))
        while True:
            order = list(range(n)); rng.shuffle(order)
            for i in order:
                yield i

    def _dyn_extend_inputs(self, inputs, N):
        """Append ceil((f-1) x groups) extra prompt groups (N identical rows each) drawn from the rank-local reservoir."""
        n_groups = len(inputs) // N
        n_extra = int(math.ceil((float(self.lfpo.lfpo_dyn_oversample) - 1.0) * n_groups))
        extra = []
        for _ in range(n_extra):
            row = self.train_dataset[int(next(self._dyn_iter))]
            extra.extend([row] * N)
        return list(inputs) + extra, n_extra

    # ------------------------------------------------------------------ C4: context-aligned group contrast structures
    def _align_structs(self, completion_ids, unmask_steps, lfpo_r, group_id):
        """Per group: LL.build_aligned_targets over the siblings' decision positions (content + first EOS); returns
        (cand_tok [B, C, M], cand_a [B, C, M], cand_b [B, C, M]) aligned with the batch rows, and aggregate match stats."""
        cfg = self.lfpo
        B, C = completion_ids.shape; M = max(1, int(cfg.lfpo_align_max_cands)); dev = completion_ids.device
        _, last_pos = LL.last_non_eos(completion_ids, unmask_steps, self.eos_token_id)
        limit = (last_pos + 2).clamp(max=C)                                        # decisions: 0..last_pos and the first EOS
        tok = torch.full((B, C, M), -1, dtype=torch.long); a = torch.zeros(B, C, M); b = torch.zeros(B, C, M)
        stats = {"n_dec": 0, "n_match": 0, "n_contrast": 0}
        for g in torch.unique(group_id).tolist():
            members = (group_id == g).nonzero(as_tuple=True)[0]
            w_pos, w_neg = LL.group_reward_weights(lfpo_r[members], cfg.lfpo_align_beta)
            t, aa, bb, st = LL.build_aligned_targets(completion_ids[members].cpu(), limit[members].cpu(), w_pos.cpu(), w_neg.cpu(),
                                                    n=cfg.lfpo_align_ngram, max_cands=M, include_self=cfg.lfpo_align_include_self)
            tok[members.cpu()] = t; a[members.cpu()] = aa; b[members.cpu()] = bb
            for k in stats:
                stats[k] += st[k]
        return (tok.to(dev), a.to(dev), b.to(dev)), stats

    # ------------------------------------------------------------------ θ_old (EMA reference) plumbing
    def _trainable_named_params(self):
        m = self.accelerator.unwrap_model(self.model)
        return [(n, p) for n, p in m.named_parameters() if p.requires_grad]

    def _ensure_old_params(self):
        if self._old_params is None:
            self._old_params = {n: p.detach().clone() for n, p in self._trainable_named_params()}

    def _save_old_params(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # rank 0 saves θ_old (identical on all ranks) + every rank's stratified-timestep RNG state
        rng_states = gather_object([self._lfpo_gen.get_state()])
        if self.accelerator.is_main_process:
            torch.save({"old_params": {k: v.detach().cpu() for k, v in self._old_params.items()}, "lfpo_gen_states": rng_states}, path)

    def _load_old_params(self, path):
        sd = torch.load(path, map_location="cpu", weights_only=False)
        params = sd["old_params"] if "old_params" in sd else sd
        for n, p in self._trainable_named_params():
            self._old_params[n] = params[n].to(p.device, p.dtype)
        if "lfpo_gen_states" in sd and len(sd["lfpo_gen_states"]) > self.accelerator.process_index:
            self._lfpo_gen.set_state(sd["lfpo_gen_states"][self.accelerator.process_index])
        if self.accelerator.is_main_process:
            print(f"[LFPO] restored θ_old (and RNG state) from {path}")

    def lfpo_ema_update(self):
        """Eq. (12) / Alg. 1 line 16: θ_old ← α θ_old + (1 − α) θ.  Logs ||θ − θ_old|| before/after for monitoring."""
        self._ensure_old_params()
        cur = dict(self._trainable_named_params())
        with torch.no_grad():
            d_before = torch.sqrt(sum(((cur[n].detach().float() - t.float()) ** 2).sum() for n, t in self._old_params.items()))
        LL.ema_update_(self._old_params, cur, self.lfpo.lfpo_alpha)
        with torch.no_grad():
            d_after = torch.sqrt(sum(((cur[n].detach().float() - t.float()) ** 2).sum() for n, t in self._old_params.items()))
        mode = "train" if self.model.training else "eval"
        self._metrics[mode]["lfpo/theta_minus_old_norm_before_ema"].append(d_before.item())
        self._metrics[mode]["lfpo/theta_minus_old_norm_after_ema"].append(d_after.item())

    @contextlib.contextmanager
    def _swap_in_old_params(self):
        """Temporarily load θ_old into the (LoRA) parameters (used for rollouts and for π_old(·|x_t)).
        Must not be entered while an autograd graph over these parameters is alive (see _micro_forward_loss)."""
        self._ensure_old_params()
        assert not getattr(self, "_swap_active", False), "_swap_in_old_params is not re-entrant"
        self._swap_active = True
        params = dict(self._trainable_named_params())
        if self._swap_backup is None:
            self._swap_backup = {n: torch.empty_like(params[n].data) for n in self._old_params}
        with torch.no_grad():
            for n, t in self._old_params.items():
                self._swap_backup[n].copy_(params[n].data)
                params[n].data.copy_(t)
        try:
            yield
        finally:
            with torch.no_grad():
                for n, t in self._swap_backup.items():
                    params[n].data.copy_(t)
            self._swap_active = False

    # ------------------------------------------------------------------ Phase 1: rollouts (Alg. 1 lines 3–6)
    def _generate_chunked(self, prompts):
        """super()._generate on chunks of lfpo_gen_chunk prompts (memory), re-padding prompt tensors to a common width."""
        chunk = max(1, int(self.lfpo.lfpo_gen_chunk))
        if len(prompts) <= chunk:
            return super()._generate(prompts)
        outs = [super(LFPOTrainer, self)._generate(prompts[s:s + chunk]) for s in range(0, len(prompts), chunk)]
        # outputs: (prompt_ids, prompt_mask, completion_ids, sampling_masks, unmask_steps, token_logps, token_entropies)
        W = max(o[0].size(1) for o in outs)
        pad_id = self.processing_class.pad_token_id
        pids = torch.cat([torch.nn.functional.pad(o[0], (W - o[0].size(1), 0), value=pad_id) for o in outs], dim=0)
        pmask = torch.cat([torch.nn.functional.pad(o[1], (W - o[1].size(1), 0), value=0) for o in outs], dim=0)
        comp = torch.cat([o[2] for o in outs], dim=0)
        usteps = torch.cat([o[4] for o in outs], dim=0)
        # sampling_masks (B×C×V bool), token_entropies are unused by LFPO: not concatenated (memory). token_logps are the
        # sampler's confidences c_i, kept only for DOCA (RESEARCH_GAPS §3.3).
        tlogps = torch.cat([o[5] for o in outs], dim=0) if self.lfpo.lfpo_doca_mode != "off" else None
        return (pids, pmask, comp, None, usteps, tlogps, None)

    def _generate(self, prompts):
        if self.lfpo.lfpo_rollout_policy == "old" and self.model.training:
            with self._swap_in_old_params():          # Y_q ~ π_old(·|q)   (Alg. 1 line 4)
                return self._generate_chunked(prompts)
        return self._generate_chunked(prompts)

    def _generate_and_score_completions(self, inputs):
        # Copy of AGRPOTrainer._generate_and_score_completions with ONE change: LFPO keeps the raw reward r(τ) ∈ [0,1]
        # (Eq. 10) instead of the group-mean advantage; group statistics are still logged for comparability.
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"
        n_keep_rows = len(inputs); dyn_active = self._dyn_on and self.model.training
        if dyn_active:                                                     # C3: over-generate prompt groups on this rank
            N0 = self.num_generations
            if n_keep_rows % N0 != 0:
                raise RuntimeError("lfpo_dyn_oversample needs whole prompt groups per rank")
            inputs, _n_extra = self._dyn_extend_inputs(inputs, N0)
        prompts = [x["prompt"] for x in inputs]
        prompt_ids, prompt_mask, completion_ids, sampling_masks, unmask_steps, logps, entropies = self._generate(prompts)
        completions = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        prompts_text = self.processing_class.batch_decode(prompt_ids, skip_special_tokens=False)
        completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=False)
        rewards_per_func = self._calculate_rewards(inputs, prompts, completions, None)
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)
        # r(τ) ∈ [0,1]  (p.5; A19: repo reward components rescaled by lfpo_reward_scale)
        lfpo_r = LL.rewards_to_unit_interval(rewards, self.lfpo.lfpo_reward_scale)
        mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1).repeat_interleave(self.num_generations, dim=0)
        std_rewards = rewards.view(-1, self.num_generations).std(dim=1).repeat_interleave(self.num_generations, dim=0)
        is_std_zero = torch.isclose(std_rewards, torch.zeros_like(std_rewards))
        process_slice = slice(self.accelerator.process_index * len(prompts), (self.accelerator.process_index + 1) * len(prompts))
        all_r = lfpo_r.clone()
        lfpo_r = lfpo_r[process_slice]
        for i, reward_func_name in enumerate(self.reward_func_names):
            self._metrics[mode][f"rewards/{reward_func_name}/mean"].append(torch.nanmean(rewards_per_func[:, i]).item())
            self._metrics[mode][f"rewards/{reward_func_name}/std"].append(nanstd(rewards_per_func[:, i]).item())
        self._metrics[mode]["reward"].append(mean_grouped_rewards.mean().item())
        self._metrics[mode]["reward_std"].append(std_rewards.mean().item())
        self._metrics[mode]["frac_reward_zero_std"].append(is_std_zero.float().mean().item())
        self._metrics[mode]["lfpo/r_mean"].append(all_r.mean().item())
        self._metrics[mode]["lfpo/frac_r_one"].append((all_r >= 1.0).float().mean().item())
        self._logs["prompt"].extend(gather_object(prompts_text))
        self._logs["completion"].extend(gather_object(completions_text))
        for i, name in enumerate(self.reward_func_names):
            self._logs["rewards"][name].extend(rewards_per_func[:, i].tolist())
        self._logs["advantages"].extend(all_r.tolist())   # (logged under TRL's 'advantages' key: it is r(τ) here)
        if dyn_active and len(inputs) > n_keep_rows:                       # C3: keep the most informative groups of the pool
            N0 = self.num_generations
            local_rewards = rewards[process_slice].view(-1, N0)
            chosen, informative = LL.dyn_select_groups(local_rewards.cpu(), n_keep_rows // N0, self.lfpo.lfpo_dyn_min_std, self.lfpo.lfpo_reward_scale)
            rows = LL.dyn_group_rows(chosen, N0, device)
            prompt_ids, prompt_mask, completion_ids, unmask_steps = prompt_ids[rows], prompt_mask[rows], completion_ids[rows], unmask_steps[rows]
            logps = logps[rows] if logps is not None else None
            lfpo_r = lfpo_r[rows]
            inputs = [inputs[i] for i in rows.tolist()]; prompts = [x["prompt"] for x in inputs]
            sel_std = local_rewards[chosen].std(dim=1)
            stats = torch.tensor([informative.float().mean().item(), informative[chosen].float().mean().item(),
                                  (sel_std > self.lfpo.lfpo_dyn_min_std).float().mean().item(), lfpo_r.mean().item()], device=device)
            g = self.accelerator.gather(stats.unsqueeze(0)).mean(dim=0)
            self._metrics[mode]["lfpo/dyn_frac_informative_pool"].append(g[0].item())
            self._metrics[mode]["lfpo/dyn_frac_informative_selected"].append(g[1].item())
            self._metrics[mode]["lfpo/dyn_selected_r_mean"].append(g[3].item())
            self._metrics[mode]["lfpo/dyn_pool_groups"].append(float(local_rewards.size(0)))
        # NOTE: `prompt_ids` must stay the FIRST key — TRL's split_tensor_dict takes the batch size from the first value.
        out = {
            "prompt_ids": prompt_ids, "prompt_mask": prompt_mask, "completion_ids": completion_ids,
            "lfpo_r": lfpo_r, "unmask_steps": unmask_steps,
        }
        # ---- research extensions (RESEARCH_GAPS.md): group membership (TRL shuffles the rows of this dict before
        # compute_loss, so the N siblings of a prompt are identified by this id, not by adjacency), sampler confidences
        # (DOCA) and the gold answers needed to re-score greedy fills (DOCA-full). Extra keys are inert for the default path.
        B = completion_ids.size(0)
        N = self.num_generations if self.model.training else getattr(self, "num_generations_eval", self.num_generations)
        out["group_id"] = torch.arange(B, device=device) // N
        if self._research_on:
            if B % N != 0 or any(prompts[g * N + k] != prompts[g * N] for g in range(B // N) for k in range(N)):
                raise RuntimeError("LFPO research extensions need the local batch to consist of whole prompt groups (N consecutive rows per prompt)")
        if self.lfpo.lfpo_doca_mode != "off":
            last_step, _ = LL.last_non_eos(completion_ids, unmask_steps, self.eos_token_id)
            out["lfpo_conf"] = LL.conf_from_sampler_logps(logps, unmask_steps, last_step)   # c_i; 0 on EOS fill (audit 1)
        if self.lfpo.lfpo_doca_mode == "full":
            out["doca_answer"] = [str(x.get("answer", "")) for x in inputs]      # list: permuted with the rows by TRL
        return out

    # ------------------------------------------------------------------ Phase 2: block-wise rectified optimization
    def _sample_timesteps(self, completion_ids, unmask_steps):
        """Per trajectory i: L_i = last_step_i+1 valid denoising steps (A5) and K'_i stratified timesteps (Eq. 11).
        Returns (list of LongTensors ts_i, last_step [B], last_pos [B] = last non-EOS token position)."""
        last_step, last_pos = LL.last_non_eos(completion_ids, unmask_steps, self.eos_token_id)   # AGRPO l.256-257 / l.122-123
        L = (last_step + 1).clamp(min=1).tolist()
        ts_list = []
        for Li in L:
            if Li < self.lfpo.lfpo_k and self.lfpo.lfpo_short_traj == "with_replacement":
                ts = torch.randint(0, Li, (self.lfpo.lfpo_k,), generator=self._lfpo_gen).sort()[0]
            else:
                ts = LL.stratified_timesteps(Li, self.lfpo.lfpo_k, self._lfpo_gen)
            ts_list.append(ts)
        return ts_list, last_step, last_pos

    def _build_blocks(self, ts_list, B):
        """Partition the B×K' (y,t) states of this rank into blocks (Alg. 1 line 8). Returns (blocks, weights_per_block).
        'trajs' (A31 decided): a block = lfpo_block_trajs consecutive trajectories with ALL their K' timesteps — Alg. 1
        lines 10-11 literally (L_B = Σ_{(y,r)∈B_m} Σ_{t∈T_y}); the number of blocks is identical on every rank.
        'states': shuffled (y,t) states in blocks of lfpo_block_size (§4.2 "partition the B×N×K samples"), padded to the
        global maximum with zero-weight duplicates so all ranks issue the same number of DDP all-reduces."""
        cfg = self.lfpo
        if cfg.lfpo_block_mode == "trajs":
            traj_blocks = [list(range(a, min(a + cfg.lfpo_block_trajs, B))) for a in range(0, B, cfg.lfpo_block_trajs)]
            blocks = [[(i, int(t)) for i in tb for t in ts_list[i].tolist()] for tb in traj_blocks]
            return blocks, [[1.0] * len(b) for b in blocks]
        states = [(i, int(t)) for i in range(B) for t in ts_list[i].tolist()]
        perm = torch.randperm(len(states), generator=self._lfpo_gen).tolist()
        states = [states[q] for q in perm]
        n_local = torch.tensor([len(states)], device=self.accelerator.device)
        n_max = int(self.accelerator.gather(n_local).max().item())
        weights = [1.0] * len(states) + [0.0] * (n_max - len(states))
        states = states + [states[-1]] * (n_max - len(states))
        bs = cfg.lfpo_block_size
        return [states[a:a + bs] for a in range(0, n_max, bs)], [weights[a:a + bs] for a in range(0, n_max, bs)]

    def _micro_forward_loss(self, model, states, weights, prompt_ids, prompt_mask, completion_ids, unmask_steps, lfpo_r, last_pos, denom,
                            rho=None, gcvt=None, align=None):
        """One micro-batch of (y,t) states: forward π_old (θ_old swapped in, no grad) and π_θ (grad) at the states x_t;
        per-state loss r·CE⁺ + (1−r)·CE⁻ (Eq. 10) over the state's masked completion positions predicting the final tokens
        y; returns Σ_states weight·state_loss / denom (denom = number of real states in the BLOCK when block_reduction is
        'mean', else 1) plus stats.
        Research extensions (RESEARCH_GAPS.md; both None by default → the paper objective exactly as before):
          rho  [B, C] per-position credits ρ_i (D1 DOCA): the per-state weights become (ρ_i, 1−ρ_i) instead of (r, 1−r);
          gcvt (row_group [B], sib_tok {g: [N, C]}, w_pos {g: [N]}, w_neg {g: [N]}) (D2): the targets become the sibling
               distributions q⁺/q⁻ (attract CE + λ·bounded unlikelihood); no π_old forward is needed."""
        cfg = self.lfpo
        idx = torch.tensor([i for i, _ in states], device=completion_ids.device)
        ts = torch.tensor([t for _, t in states], device=completion_ids.device)
        C = completion_ids.size(1)
        comp = completion_ids[idx]                                     # [b, C] final tokens y
        x_t = LL.state_at_step(comp, unmask_steps[idx], ts, self.args.mask_token_id)      # (A4) recorded trajectory state
        input_ids = torch.cat((prompt_ids[idx], x_t), dim=1)
        attention_mask = torch.cat((prompt_mask[idx], torch.ones_like(x_t, dtype=torch.bool)), dim=1)
        pos = LL.select_positions(x_t, unmask_steps[idx], ts, self.args.mask_token_id, cfg.lfpo_positions,
                                  cfg.lfpo_mask_after_eos, last_pos[idx],
                                  keep_first_eos=cfg.lfpo_first_eos_is_decision)             # (A3/A32) positions carrying loss; first EOS = stop decision
        n_eos_target = (comp[pos] == self.eos_token_id).sum().item()
        fast = bool(getattr(self.args, "fast_paths", False))
        r_rows = [float(lfpo_r[idx[j]]) for j in range(len(states))]
        if gcvt is not None:
            return self._micro_forward_loss_gcvt(model, weights, idx, comp, input_ids, attention_mask, pos, n_eos_target, denom, rho, gcvt, fast)
        # which states need π_old at all: (1−r)·CE⁻ vanishes for r = 1 (EXACT skip, flag lfpo_skip_old_for_r1); with
        # per-position credits (DOCA) the CE⁻ weight is 1−ρ_i, so π_old is always needed
        need_old_rows = [True] * len(states)
        if rho is None and fast and cfg.lfpo_skip_old_for_r1 and cfg.lfpo_ce_mode == "nft" and cfg.lfpo_loss_terms in ("all", "pos"):
            need_old_rows = [(cfg.lfpo_loss_terms == "all" and (1.0 - r) > 0.0) for r in r_rows]
        # π_old FIRST (θ_old swapped in, no grad) so that no autograd graph exists while parameters are swapped; then π_θ.
        if fast:
            # EXACT fast path (fast_paths.py): strip common left padding (mask-free -> SDPA flash), run the transformer
            # without its LM head, apply the (LoRA) head only at the loss positions.
            input_ids, attention_mask, _ = strip_left_padding(input_ids, attention_mask)
            keep = torch.tensor(need_old_rows, device=input_ids.device)
            sel_all = lambda h: h[:, -C:][pos]
            with torch.no_grad(), self._swap_in_old_params():
                if bool(keep.all()):
                    logits_old = forward_logits_at(model, input_ids, sel_all, attention_mask=attention_mask).float()
                elif bool(keep.any()):
                    am_sub = attention_mask[keep] if attention_mask is not None else None
                    pos_keep = pos[keep]
                    logits_old_sub = forward_logits_at(model, input_ids[keep], lambda h: h[:, -C:][pos_keep], attention_mask=am_sub).float()
                else:
                    logits_old_sub = None
            logits_theta = forward_logits_at(model, input_ids, sel_all, attention_mask=attention_mask).float()   # [Npos, V]  π_θ (grad)
            if not bool(keep.all()):
                # positions of states without a π_old forward get π_old := π_θ (detached) → CE⁻ = CE⁺ there, weight 0
                logits_old = logits_theta.detach().clone()
                if logits_old_sub is not None:
                    row_of_pos = pos.nonzero(as_tuple=True)[0]                                       # state index of each position
                    logits_old[keep[row_of_pos]] = logits_old_sub
                    del logits_old_sub
        else:
            with torch.no_grad(), self._swap_in_old_params():
                logits_old = model(input_ids, attention_mask=attention_mask).logits[:, -C:][pos]    # [Npos, V]  π_old (detached)
            logits_theta = model(input_ids, attention_mask=attention_mask).logits[:, -C:][pos]      # [Npos, V]  π_θ (grad)
        targets = comp[pos]
        ce_pos_all, ce_neg_all, al_att_all, al_rep_all = [], [], [], []
        if align is not None:                                          # C4: candidates of the selected positions
            al_tok = align[0][idx][pos]; al_a = align[1][idx][pos]; al_b = align[2][idx][pos]      # [Npos, M]
        for s0 in range(0, targets.numel(), cfg.lfpo_logit_chunk):     # full-vocab log-softmax in chunks (memory)
            cp, cn = LL.lfpo_position_terms(logits_theta[s0:s0 + cfg.lfpo_logit_chunk], logits_old[s0:s0 + cfg.lfpo_logit_chunk],
                                            targets[s0:s0 + cfg.lfpo_logit_chunk], cfg.lfpo_beta,
                                            ce_mode=cfg.lfpo_ce_mode, normalize=cfg.lfpo_normalize_implicit)
            ce_pos_all.append(cp); ce_neg_all.append(cn)
            if align is not None:
                aa, rr = LL.aligned_position_terms(logits_theta[s0:s0 + cfg.lfpo_logit_chunk], al_tok[s0:s0 + cfg.lfpo_logit_chunk],
                                                   al_a[s0:s0 + cfg.lfpo_logit_chunk], al_b[s0:s0 + cfg.lfpo_logit_chunk])
                al_att_all.append(aa); al_rep_all.append(rr)
        ce_pos = torch.cat(ce_pos_all) if ce_pos_all else logits_theta.new_zeros(0)
        ce_neg = torch.cat(ce_neg_all) if ce_neg_all else logits_theta.new_zeros(0)
        if align is not None:
            al_att = torch.cat(al_att_all) if al_att_all else logits_theta.new_zeros(0)
            al_rep = torch.cat(al_rep_all) if al_rep_all else logits_theta.new_zeros(0)
        counts = pos.sum(dim=1).tolist()
        total = logits_theta.sum() * 0.0
        st = {"ce_pos_sum": 0.0, "ce_neg_sum": 0.0, "n_ce": 0, "n_ce_neg": 0, "n_pos": 0, "n_eos": n_eos_target, "n_states": 0,
              "align_attract_sum": 0.0, "align_repel_sum": 0.0}
        off = 0
        for j, n in enumerate(counts):
            if n == 0:                                                 # fully-unmasked state (only possible with flags)
                continue
            r = r_rows[j]
            if rho is None:
                sl = LL.lfpo_state_loss(ce_pos[off:off + n], ce_neg[off:off + n], r, cfg.lfpo_loss_terms, cfg.lfpo_position_reduction)
            else:                                                      # D1: per-position credits ρ_i replace the scalar r
                w_pos = rho[idx[j]][pos[j]]
                sl = LL.weighted_state_loss(ce_pos[off:off + n], ce_neg[off:off + n], w_pos, 1.0 - w_pos, cfg.lfpo_loss_terms, cfg.lfpo_position_reduction)
            if align is not None:                                      # C4: + λ_a · mean|sum_i (attract_i + λ_r repel_i)
                al = al_att[off:off + n] + cfg.lfpo_align_repel_lambda * al_rep[off:off + n]
                sl = sl + cfg.lfpo_align_lambda * (al.mean() if cfg.lfpo_position_reduction == "mean" else al.sum())
            total = total + weights[j] * sl                            # weights: 1 real state / 0 DDP-padding duplicate
            if weights[j] > 0:
                if align is not None:
                    st["align_attract_sum"] += al_att[off:off + n].mean().item(); st["align_repel_sum"] += al_rep[off:off + n].mean().item()
                st["ce_pos_sum"] += ce_pos[off:off + n].mean().item()
                if need_old_rows[j]:                                   # CE⁻ metric only where π_old was actually evaluated
                    st["ce_neg_sum"] += ce_neg[off:off + n].mean().item(); st["n_ce_neg"] += 1
                st["n_ce"] += 1; st["n_pos"] += n; st["n_states"] += 1
            off += n
        return total / denom, st

    # ------------------------------------------------------------------ research extensions (notes/RESEARCH_GAPS.md)
    def _micro_forward_loss_gcvt(self, model, weights, idx, comp, input_ids, attention_mask, pos, n_eos_target, denom, rho, gcvt, fast):
        """D2 (RESEARCH_GAPS §4): per masked position i of state (y^(j), t): attract = CE(q̃⁺_i, π_θ), repel = U(q̃⁻_i, π_θ)
        (LL.gcvt_position_terms; sibling weights restricted to siblings alive at position i, LL.gcvt_alive_weights);
        state loss = mean|sum_i [ w⁺_i·attract_i + λ·w⁻_i·repel_i ] with (w⁺, w⁻) = (ρ_i, 1−ρ_i) if DOCA is on else (1, 1)
        (§4.3 / §5). Only the π_θ forward is needed."""
        cfg = self.lfpo
        row_group, sib_tok, wpos_pc, wneg_pc = gcvt
        C = comp.size(1)
        if fast:
            input_ids, attention_mask, _ = strip_left_padding(input_ids, attention_mask)
            logits_theta = forward_logits_at(model, input_ids, lambda h: h[:, -C:][pos], attention_mask=attention_mask).float()
        else:
            logits_theta = model(input_ids, attention_mask=attention_mask).logits[:, -C:][pos].float()
        # sibling tokens / per-position weights for every selected position, in the same (state-major) order as `pos`
        counts = pos.sum(dim=1).tolist()
        sib_list, wp_list, wn_list = [], [], []
        for j, n in enumerate(counts):
            if n == 0:
                continue
            g = int(row_group[idx[j]])
            sib_list.append(sib_tok[g][:, pos[j]].t())                       # [n_j, N]
            wp_list.append(wpos_pc[g][:, pos[j]].t())                        # [n_j, N] (alive-renormalized)
            wn_list.append(wneg_pc[g][:, pos[j]].t())
        sib = torch.cat(sib_list) if sib_list else comp.new_zeros((0, 1))
        wpos = torch.cat(wp_list) if wp_list else logits_theta.new_zeros((0, 1))
        wneg = torch.cat(wn_list) if wn_list else logits_theta.new_zeros((0, 1))
        att_all, rep_all, sharp_all = [], [], []
        for s0 in range(0, sib.size(0), cfg.lfpo_logit_chunk):
            a_, r_, sh_ = LL.gcvt_position_terms(logits_theta[s0:s0 + cfg.lfpo_logit_chunk], sib[s0:s0 + cfg.lfpo_logit_chunk],
                                                wpos[s0:s0 + cfg.lfpo_logit_chunk], wneg[s0:s0 + cfg.lfpo_logit_chunk],
                                                attract_mode=cfg.lfpo_gcvt_attract_mode, neg_mode=cfg.lfpo_gcvt_neg_mode)
            att_all.append(a_); rep_all.append(r_); sharp_all.append(sh_)
        attract = torch.cat(att_all) if att_all else logits_theta.new_zeros(0)
        repel = torch.cat(rep_all) if rep_all else logits_theta.new_zeros(0)
        sharp = torch.cat(sharp_all) if sharp_all else logits_theta.new_zeros(0)
        total = logits_theta.sum() * 0.0
        st = {"ce_pos_sum": 0.0, "ce_neg_sum": 0.0, "n_ce": 0, "n_ce_neg": 0, "n_pos": 0, "n_eos": n_eos_target, "n_states": 0,
              "gcvt_sharp_sum": 0.0, "gcvt_attract_sum": 0.0, "gcvt_repel_sum": 0.0}
        off = 0
        for j, n in enumerate(counts):
            if n == 0:
                continue
            if rho is None:
                w_p = torch.ones(n, device=attract.device); w_n = w_p
            else:
                w_p = rho[idx[j]][pos[j]]; w_n = 1.0 - w_p
            sl = LL.weighted_state_loss(attract[off:off + n], repel[off:off + n], w_p, cfg.lfpo_gcvt_lambda * w_n,
                                        cfg.lfpo_loss_terms, cfg.lfpo_position_reduction)
            total = total + weights[j] * sl
            if weights[j] > 0:
                am = attract[off:off + n].mean().item(); rm = repel[off:off + n].mean().item()
                st["ce_pos_sum"] += am; st["ce_neg_sum"] += rm; st["n_ce_neg"] += 1      # (lfpo/ce_pos|ce_neg = attract|repel here)
                st["gcvt_attract_sum"] += am; st["gcvt_repel_sum"] += rm
                st["gcvt_sharp_sum"] += sharp[off:off + n].mean().item()
                st["n_ce"] += 1; st["n_pos"] += n; st["n_states"] += 1
            off += n
        return total / denom, st

    def _gcvt_structs(self, completion_ids, unmask_steps, lfpo_r, group_id):
        """D2 per-group structures: sibling tokens [N, C] and per-position weights [N, C] = the self-normalized reward
        weights (RESEARCH_GAPS §4.2) restricted to the siblings still generating at each position (audit finding 3)."""
        C = completion_ids.size(1)
        _, last_pos = LL.last_non_eos(completion_ids, unmask_steps, self.eos_token_id)
        # alive at position p = still deciding there; the first EOS (last_pos + 1) is the stop decision and counts as alive
        # when lfpo_first_eos_is_decision (v2.1) — without it no sibling ever contributes EOS to q+/q- (v2's length drift).
        limit = last_pos + 1 if self.lfpo.lfpo_first_eos_is_decision else last_pos
        alive_all = torch.arange(C, device=completion_ids.device).unsqueeze(0) <= limit.unsqueeze(1)        # [B, C]
        sib_tok, wpos_pc, wneg_pc = {}, {}, {}
        for g in torch.unique(group_id).tolist():
            members = (group_id == g).nonzero(as_tuple=True)[0]
            sib_tok[g] = completion_ids[members]
            w_pos, w_neg = LL.group_reward_weights(lfpo_r[members], self.lfpo.lfpo_gcvt_beta)
            wpos_pc[g] = LL.gcvt_alive_weights(w_pos, alive_all[members])
            wneg_pc[g] = LL.gcvt_alive_weights(w_neg, alive_all[members])
        return (group_id, sib_tok, wpos_pc, wneg_pc)

    @torch.no_grad()
    def _doca_values(self, model, completion_ids, unmask_steps, prompt_ids, prompt_mask, eval_sets, answers):
        """D1 'DOCA-full' (RESEARCH_GAPS §3.2): V(x_t) = r(greedy-fill(x_t)) for every (trajectory i, step t) in eval_sets
        (dict i -> sorted LongTensor of steps). One no-grad forward per micro-batch of states (argmax at all masked
        completion positions), decoded and re-scored with the run's reward functions. Returns dict (i, t) -> V ∈ [0,1]."""
        cfg = self.lfpo
        C = completion_ids.size(1)
        pairs = [(i, int(t)) for i, ts in eval_sets.items() for t in ts.tolist()]
        values = {}
        fast = bool(getattr(self.args, "fast_paths", False))
        ctx = self._swap_in_old_params() if cfg.lfpo_doca_value_policy == "old" else contextlib.nullcontext()
        was_training = model.training
        model.eval()                                     # V is a deterministic value (no dropout); restored below
        self._doca_cache = {}                            # decoded text -> reward (many nearby fills are identical)
        try:
            with ctx:
                for a in range(0, len(pairs), max(1, cfg.lfpo_doca_micro)):
                    mb = pairs[a:a + max(1, cfg.lfpo_doca_micro)]
                    idx = torch.tensor([i for i, _ in mb], device=completion_ids.device)
                    ts = torch.tensor([t for _, t in mb], device=completion_ids.device)
                    x_t = LL.state_at_step(completion_ids[idx], unmask_steps[idx], ts, self.args.mask_token_id)
                    fill = x_t == self.args.mask_token_id
                    input_ids = torch.cat((prompt_ids[idx], x_t), dim=1)
                    attention_mask = torch.cat((prompt_mask[idx], torch.ones_like(x_t, dtype=torch.bool)), dim=1)
                    if fast:
                        input_ids, attention_mask, _ = strip_left_padding(input_ids, attention_mask)
                        logits = forward_logits_at(model, input_ids, lambda h: h[:, -C:][fill], attention_mask=attention_mask)
                    else:
                        logits = model(input_ids, attention_mask=attention_mask).logits[:, -C:][fill]
                    filled = x_t.clone()
                    filled[fill] = logits.argmax(dim=-1).to(filled.dtype)
                    texts = self.processing_class.batch_decode(filled, skip_special_tokens=True)
                    v = self._doca_rewards(texts, [answers[int(i)] for i in idx.tolist()])
                    for (i, t), vv in zip(mb, v.tolist()):
                        values[(i, t)] = vv
        finally:
            model.train(was_training)
            self._doca_cache = None
        return values

    def _doca_rewards(self, texts, answers):
        """Total (weighted) reward of decoded completions with the run's reward functions, mapped to [0,1] like r(τ).
        Memoized per (text, answer) within one _doca_values call (greedy fills of nearby states are often identical)."""
        device = self.accelerator.device
        cache = getattr(self, "_doca_cache", None)
        cache = cache if cache is not None else {}
        todo = [k for k, (t, a) in enumerate(zip(texts, answers)) if (t, a) not in cache]
        if todo:
            tt = [texts[k] for k in todo]; aa = [answers[k] for k in todo]
            tot = torch.zeros(len(tt))
            for f, w in zip(self.reward_funcs, self.reward_weights.float().cpu()):
                out = f(completions=tt, answer=aa)
                out = torch.tensor([0.0 if o is None else float(o) for o in out])
                tot = tot + w * torch.nan_to_num(out, nan=0.0)
            for k, v in zip(todo, tot.tolist()):
                cache[(texts[k], answers[k])] = v
        vals = torch.tensor([cache[(t, a)] for t, a in zip(texts, answers)], device=device)
        return LL.rewards_to_unit_interval(vals, self.lfpo.lfpo_reward_scale)

    def _doca_rho(self, model, inputs, ts_list, last_step, prompt_ids, prompt_mask, completion_ids, unmask_steps, lfpo_r, group_id):
        """D1: per-position credits ρ [B, C] (RESEARCH_GAPS §3.3–3.4), group-normalized over the N siblings of each prompt;
        groups without value spread fall back to ρ ≡ r (audit finding 4); EOS-fill positions and early commits per
        LL.doca_apply_fallbacks. Returns (rho, stats)."""
        cfg = self.lfpo
        B, C = completion_ids.shape
        conf = inputs["lfpo_conf"]
        L = (last_step + 1).clamp(min=1)
        a = torch.zeros(B, C, device=completion_ids.device)
        stats = {"v_sum": 0.0, "n_v": 0, "n_groups": 0, "n_degenerate": 0}
        if cfg.lfpo_doca_mode == "cheap":
            for i in range(B):
                a[i] = LL.doca_cheap_credit(unmask_steps[i], conf[i], float(lfpo_r[i]), int(L[i]))
        else:
            eval_sets = {i: torch.unique(torch.cat([torch.zeros(1, dtype=torch.long), ts_list[i].long()])).sort()[0] for i in range(B)}
            values = self._doca_values(model, completion_ids, unmask_steps, prompt_ids, prompt_mask, eval_sets, inputs["doca_answer"])
            for i in range(B):
                es = eval_sets[i].to(completion_ids.device)
                vals = torch.tensor([values[(i, int(t))] for t in eval_sets[i].tolist()], device=completion_ids.device)
                a[i] = LL.doca_interval_credit(unmask_steps[i], conf[i], es, vals, float(lfpo_r[i]))
                stats["v_sum"] += float(vals.sum()); stats["n_v"] += vals.numel()
        rho = torch.empty_like(a)
        for g in torch.unique(group_id).tolist():
            m = group_id == g
            r_g, degenerate = LL.doca_group_normalize(a[m])
            if degenerate:                                                     # no value spread: keep the trajectory reward
                r_g = lfpo_r[m].float().unsqueeze(1).expand(-1, C)
                stats["n_degenerate"] += 1
            rho[m] = r_g
            stats["n_groups"] += 1
        rho = LL.doca_apply_fallbacks(rho, unmask_steps, lfpo_r, last_step, min_frac=cfg.lfpo_doca_min_frac, mix=cfg.lfpo_doca_mix)
        stats["rho_mean"] = rho.mean().item(); stats["rho_frac_high"] = (rho > 0.6).float().mean().item()
        stats["rho_frac_low"] = (rho < 0.4).float().mean().item()
        return rho, stats

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("LFPOTrainer does not support returning outputs")
        cfg = self.lfpo
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, unmask_steps, lfpo_r = inputs["completion_ids"], inputs["unmask_steps"], inputs["lfpo_r"]
        B = completion_ids.size(0)
        ts_list, last_step, last_pos = self._sample_timesteps(completion_ids, unmask_steps)
        blocks, weights_per_block = self._build_blocks(ts_list, B)          # Alg. 1 line 8; each block = ONE update
        M = len(blocks)
        agg = {"ce_pos_sum": 0.0, "ce_neg_sum": 0.0, "n_ce": 0, "n_ce_neg": 0, "n_pos": 0, "n_eos": 0, "n_states": 0, "block_loss_sum": 0.0,
               "grad_norm_sum": 0.0, "n_grad_norm": 0}
        if M == 0:
            raise RuntimeError("LFPO: empty block list (no trajectories on this rank)")
        micro = max(1, cfg.lfpo_micro_states) if cfg.lfpo_block_mode == "trajs" else max(len(b) for b in blocks)
        # ---- research extensions (RESEARCH_GAPS.md): per-position credits (D1) and group-contrastive targets (D2)
        rho, gcvt, doca_stats = None, None, None
        if cfg.lfpo_doca_mode != "off":
            rho, doca_stats = self._doca_rho(model, inputs, ts_list, last_step, prompt_ids, prompt_mask, completion_ids, unmask_steps, lfpo_r, inputs["group_id"])
        if cfg.lfpo_target_mode == "gcvt":
            gcvt = self._gcvt_structs(completion_ids, unmask_steps, lfpo_r, inputs["group_id"])
            agg["gcvt_sharp_sum"] = 0.0; agg["gcvt_attract_sum"] = 0.0; agg["gcvt_repel_sum"] = 0.0
        align, align_stats = None, None
        if float(cfg.lfpo_align_lambda) > 0.0 and cfg.lfpo_target_mode == "implicit":       # C4 (additive to the paper loss)
            align, align_stats = self._align_structs(completion_ids, unmask_steps, lfpo_r, inputs["group_id"])
            agg["align_attract_sum"] = 0.0; agg["align_repel_sum"] = 0.0
        loss = None
        for m, (block, w) in enumerate(zip(blocks, weights_per_block)):
            n_real = max(sum(w), 1.0)
            denom = n_real if cfg.lfpo_block_reduction == "mean" else 1.0     # Alg. 1 l.11 sum (÷|B_m| if 'mean')
            if cfg.lfpo_update_mode == "accumulate":
                denom = denom * M                                              # single update over all blocks
            micro_batches = [(block[a:a + micro], w[a:a + micro]) for a in range(0, len(block), micro)]
            block_loss_val = 0.0
            for j, (mb, mw) in enumerate(micro_batches):
                last_micro = j == len(micro_batches) - 1
                last_block = m == M - 1
                sync = last_micro and cfg.lfpo_update_mode == "per_block"    # exactly ONE synchronizing backward per block
                # DDP no_sync must enclose the FORWARD (the reducer decides at forward time whether the backward syncs);
                # non-final micro-batches accumulate locally, so ranks may have different micro-batch counts safely.
                ctx = contextlib.nullcontext() if sync else self.accelerator.no_sync(model)
                with ctx:
                    part, st = self._micro_forward_loss(model, mb, mw, prompt_ids, prompt_mask, completion_ids, unmask_steps, lfpo_r, last_pos, denom,
                                                        rho=rho, gcvt=gcvt, align=align)
                    for k in ("ce_pos_sum", "ce_neg_sum", "n_ce", "n_ce_neg", "n_pos", "n_eos", "n_states"):
                        agg[k] += st[k]
                    if align is not None:
                        agg["align_attract_sum"] += st.get("align_attract_sum", 0.0); agg["align_repel_sum"] += st.get("align_repel_sum", 0.0)
                    if gcvt is not None:
                        for k in ("gcvt_sharp_sum", "gcvt_attract_sum", "gcvt_repel_sum"):
                            agg[k] += st.get(k, 0.0)
                    block_loss_val += part.item()
                    if last_block and last_micro:
                        loss = part                # returned: the Trainer's (synchronizing) backward + step perform update M
                        break
                    self.accelerator.backward(part)
                if sync:
                    # last micro-batch of block m < M: Alg. 1 line 12: θ ← θ − η∇_θ L_B  (clip → AdamW step → zero_grad)
                    if self.args.max_grad_norm is not None and self.args.max_grad_norm > 0:
                        gn = self.accelerator.clip_grad_norm_(model.parameters(), self.args.max_grad_norm)
                        agg["grad_norm_sum"] += float(gn); agg["n_grad_norm"] += 1
                    self.optimizer.step()
                    # (LR schedule stepped once per ITERATION by the Trainer — METHOD §3 A23)
                    self.optimizer.zero_grad()
                del part                                                   # Alg. 1 line 13: free the graph
            agg["block_loss_sum"] += block_loss_val
            if m < M - 1:
                torch.cuda.empty_cache()                                   # limit allocator fragmentation between blocks
        # ---- metrics (scalar gathers) ----
        mode = "train" if self.model.training else "eval"
        dev = self.accelerator.device
        def gsum(x): return self.accelerator.gather(torch.tensor([float(x)], device=dev)).sum().item()
        n_ce = max(gsum(agg["n_ce"]), 1.0); n_st = max(gsum(agg["n_states"]), 1.0); n_pos = max(gsum(agg["n_pos"]), 1.0)
        self._metrics[mode]["lfpo/ce_pos"].append(gsum(agg["ce_pos_sum"]) / n_ce)
        self._metrics[mode]["lfpo/ce_neg"].append(gsum(agg["ce_neg_sum"]) / max(gsum(agg["n_ce_neg"]), 1.0))
        self._metrics[mode]["lfpo/mean_masked_positions"].append(n_pos / n_st)
        self._metrics[mode]["lfpo/frac_eos_targets"].append(gsum(agg["n_eos"]) / n_pos)
        self._metrics[mode]["lfpo/blocks_per_iter"].append(float(M))
        self._metrics[mode]["lfpo/states_per_iter"].append(n_st / self.accelerator.num_processes)
        self._metrics[mode]["lfpo/block_loss_mean"].append(gsum(agg["block_loss_sum"]) / (M * self.accelerator.num_processes))
        self._metrics[mode]["lfpo/grad_norm_blocks"].append(gsum(agg["grad_norm_sum"]) / max(gsum(agg["n_grad_norm"]), 1.0))
        if gcvt is not None:
            self._metrics[mode]["lfpo/gcvt_sharp"].append(gsum(agg["gcvt_sharp_sum"]) / n_ce)   # mean mass of q⁺'s top token
            self._metrics[mode]["lfpo/gcvt_attract"].append(gsum(agg["gcvt_attract_sum"]) / n_ce)
            self._metrics[mode]["lfpo/gcvt_repel"].append(gsum(agg["gcvt_repel_sum"]) / n_ce)
        if align is not None:
            self._metrics[mode]["lfpo/align_attract"].append(gsum(agg["align_attract_sum"]) / n_ce)
            self._metrics[mode]["lfpo/align_repel"].append(gsum(agg["align_repel_sum"]) / n_ce)
            self._metrics[mode]["lfpo/align_match_rate"].append(gsum(float(align_stats["n_match"])) / max(gsum(float(align_stats["n_dec"])), 1.0))
            self._metrics[mode]["lfpo/align_contrast_rate"].append(gsum(float(align_stats["n_contrast"])) / max(gsum(float(align_stats["n_dec"])), 1.0))
        if doca_stats is not None:
            self._metrics[mode]["lfpo/doca_rho_mean"].append(gsum(doca_stats["rho_mean"]) / self.accelerator.num_processes)
            self._metrics[mode]["lfpo/doca_rho_frac_high"].append(gsum(doca_stats["rho_frac_high"]) / self.accelerator.num_processes)
            self._metrics[mode]["lfpo/doca_rho_frac_low"].append(gsum(doca_stats["rho_frac_low"]) / self.accelerator.num_processes)
            self._metrics[mode]["lfpo/doca_frac_degenerate_groups"].append(gsum(doca_stats["n_degenerate"]) / max(gsum(doca_stats["n_groups"]), 1.0))
            if cfg.lfpo_doca_mode == "full":
                self._metrics[mode]["lfpo/doca_v_mean"].append(gsum(doca_stats["v_sum"]) / max(gsum(doca_stats["n_v"]), 1.0))
        return loss   # last micro-batch of the last block: the Trainer's backward + optimizer step perform the final update
