# RSPO (built from the paper, arXiv:2605.10218 v1) — countdown run definition (sourced by baselines/run_baseline.sh).
# There is no official code: OFFICIAL_ARGS are the paper's printed values (App. G p. 22-23, §5.1 p. 7-8) on top of d1's
# train.yaml for every knob the paper does not print (SPEC.md §2; RECIPE.md lists each knob with its source).
# REPRO_ARGS are the declared deviations (DEVIATIONS.md): seed, budget (900 rollout rounds), checkpoint cadence, prompt length.
METHOD=rspo
TASK=countdown
STACK=d1                                        # Python stack: baselines/requirements-d1.txt (activate it before run_baseline.sh)
ENTRY=diffu-grpo/rspo_train.py                   # relative to repro/
ACCEL_CONFIG=diffu-grpo/slurm_scripts/accelerate_a100.yaml   # d1's DeepSpeed ZeRO-2 config (paper: TRL on 8 H100)
OFFICIAL_GPUS=8                                  # App. G: 8 x H100-80G
MU=1                                             # USER 2026-10-08: one update per rollout round (Alg. 1)
ROUNDS=900                                       # same 900 rollout rounds as PACT/AGRPO
EVAL_CONFIG=eval_instruct_countdown.yaml
EVAL_TAG=countdown
ACT_CKPT=                                           # D9: probe verdict
OFFICIAL_ARGS=(
  --config diffu-grpo/slurm_scripts/train.yaml   # d1 defaults for unprinted knobs (LoRA dropout 0.05, targets, block/steps names)
  --dataset countdown
  --num_iterations 1                             # USER 2026-10-08 (mu = 1)
  --learning_rate 3e-6                           # App. G
  --lr_scheduler_type constant                   # App. G "constant learning-rate schedule" (R6: no warmup)
  --warmup_ratio 0.0
  --weight_decay 0.01                            # App. G (d1: 0.1)
  --adam_beta1 0.9 --adam_beta2 0.99             # App. G
  --max_grad_norm 0.2                            # App. G
  --lora_r 128 --lora_alpha 64                   # §5.1, App. G
  --num_generations 6                          # App. G: G = 6
  --per_device_train_batch_size 6             # R5: 6 x 8 GPUs x accum 2 = 96 completions = 16 prompts per step (App. G total 96)
  --gradient_accumulation_steps 2
  --generation_batch_size 6                  # chunking of d1's generate only (no effect on the sampled distribution)
  --max_completion_length 256 --block_length 32 --diffusion_steps 128   # §5.1/App. G rollout sampler (= d1)
  --temperature 0.9                              # App. G p. 23
  --beta 0.0                                     # no KL term (Eq. 3.3)
  --sync_ref_model false                         # reference fixed (§3.3, App. F); inert with PEFT anyway
  --rspo_lambda 0.01 --rspo_K 2                  # §5.1, App. G
)
REPRO_ARGS=(
  --load_in_4bit false                           # informational: 4-bit is hard-coded in d1's entry and removed (D2)
  --seed 333                                     # user decision (d1 yaml: 42)
  --max_steps $((ROUNDS * MU))                   # 900 optimizer steps = 900 rounds (paper: {'gsm8k': 'up to 1.5k', 'math': 'up to 1.5k', 'countdown': 'up to 2k', 'sudoku': 'up to 2k'} steps)
  --save_steps $((25 * MU))                      # every 25 rounds (paper evaluates every 100 steps)
  --save_total_limit 100
  --max_prompt_length 200                       # d1 default kept: longest PACT countdown prompt is 190 tokens
)
