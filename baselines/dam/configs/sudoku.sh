# DAM (built from the paper, ICLR 2026, arXiv:2602.07132 v2) — sudoku run definition (sourced by baselines/run_baseline.sh).
# There is no official code: OFFICIAL_ARGS are the paper's printed values (App. C.2 p. 31-33) on top of d1's train.yaml
# (the paper builds on d1's code) for every knob it does not print (SPEC.md §2; RECIPE.md lists each knob with its source).
# REPRO_ARGS are the declared deviations (DEVIATIONS.md): seed, budget (900 rollout rounds), checkpoint cadence, prompt length.
METHOD=dam
TASK=sudoku
STACK=d1                                        # Python stack: baselines/requirements-d1.txt (activate it before run_baseline.sh)
ENTRY=diffu-grpo/dam_train.py                    # relative to repro/
ACCEL_CONFIG=diffu-grpo/slurm_scripts/accelerate_a100.yaml   # d1's DeepSpeed ZeRO-2 config (paper: d1 code, 8 H100)
OFFICIAL_GPUS=8                                  # App. C.2: 8 x H100
MU=1                                             # USER 2026-10-08: L = 1 gradient step per rollout round
ROUNDS=900                                       # USER 2026-10-08: 900 steps
EVAL_CONFIG=eval_instruct_sudoku.yaml
EVAL_TAG=sudoku
ACT_CKPT=                                           # D9: probe verdict
OFFICIAL_ARGS=(
  --config diffu-grpo/slurm_scripts/train.yaml   # d1 defaults for unprinted knobs (LR schedule, LoRA dropout/targets, sampler names)
  --dataset sudoku
  --num_iterations 1                             # USER 2026-10-08 (L = 1)
  --learning_rate 3e-6                           # App. C.2
  --weight_decay 0.1 --adam_beta1 0.9 --adam_beta2 0.99 --max_grad_norm 0.2   # App. C.2
  --lora_r 128 --lora_alpha 64                   # App. C.2
  --per_device_train_batch_size 1                # USER 2026-10-08: one training state per GPU micro-batch ...
  --dam_K 12                                     # ... with K = 12 continuations = the paper's "batch size of 12 per GPU"
  --gradient_accumulation_steps 2                # App. C.2
  --num_generations 2                            # nominal (TRL divisibility check only; DAM's sampler gives each rank its own prompt)
  --generation_batch_size 1
  --max_completion_length 256 --block_length 32 --diffusion_steps 128   # D6: trained at 256; d1 decoding (App. C.2)
  --temperature 0.3                              # D9 DEFAULT: rollout temperature = d1's (Sudoku 0.3, d1 sudoku_base.sbatch)
  --dam_cont_temperature 1.0                     # D9 DEFAULT: continuations sample the model itself
  --dam_cont_order random                        # USER 2026-10-09: uniformly random positions inside d1's blocks (Eq. 41 exact)
  --dam_use_all_k true                           # USER 2026-10-09: all K first jumps per state (one X_t forward)
  --beta 0.0                                     # no extra KL term (Eq. 11)
  --sync_ref_model false                         # the base is fixed; inert with PEFT anyway
)
REPRO_ARGS=(
  --load_in_4bit false                           # informational: 4-bit is hard-coded in d1's entry and removed (D2)
  --seed 333                                     # user decision (d1 yaml: 42)
  --max_steps $((ROUNDS * MU))                   # 900 optimizer steps = 900 rounds (paper: 3000-4000 gradient steps, D5/D18)
  --save_steps $((25 * MU))                      # every 25 rounds
  --save_total_limit 100
  --max_prompt_length 1069                       # longest PACT sudoku prompt (d1 default 200 would left-truncate)
)
