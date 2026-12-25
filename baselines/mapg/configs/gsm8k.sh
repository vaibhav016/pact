# MAPG (Haran71/mask-aware-policy-gradients @5a10e472) — gsm8k run definition (sourced by baselines/run_baseline.sh
# --model_path/--run_name/--output_dir are set by the launcher. REPRO_ARGS are the declared deviations (DEVIATIONS.md).
METHOD=mapg
TASK=gsm8k
STACK=d1                                        # Python stack: baselines/requirements-d1.txt (activate it before run_baseline.sh)
ENTRY=mapg_train.py                              # relative to repro/: runpy shim = official 'accelerate launch --module map.train'
ACCEL_CONFIG=map/configs/accelerate.yaml         # official (DeepSpeed ZeRO-2, bf16)
OFFICIAL_GPUS=8                                  # scripts/train_*.sh: NUM_PROCESSES default 8 (paper App. A: 8 H100)
MU=12                                            # num_iterations 12 (map/configs/*.yaml; paper App. A "mu = 12")
ROUNDS=900                                       # user decision: same 900 rollout rounds as PACT/AGRPO
EVAL_CONFIG=eval_instruct_gsm8k.yaml
EVAL_TAG=                                        # GSM8K chains ran untagged (submit_eval_baseline.sh)
ACT_CKPT=                                           # D9: probe verdict
OFFICIAL_ARGS=(
  --config map/configs/gsm8k.yaml
)
REPRO_ARGS=(
  --load_in_4bit false                          # D2-BF16 (official yaml: true; the patched entry refuses true)
  --seed 333                                    # D-SEED (official yaml: 42)
  --max_steps $((ROUNDS * MU))                  # D-BUDGET: 10800 optimizer steps = 900 rounds (official: num_train_epochs 10)
  --save_steps $((25 * MU))                     # D-BUDGET: every 25 rounds = 300 steps (official save_steps 100 is not round-aligned)
  --save_total_limit 1000                       # D-BUDGET: official 100 would rotate out early eval checkpoints (36 + one deadline checkpoint per chunk)
  --max_prompt_length 314                      # D-PROMPTLEN: longest PACT gsm8k prompt (official 200 would left-truncate)
  --warmup_steps 12                            # D-WARMUP: pins the official warmup (OPEN Q4): ceil(0.0001 x 10 epochs x 11209 steps/epoch) = 12
)
