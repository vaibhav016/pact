# wd1 — GSM8K run definition (sourced by baselines/run_baseline.sh).
# OFFICIAL_ARGS reproduce run/wll_NP_gsm8k.sh @1a2e254f
# (accelerate launch --config_file wd1/accelerate.yaml --num_processes 4 wd1/run_train.py --config wd1/train.yaml ...).
# Its --model_path/--run_name/--output_dir are replaced by the launcher; everything else is kept verbatim.
METHOD=wd1
TASK=gsm8k
STACK=d1                                        # Python stack: baselines/requirements-d1.txt (activate it before run_baseline.sh)
ENTRY=wd1/run_train.py
ACCEL_CONFIG=wd1/accelerate.yaml
OFFICIAL_GPUS=4                                  # --num_processes 4 (CUDA_VISIBLE_DEVICES=0,1,2,3)
MU=12                                            # NUM_ITER=12
ROUNDS=900
OFFICIAL_ARGS=(
  --config wd1/train.yaml
  --num_iterations 12
  --dataset gsm8k
  --trainer_type wll_d1_neg
  --wandb_project var-diff-v2
)
REPRO_ARGS=(
  --load_in_4bit false                          # informational: 4-bit is hard-coded in the entry script and removed there (D2)
  --warmup_steps 12                             # = official warmup: HF ceil(warmup_ratio 0.0001 x official total steps); 10 epochs x (7473*6*12/6/4 = 22419 batches // accum 2 = 11209) = 112090 steps x 0.0001 -> ceil = 12
  --seed 333                                    # official 42 (train.yaml)
  --max_steps $((ROUNDS * MU))                  # 10800 optimizer steps = 900 rounds (official: epochs 10, evaluated to 7500)
  --save_steps $((25 * MU))                     # every 25 rounds = 300 steps (official 500)
  --save_total_limit 100                        # keep every 25-round checkpoint (official 20)
  --max_prompt_length 314                       # official 200 would left-truncate PACT prompts
  --eval_strategy no                            # official in-training eval (d1 prompts/test split) removed, see D5
)
