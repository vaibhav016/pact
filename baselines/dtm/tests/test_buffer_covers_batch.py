"""CPU regression test for D-BUFCHECK (resumable.check_buffer_covers_batch), after GPU resume test 64187199 died on every
rank with "batch size must be positive": its overrides shrank the buffer to 8 prompts x 6 completions = 48 sequences while
one GSM8K optimizer step draws 12 x 8 = 96 without replacement, so micro-steps 5..8 got an empty batch. Cases:
  old-test   gsm8k + the 64187199 overrides                                  -> guard raises
  real       every task's real config (+ its configs/<task>.sh overrides)    -> guard passes
  rt         every task's config + the TEST_OVR array of resume_test_dtm.sbatch (parsed from the script)   -> passes
  probe      every task's config + probe_smoke_dtm.sbatch's buffer size Pb (same formula as the script)    -> passes

  venv_dtm:  python test_buffer_covers_batch.py
"""
import os
import re
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DTM = os.path.dirname(HERE)
B = os.path.dirname(DTM)
REPRO = os.path.join(DTM, "repro")
sys.path.insert(0, REPRO)

from hydra import compose, initialize_config_dir  # noqa: E402

from dtm.resumable import check_buffer_covers_batch  # noqa: E402

OLD_TEST = ["tm.steps_per_h=20", "tm.buffer_refresh_steps=10", "tm.num_buffer_prompts=8", "tm.num_buffer_refresh=2"]


def task_cfg(task):
    out = subprocess.run(["bash", "-c", f'source "{DTM}/configs/{task}.sh" >/dev/null && echo "$CONFIG_NAME" && '
                          'printf "%s\\n" "${HYDRA_OVERRIDES[@]}"'], capture_output=True, text=True, check=True)
    lines = out.stdout.split("\n")
    return lines[0], [x for x in lines[1:] if x]


def rt_overrides():
    # TEST_OVR of the research GPU resume test (resume_test_dtm.sbatch, not shipped), copied verbatim
    return ['tm.steps_per_h=20', 'tm.buffer_refresh_steps=10', 'tm.num_buffer_prompts=8', 'tm.num_buffer_refresh=2',
            'tm.grad_accum_steps=2', 'ckpt_freq=10', 'metrics_log_every=1']


def tm(cfg_name, ovr):
    with initialize_config_dir(config_dir=os.path.join(REPRO, "configs"), version_base=None):
        return compose(config_name=cfg_name, overrides=ovr).tm


def raises(t):
    try:
        check_buffer_covers_batch(t)
        return False
    except ValueError as e:
        print(f"    raised: {e}")
        return True


ok = True
name, ovr = task_cfg("gsm8k")
r = raises(tm(name, ovr + OLD_TEST))
print(f"[bufcheck] old-test gsm8k overrides (64187199) -> raises={r} (expect True)")
ok &= r
RT = rt_overrides()
print(f"[bufcheck] resume_test_dtm.sbatch TEST_OVR: {RT}")
for task in ("gsm8k", "math", "countdown", "sudoku"):
    name, ovr = task_cfg(task)
    real = tm(name, ovr)
    need = max(real.num_batch_prompts * real.grad_accum_steps, real.buffer_chunk_size)
    pb = min(-(-need // real.num_completions_per_prompt), real.num_buffer_prompts)   # probe_smoke_dtm.sbatch:49-50
    for tag, extra in (("real", []), ("rt", RT), ("probe", [f"tm.num_buffer_prompts={pb}"])):
        t = tm(name, ovr + extra)
        r = raises(t)
        print(f"[bufcheck] {task:9s} {tag:5s} buffer {t.num_buffer_prompts}x{t.num_completions_per_prompt}="
              f"{t.num_buffer_prompts * t.num_completions_per_prompt} vs step {t.num_batch_prompts}x{t.grad_accum_steps}="
              f"{t.num_batch_prompts * t.grad_accum_steps} -> raises={r} (expect False)")
        ok &= not r
print("[bufcheck] RESULT", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
