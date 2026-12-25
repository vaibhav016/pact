"""Tests for agrpo/ckpt_callbacks.py DeadlineCheckpoint (chunked-Slurm save+stop logic). CPU only."""
import os, sys, time, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pact"))
import ckpt_callbacks as C


def test_deadline_should_stop_decision():
    now = 1000.0
    # plenty of time: 60 min left, steps of 480 s, save 180, margin 120 -> continue
    stop, est, rem = C.deadline_should_stop(now, now + 3600, [470, 480, 475], 180, 120)
    assert not stop and abs(est - 1.1 * 480) < 1e-6 and rem == 3600
    # 12 min left: 528 + 180 + 120 = 828 > 720 -> stop
    stop, _, _ = C.deadline_should_stop(now, now + 720, [470, 480, 475], 180, 120)
    assert stop
    # exactly enough (829 s left) -> continue; one second less -> stop
    assert not C.deadline_should_stop(now, now + 829, [480], 180, 120)[0]
    assert C.deadline_should_stop(now, now + 827, [480], 180, 120)[0]
    # no deadline / no step history -> never stop
    assert not C.deadline_should_stop(now, None, [480], 180, 120)[0]
    assert not C.deadline_should_stop(now, now + 10, [], 180, 120)[0]
    # only the last 3 step times matter
    assert not C.deadline_should_stop(now, now + 900, [5000, 480, 480, 480], 180, 120)[0]


class _Ctl:
    should_save = False
    should_training_stop = False


class _State:
    is_world_process_zero = True
    global_step = 7


def test_callback_sets_save_and_stop_flags_only_when_needed():
    cb = C.DeadlineCheckpoint(margin_s=10, default_save_s=5, deadline=time.time() + 10_000)
    ctl, st = _Ctl(), _State()
    cb.on_step_begin(None, st, ctl); time.sleep(0.01); cb.on_step_end(None, st, ctl)
    assert not ctl.should_save and not ctl.should_training_stop and len(cb.step_times) == 1
    # deadline in 12 s: next step ~0.011 s + save 5 + margin 10 = 15 > 12 -> save + stop
    cb.deadline = time.time() + 12
    cb.on_step_begin(None, st, ctl); time.sleep(0.01); cb.on_step_end(None, st, ctl)
    assert ctl.should_save and ctl.should_training_stop
    # on_save updates the assumed save time from the measured duration (>= default)
    cb.on_save(None, st, ctl)
    assert cb.save_s >= 5


def test_callback_disabled_without_deadline(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False); monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    cb = C.DeadlineCheckpoint()
    assert cb.deadline is None
    ctl, st = _Ctl(), _State()
    for _ in range(3):
        cb.on_step_begin(None, st, ctl); cb.on_step_end(None, st, ctl)
    assert not ctl.should_save and not ctl.should_training_stop


def test_slurm_deadline_from_env(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_END_TIME", "1234567890")
    assert C.slurm_deadline_epoch() == 1234567890.0
