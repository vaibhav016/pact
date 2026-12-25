"""Sudoku grading: a 4x4 grid is positional, so a short answer must NOT be left-padded.

Regression guard for the 2026-08-25 bug (notes/SUDOKU.md 5b): eval.py used `comp.zfill(16)[:16]`,
which pads on the LEFT, shifting every cell one slot right and scoring a nearly-correct answer at
chance. Greedy decoding at length 384 dropped a digit on 67 % of test items, costing PACT ~16 points.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pact"))
from eval import grade_completion

PUZZLE = "1002020100030310"        # 0 = empty cell
SOLUTION = "1432324141232314"


def _ex():
    return {"puzzle": PUZZLE, "answer": SOLUTION}


def test_exact_answer_scores_one():
    assert grade_completion(SOLUTION, _ex(), "sudoku_test") == 1.0


def test_short_answer_is_not_left_shifted():
    """The real failure: model writes 15 of 16 digits, first 11 cells correct.

    Left-padding would misalign every cell (~0.22); right-padding keeps the correct prefix aligned.
    """
    short = SOLUTION[:15]
    score = grade_completion(short, _ex(), "sudoku_test")
    left_padded = short.zfill(16)[:16]
    left_score = sum(
        1 for i in range(16) if PUZZLE[i] == "0" and SOLUTION[i] == left_padded[i]
    ) / sum(1 for i in range(16) if PUZZLE[i] == "0")
    assert score > left_score, f"short answer regressed to left-pad semantics ({score} <= {left_score})"
    assert score >= 0.85, f"a 15/16 correct-prefix answer should score high, got {score}"


def test_missing_cells_count_as_wrong_not_as_shift():
    """Truncating the last empty cell loses exactly that cell, nothing else."""
    empties = [i for i in range(16) if PUZZLE[i] == "0"]
    full = grade_completion(SOLUTION, _ex(), "sudoku_test")
    trunc = grade_completion(SOLUTION[:15], _ex(), "sudoku_test")
    lost = full - trunc
    assert lost <= 1.0 / len(empties) + 1e-9, f"truncation lost {lost}, more than the single dropped cell"


def test_wrong_answer_scores_low():
    assert grade_completion("4" * 16, _ex(), "sudoku_test") < 0.5


def test_overlong_answer_is_truncated_not_shifted():
    assert grade_completion(SOLUTION + "999", _ex(), "sudoku_test") == 1.0
