"""Metric and alignment checks for the model-free saved live-run analysis."""
import importlib.util
import math
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "analyze_saved_live", Path(__file__).resolve().parents[1] / "scripts/analyze_saved_live.py")
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def test_first_hit_counts_questions_and_caps_failures():
    assert analysis.first_hit([3, 20, 100]) == 0
    assert analysis.first_hit([30, 12, 9]) == 2
    assert analysis.first_hit([30, 12, 11]) == 3
    assert analysis.first_hit([11] * 11) == 11


def test_bri_remembers_earlier_success_and_integrates_endpoints():
    assert analysis.bri([1, 100, 100]) == 0
    assert analysis.bri([100, 10, 1]) == pytest.approx(math.log(10))
    assert analysis.bri([100, 100, 100]) == pytest.approx(math.log(100))


def test_retention_and_hard_recovery_have_distinct_denominators():
    table = {"easy_retained": [1, 20, 10], "easy_lost": [5, 2, 11],
             "hard_ever": [20, 9, 12], "hard_final": [30, 15, 8], "hard_failed": [100, 11, 11]}
    summary = analysis.summarize(table)
    assert summary["initial_successes"] == 2
    assert summary["initial_successes_lost_final"] == 1
    assert summary["initial_success_retention_fraction"] == 0.5
    assert summary["initially_hard"] == 3
    assert summary["hard_targets_ever_recovered"] == 2
    assert summary["hard_targets_recovered_final"] == 1
    assert summary["questions_to_first_hit@10_capped"] == pytest.approx(6 / 5)


def test_paired_bootstrap_preserves_zero_and_constant_differences():
    zero = analysis.paired_bootstrap([0, 0, 0], samples=100)
    assert zero == {"difference": 0, "ci95": [0, 0]}
    constant = analysis.paired_bootstrap([2, 2, 2], samples=100)
    assert constant == {"difference": 2, "ci95": [2, 2]}
    assert analysis.paired_bootstrap([-1, 0, 1], samples=100) == analysis.paired_bootstrap([-1, 0, 1], samples=100)


def write_ranks(tmp_path, text):
    path = tmp_path / "ranks.csv"
    path.write_text("target,method,round_0,round_1\n" + text)
    return path


def test_common_cohort_reports_exclusions_and_checks_initial_ranks(tmp_path):
    path = write_ranks(tmp_path, "a,left,20,3\nb,left,30,4\na,right,20,12\n")
    tables, excluded = analysis.read_ranks(path, ("left", "right"))
    assert tables == {"left": {"a": [20, 3]}, "right": {"a": [20, 12]}}
    assert excluded == {"left": ["b"], "right": []}
    path = write_ranks(tmp_path, "a,left,20,3\na,right,21,12\n")
    with pytest.raises(ValueError, match="different initial ranks"):
        analysis.read_ranks(path, ("left", "right"))


def test_duplicate_and_nonpositive_ranks_are_rejected(tmp_path):
    path = write_ranks(tmp_path, "a,left,20,3\na,left,20,3\na,right,20,12\n")
    with pytest.raises(ValueError, match="duplicate"):
        analysis.read_ranks(path, ("left", "right"))
    path = write_ranks(tmp_path, "a,left,20,0\na,right,20,12\n")
    with pytest.raises(ValueError, match="positive"):
        analysis.read_ranks(path, ("left", "right"))


def test_long_answer_and_repeat_flags_are_not_semantic_error_labels():
    table = {"a": [20, 10, 11]}
    conversations = {"a": {"caption": "a room", "states": [
        {"round": 0, "query": "a room"},
        {"round": 1, "query": "a red room", "question": "What colour?", "answer": "the walls and the ceiling are bright red", "candidate_questions": ["What colour?", "WHAT colour!"]},
        {"round": 2, "query": "a red room", "question": "WHAT colour!", "answer": "red", "candidate_questions": ["What colour?"]}]}}
    diagnostics, rows = analysis.question_analysis("left", conversations, table)
    assert diagnostics["exact_normalized_repeat_count"] == 1
    assert diagnostics["long_answer_ge7_words_count"] == 1
    assert diagnostics["mean_distinct_normalized_proposed_questions"] == 1
    assert "not an error" in diagnostics["caution"]
    assert rows[0]["long_answer_ge7_words_heuristic"] is True
