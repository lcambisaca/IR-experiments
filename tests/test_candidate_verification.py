"""Meaningful invariants for the GPU diagnostic without model loading."""
import importlib.util
import json
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location("candidate_verification", Path(__file__).parents[1] / "scripts/gcp/candidate_verification.py")
cv = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cv)


def case():
    return {"caption": "A bicycle.", "prefix": [
        {"round": 0, "query": "A bicycle."},
        {"round": 1, "question": "Are people visible?", "answer": "No people are visible."}]}


def test_prefix_excludes_future_information():
    value = case()
    value["future"] = "The bicycle is red."
    text = cv.canonical(cv.prefix_evidence(value))
    assert "red" not in text
    assert "No people" in text


def test_constraints_require_past_verbatim_answer_provenance():
    c = {"verification_question": "Is a person visible?", "expected": "no", "source_round": 1,
         "evidence": "No people"}
    assert cv.parse_constraints(json.dumps([c]), case())[0]["expected"] == "no"
    for invalid in ({**c, "source_round": 2}, {**c, "evidence": "red bicycle"}):
        with pytest.raises(ValueError):
            cv.parse_constraints(json.dumps([invalid]), case())


def test_unknown_does_not_mean_absence():
    assert cv.parse_observer("not sure") == "unknown"
    assert cv.parse_observer("UNKNOWN.") == "unknown"
    assert cv.parse_observer("NO") == "no"
    assert cv.parse_observer("Yes, probably") == "unknown"


def test_unknown_and_unobserved_leave_exact_original_order():
    order = [3, 1, 4, 0, 2]
    scores = [.1, .4, -.1, .5, .3]
    evidence = {"pool": order[:3], "judgments": {3: [0], 1: [0]}}
    assert cv.rerank_pool(order, scores, evidence) == order


def test_soft_checks_reorder_only_pool_preserving_tail_and_ties():
    order, scores = [0, 1, 2, 3, 4], [.5, .495, .49, .3, .1]
    evidence = {"pool": [0, 1, 2], "judgments": {0: [-1], 1: [1]}}
    result = cv.rerank_pool(order, scores, evidence)
    assert result == [1, 0, 2, 3, 4]
    assert sorted(result) == order


def test_observation_selection_is_bounded_label_free_and_spans_depth():
    picked = cv.choose_observed(list(range(50)), 20)
    assert len(picked) == len(set(picked)) == 20
    assert picked[:10] == list(range(10))
    assert picked[-1] == 49


def test_cache_identity_changes_with_photo_revision_and_prompt():
    base = {"image_sha256": "a", "revision": "r1", "prompt": "Is a person visible?"}
    assert cv.fingerprint(base) != cv.fingerprint({**base, "image_sha256": "b"})
    assert cv.fingerprint(base) != cv.fingerprint({**base, "revision": "r2"})
    assert cv.fingerprint(base) != cv.fingerprint({**base, "prompt": "Is a bicycle visible?"})


def test_select_distinct_targets_and_round_cycle_without_rank_selection(tmp_path):
    base = tmp_path / "workspace/runs/live_upstream/run/dialogues"
    base.mkdir(parents=True)
    for index, target in enumerate(("c", "a", "b")):
        states = [{"round": i, "query": "A bicycle.", "target_rank": (index + 1) * 3,
                   "question": "Are people visible?", "answer": "No."} for i in range(11)]
        (base / f"{index}.json").write_text(json.dumps({"status": "complete", "states": states,
                                                       "identity": {"target": target}}))
    values = cv.load_cases(tmp_path, 3)
    assert [(c["target"], c["round"]) for c in values] == [("a", 1), ("b", 3), ("c", 5)]
    assert all(len(c["prefix"]) == c["round"] + 1 for c in values)
