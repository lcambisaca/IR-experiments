import importlib.util
import json
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location("question_headroom", Path(__file__).parents[1] / "scripts/gcp/question_headroom.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


def test_selected_control_is_included_under_cap_and_duplicates_removed():
    state = {"question": "Chosen?", "candidate_questions": ["Other?", " chosen? ", "Third?", "Fourth?", "Fifth?"]}
    assert worker.question_subset(state, 4) == ["Chosen?", "Other?", "Third?", "Fourth?"]


def test_prefix_cannot_include_current_or_future_answer():
    value = {"states": [{"query": "caption"}, {"question": "first?", "answer": "past"},
                        {"question": "second?", "answer": "current"},
                        {"question": "third?", "answer": "future"}]}
    assert worker.prefix_dialogue(value, 2) == ["caption", "first? past"]
    value["states"][2]["answer"] = "changed current"
    value["states"][3]["answer"] = "changed future"
    assert worker.prefix_dialogue(value, 2) == ["caption", "first? past"]


def test_mismatched_saved_prefix_is_rejected():
    value = {"states": [{"query": "caption"}, {"question": "q?", "answer": "a"}], "dialog": ["wrong"]}
    with pytest.raises(ValueError, match="prefix"):
        worker.prefix_dialogue(value, 1)


def test_original_rng_slot_is_required_for_fallback_parity():
    with pytest.raises(ValueError, match="trace"):
        worker.original_reconstruction_slot({})
    slot = {"case": "original", "round": 0, "ordinal": 7}
    state = {"llm_calls": [{"request": {"upstream_function": "reconstruct_dialog", "slot": slot}}]}
    assert worker.original_reconstruction_slot(state) == slot


def test_headroom_keeps_incomplete_cases_out_and_counts_new_hits():
    case = {"case_id": "one", "target": "image", "question_round": 3,
            "questions": ["chosen", "better"], "prefix_ever_top10": False}
    rows = {"one:0": {"rank_before": 30, "rank_after": 20, "question": "chosen"}}
    assert worker.summarize([case], rows)["completed_cases"] == 0
    rows["one:1"] = {"rank_before": 30, "rank_after": 5, "question": "better"}
    result = worker.summarize([case], rows)
    assert result["completed_cases"] == 1
    assert result["selected_new_hits10"] == 0
    assert result["oracle_new_hits10"] == 1
    assert result["mean_log_rank_headroom"] > 0


def test_failed_selected_replay_cannot_count_as_clean_oracle_case():
    case = {"case_id": "one", "target": "image", "question_round": 1,
            "questions": ["chosen"], "prefix_ever_top10": False}
    rows = {"one:0": {"rank_before": 30, "rank_after": 5, "question": "chosen",
                       "control_parity": {"answer": True, "query": False, "rank": True}}}
    summary = worker.summarize([case], rows)
    assert summary["n_complete"] == 0
    assert summary["n_branches"] == 1


def test_case_loading_ignores_smoke_and_random_and_preserves_original_round(tmp_path):
    folder = tmp_path / "workspace/runs/live_upstream"
    for selection, target, count, name in [("plugir_kl", "b", 11, "b"),
                                          ("plugir_kl", "a", 11, "a"),
                                          ("random", "c", 11, "random"),
                                          ("plugir_kl", "d", 3, "smoke")]:
        states = [{"round": 0, "query": "caption", "target_rank": 30}]
        states += [{"round": i, "query": "query", "question": "q" + str(i), "answer": "a" + str(i),
                    "llm_calls": [{"request": {"upstream_function": "reconstruct_dialog",
                                    "slot": {"case": target, "round": i - 1, "ordinal": 7}}}]}
                   for i in range(1, count)]
        value = {"status": "complete", "identity": {"target": target, "selection": selection}, "states": states}
        path = folder / name / "dialogues/result.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(value))
    cases = worker.load_cases(tmp_path)
    assert [(v["target"], v["question_round"]) for v in cases] == [("a", 1), ("b", 3)]
    assert cases[1]["prefix"] == ["caption", "q1 a1", "q2 a2"]
    assert cases[1]["slot"]["round"] == 2
