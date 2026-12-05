"""Offline checks for Debate + fix (debate_fix.py), reusing the scripted debate transport."""
from dataclasses import replace

from agentir.multagent_experiment import debate_fix
from test_debate import DebateTransport, agent_case  # noqa: F401
from test_live import ScriptedAnswerer


def run_fix(case, path, statuses, n_states=2):
    qwen = DebateTransport(filter_statuses=statuses)
    answerer = ScriptedAnswerer(qwen)
    options = {**case, "settings": replace(case["settings"], max_calls_per_round=14)}
    state = debate_fix.generate_debate_fix_dialogue(**options, questioner=qwen, answerer=answerer,
                                                    checkpoint_path=path, n_states=n_states)
    return state, qwen, answerer


def test_unsupported_coordinator_question_is_asked(agent_case, tmp_path):
    state, _, answerer = run_fix(agent_case, tmp_path / "a.json", ["unsupported"])
    audit = state["states"][1]["audit"]
    assert len(audit["coordinator_attempts"]) == 1 and audit["coordinator_attempts"][0]["accepted"]
    assert audit["selected_by"] == "coordinator" and answerer.model.calls == 1
    assert state["states"][1]["question"] == audit["coordinator_attempts"][0]["proposal"]["question"]


def test_ambiguous_everywhere_uses_last_resort(agent_case, tmp_path):
    state, _, answerer = run_fix(agent_case, tmp_path / "b.json", ["ambiguous", "ambiguous", "ambiguous"])
    current = state["states"][1]
    assert current["audit"]["selected_by"] == "last_resort" and not current["no_question"]
    assert current["question"] == current["audit"]["coordinator_attempts"][0]["proposal"]["question"]
    assert answerer.model.calls == 1


def test_hard_rejections_still_skip(agent_case, tmp_path):
    state, _, answerer = run_fix(agent_case, tmp_path / "c.json", ["already_known"] * 3)
    current = state["states"][1]
    assert current["no_question"] and current["skip_reason"] == "no_valid_debate_question"
    assert answerer.model.calls == 0


def test_rejected_question_is_not_blocked_next_round(agent_case, tmp_path):
    state, _, _ = run_fix(agent_case, tmp_path / "d.json", ["already_known"] * 3 + ["unknown"] * 3, n_states=3)
    second = state["states"][2]["audit"]
    assert all(a["filter"]["status"] != "previously_rejected" for a in second["attempts"])
    assert not state["states"][2]["no_question"]
