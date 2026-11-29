"""Operational and attrition checks for the paired GPU queue; no GPU/models."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import pytest

SPEC = importlib.util.spec_from_file_location(
    "overnight_matched_proposers", Path(__file__).parents[1] / "scripts/gcp/overnight_matched_proposers.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def arm(status="complete", ranks=None, answers=None):
    ranks = ranks if ranks is not None else [20] * 11
    answers = answers if answers is not None else list(range(len(ranks)))
    return {"status": status, "states": [{"round": i, "target_rank": rank, "answered_questions": n}
                                            for i, (rank, n) in enumerate(zip(ranks, answers))],
            "runtime": {"new_calls": 3, "new_generation_seconds": 1.25}}


def test_algorithm_failure_retains_earlier_success_and_failure_is_not_censored():
    failed_with_hit = runner.arm_endpoints(arm("failed", [20, 5], [0, 1]))
    assert failed_with_hit["capped_first_hit_questions"] == 1
    assert failed_with_hit["ever_hit10_pp"] == 100
    assert failed_with_hit["final_recall10_pp"] == 0
    assert runner.arm_endpoints(arm("failed", [20]))["capped_first_hit_questions"] == 11


def test_first_hit_uses_actual_questions_and_completed_state_count_is_checked():
    rows = arm(ranks=[20, 20, 5] + [5] * 8, answers=[0, 0, 1] + [1] * 8)
    assert runner.arm_endpoints(rows)["capped_first_hit_questions"] == 1
    with pytest.raises(ValueError, match="all requested states"):
        runner.arm_endpoints(arm("complete", [20, 4]))


def test_collect_includes_failed_algorithms_but_censors_interrupted_blocks(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "BOOTSTRAP_SAMPLES", 20)
    targets = [{"target": "a", "stratum": "initially_hard"},
               {"target": "b", "stratum": "initially_hard"}]
    for index in (0, 1):
        for name in runner.ARMS:
            value = arm()
            if index == 0 and name == runner.ARMS[1]:
                value = arm("failed", [20, 30])
            if index == 1 and name == runner.ARMS[2]:
                value = arm("interrupted", [20, 30])
            runner.write_json(tmp_path / "outputs/blocks" / f"{index:03d}" / "arms" / (name + ".json"), value)
    # An excellent smoke result must not enter the main headline or cost.
    runner.write_json(tmp_path / "outputs/smoke/arms/generalist_shared.json", arm(ranks=[1] * 11))
    report = runner.collect_reports(tmp_path, targets)
    assert report["n_algorithm_finished_blocks"] == 1
    assert report["n_algorithm_failed_blocks"] == 1
    assert report["n_censored_blocks"] == 1
    assert report["primary_intention_to_treat"]["n_targets"] == 1
    assert report["execution_complete_sensitivity"]["n_targets"] == 0
    assert report["all_attempted_main_arm_runtime"][runner.ARMS[0]]["new_calls"] == 6


def test_collect_refuses_initial_display_rank_mismatch(tmp_path):
    for name in runner.ARMS:
        runner.write_json(tmp_path / "outputs/blocks/000/arms" / (name + ".json"),
                          arm(ranks=([30] + [20] * 10) if name == runner.ARMS[0] else None))
    with pytest.raises(ValueError, match="Initial displayed ranks differ"):
        runner.collect_reports(tmp_path, [{"target": "a", "stratum": "initially_hard"}])


def test_actual_initial_stratum_is_logged_without_reseating_cohort(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "BOOTSTRAP_SAMPLES", 10)
    for name in runner.ARMS:
        runner.write_json(tmp_path / "outputs/blocks/000/arms" / (name + ".json"), arm(ranks=[1] * 11))
    report = runner.collect_reports(tmp_path, [{"target": "a", "stratum": "initially_hard"}])
    assert report["historical_actual_stratum_mismatches"] == 1
    assert report["historical_strata"]["initially_hard"]["n_targets"] == 1
    assert report["actual_initial_strata"]["initially_easy"]["n_targets"] == 1
    assert report["actual_initial_strata"]["initially_hard"]["n_targets"] == 0


def test_paired_intervals_keep_target_pairing_and_difference_sign(monkeypatch):
    monkeypatch.setattr(runner, "BOOTSTRAP_SAMPLES", 30)
    blocks = [{"target": "a", "arms": {
        runner.ARMS[0]: arm(ranks=[20, 5] + [5] * 9),
        runner.ARMS[1]: arm(ranks=[20, 20, 5] + [5] * 8),
        runner.ARMS[2]: arm(ranks=[20] * 11)}}]
    result = runner.summarize_blocks(blocks)
    delta = result["paired_differences"][runner.ARMS[1] + " minus " + runner.ARMS[0]]
    assert delta["capped_first_hit_questions"] == {"difference": 1, "ci95": [1, 1]}


def test_snapshot_installs_only_isolated_sources_and_detects_changes(tmp_path, monkeypatch):
    root, output, payload = (tmp_path / name for name in ("project", "run", "payload"))
    for directory in (root / "src/agentir", root / "data", root / "runs", output, payload / "leo"):
        directory.mkdir(parents=True, exist_ok=True)
    for name in ("run_evaluation.py", "experiment.json", "pyproject.toml"):
        (root / name).write_text(name)
    (root / "src/agentir/multi_agent.py").write_text("original remains")
    (root / "runs/history.json").write_text("history")
    for name in runner.PAYLOAD_FILES:
        (payload / name).write_text("payload " + name)
    files = {name: runner.sha(payload / name) for name in runner.PAYLOAD_FILES}
    monkeypatch.setattr(runner, "LEO_HASHES", {name: files[name] for name in runner.LEO_HASHES})
    runner.write_json(payload / "payload_manifest.json", {"leo_commit": runner.LEO_COMMIT, "files": files})
    workspace = runner.snapshot(root, output, payload)
    assert (root / "src/agentir/multi_agent.py").read_text() == "original remains"
    assert (workspace / "src/agentir/multi_agent.py").read_text() == "payload leo/multi_agent.py"
    assert not (workspace / "runs").exists()
    assert runner.verify_snapshot(output) == workspace
    (workspace / "scripts/gcp/matched_proposer.py").write_text("changed")
    with pytest.raises(ValueError, match="Prepared source changed"):
        runner.verify_snapshot(output)


def test_payload_rejects_unreviewed_leo_even_with_self_consistent_manifest(tmp_path):
    (tmp_path / "leo").mkdir()
    for name in runner.PAYLOAD_FILES:
        (tmp_path / name).write_text("unreviewed")
    files = {name: runner.sha(tmp_path / name) for name in runner.PAYLOAD_FILES}
    runner.write_json(tmp_path / "payload_manifest.json", {"leo_commit": runner.LEO_COMMIT, "files": files})
    with pytest.raises(ValueError, match="Leo source differs"):
        runner.validate_payload(tmp_path)


def test_deadline_never_launches_late_work_and_interrupts_running_child(tmp_path):
    marker = tmp_path / "late"
    outcome, code = runner.run_child([sys.executable, "-c", f"open({str(marker)!r},'w').write('bad')"],
                                     tmp_path, dict(os.environ), tmp_path / "late.log", time.monotonic() - 1)
    assert (outcome, code) == ("deadline", None) and not marker.exists()
    began = time.monotonic()
    outcome, code = runner.run_child([sys.executable, "-u", "-c",
                                     "import time; print('checkpoint ready',flush=True); time.sleep(20)"],
                                     tmp_path, dict(os.environ), tmp_path / "active.log", began + .4)
    assert outcome == "deadline" and code != 0
    assert time.monotonic() - began < 5
    assert "checkpoint ready" in (tmp_path / "active.log").read_text()
