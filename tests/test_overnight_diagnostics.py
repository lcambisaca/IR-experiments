"""Operational guards for the bounded GPU study, without models or a GPU."""
import importlib.util
import os
from pathlib import Path
import sys
import time

import pytest

SPEC = importlib.util.spec_from_file_location(
    "overnight_diagnostics", Path(__file__).parents[1] / "scripts/gcp/overnight_diagnostics.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_snapshot_copies_workers_but_not_historical_outputs_and_detects_changes(tmp_path):
    root, output, payload = (tmp_path / name for name in ("project", "run", "payload"))
    for folder in (root, output, payload, root / "data", root / "src", root / "runs"):
        folder.mkdir(parents=True, exist_ok=True)
    (root / "src/module.py").write_text("immutable source")
    (root / "runs/old.json").write_text("historical data")
    for name in ("run_evaluation.py", "experiment.json", "pyproject.toml"):
        (root / name).write_text(name)
    for name in runner.WORKERS:
        (payload / name).write_text("worker " + name)
    workspace = runner.snapshot(root, output, payload)
    assert (workspace / "data").is_symlink()
    assert (workspace / "data").resolve() == root / "data"
    assert not (workspace / "runs").exists()
    assert (workspace / "scripts/gcp/question_headroom.py").read_text() == "worker question_headroom.py"
    assert runner.verify_snapshot(output) == workspace
    (workspace / "scripts/gcp/question_headroom.py").write_text("modified")
    with pytest.raises(ValueError, match="Prepared source changed"):
        runner.verify_snapshot(output)


def test_expired_budget_does_not_start_child(tmp_path):
    marker = tmp_path / "should_not_exist"
    outcome, code = runner.run_child(
        [sys.executable, "-c", f"open({str(marker)!r},'w').write('bad')"],
        tmp_path, dict(os.environ), tmp_path / "child.log", time.monotonic() - 1)
    assert (outcome, code) == ("deadline", None)
    assert not marker.exists()


def test_deadline_interrupts_a_running_child_and_keeps_log(tmp_path):
    began = time.monotonic()
    outcome, code = runner.run_child(
        [sys.executable, "-u", "-c", "import time; print('checkpoint ready',flush=True); time.sleep(20)"],
        tmp_path, dict(os.environ), tmp_path / "child.log", began + .4)
    assert outcome == "deadline" and code != 0
    assert time.monotonic() - began < 5
    assert "checkpoint ready" in (tmp_path / "child.log").read_text()
