#!/usr/bin/env python3
"""Prepare and run the bounded question-headroom and candidate-verification study.

Run as the live-project owner. Models and inputs are offline. A prepared source
snapshot is immutable; the eight-hour allowance starts when execution begins.
The VM stays on after completion. No cloud settings or packages are changed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

WORKERS = ("question_headroom.py", "candidate_verification.py")


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".writing")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def snapshot(root, output, payload):
    workspace = output / "workspace"
    workspace.mkdir()
    for name in ("src", "assets", "third_party", "tests"):
        if (root / name).is_dir():
            shutil.copytree(root / name, workspace / name,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))
    for name in ("run_evaluation.py", "experiment.json", "pyproject.toml"):
        shutil.copy2(root / name, workspace / name)
    (workspace / "data").symlink_to((root / "data").resolve(), target_is_directory=True)
    scripts = workspace / "scripts/gcp"
    scripts.mkdir(parents=True)
    for name in WORKERS:
        shutil.copy2(payload / name, scripts / name)
    shutil.copy2(__file__, output / "orchestrator_snapshot.py")
    hashes = {str(p.relative_to(workspace)): sha(p) for p in workspace.rglob("*")
              if p.is_file() and "data" not in p.relative_to(workspace).parts}
    write_json(output / "source_hashes.json", hashes)
    return workspace


def verify_snapshot(output):
    workspace = output / "workspace"
    hashes = json.loads((output / "source_hashes.json").read_text())
    for name, expected in hashes.items():
        if sha(workspace / name) != expected:
            raise ValueError("Prepared source changed: " + name)
    if sha(output / "orchestrator_snapshot.py") != sha(__file__):
        raise ValueError("Orchestrator changed after preparation")
    return workspace


def input_hashes(source):
    return {str(p.relative_to(source)): sha(p) for p in sorted(
        (source / "workspace/runs/live_upstream").glob("*/dialogues/*.json"))}


def run_child(argv, cwd, env, log_path, deadline):
    if time.monotonic() >= deadline:
        return "deadline", None
    with Path(log_path).open("wb") as log:
        child = subprocess.Popen(argv, cwd=cwd, env=env, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return "finished", child.wait(timeout=max(.01, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            outcome = "deadline"
        except BaseException:
            os.killpg(child.pid, signal.SIGINT)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            raise
        os.killpg(child.pid, signal.SIGINT)
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        return outcome, child.returncode


def command(workspace, source, output, name, cases, *, preflight=False):
    argv = [sys.executable, "-u", str(workspace / "scripts/gcp" / (name + ".py")),
            "--root", str(workspace), "--input-run", str(source),
            "--output", str(output), "--max-cases", str(cases)]
    if name == "question_headroom":
        argv += ["--max-questions", "4"]
    else:
        argv += ["--depth", "50", "--observe", "20"]
    if preflight:
        argv.append("--preflight-only")
    return argv


def collect_reports(output):
    reports = {}
    for name in ("question_headroom", "candidate_verification"):
        folder = output / "results" / name
        available = {}
        for path in sorted(folder.glob("*.json")):
            if path.name in ("report.json", "summary.json", "status.json"):
                available[path.name] = {"path": str(path), "sha256": sha(path),
                                        "value": json.loads(path.read_text())}
        reports[name] = available
    write_json(output / "reports_index.json", reports)


def main():
    signal.signal(signal.SIGINT, signal.default_int_handler)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--input-run", type=Path)
    parser.add_argument("--payload", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--hours", type=float, default=8)
    parser.add_argument("--max-cases", type=int, default=20)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if not 0 < args.hours <= 8 or not 1 <= args.max_cases <= 20:
        parser.error("At most eight hours and twenty cases per diagnostic")
    root = args.root.resolve()
    lock_base = root / "runs/overnight"
    lock_base.mkdir(parents=True, exist_ok=True)
    lock = (lock_base / "overnight.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another overnight job owns the GPU lock")
    busy = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, check=True).stdout.strip()
    if busy:
        raise SystemExit("GPU has existing compute processes; no job launched: " + busy)
    if args.run_dir:
        output = args.run_dir.resolve()
        manifest = json.loads((output / "status.json").read_text())
        if manifest["status"] != "ready":
            raise SystemExit("Only a prepared ready study may be started")
        if manifest["source_root"] != str(root):
            raise ValueError("Root differs from prepared study")
        workspace = verify_snapshot(output)
        source = Path(manifest["input_run"])
        if input_hashes(source) != manifest["input_sha256"]:
            raise ValueError("Saved input dialogues changed after preparation")
    else:
        if not args.input_run:
            parser.error("--input-run required for a new prepared study")
        source = args.input_run.resolve()
        if not (source / "workspace/runs/live_upstream").is_dir():
            raise SystemExit("Input run has no saved live dialogues")
        base = root / "runs/diagnostics"
        base.mkdir(parents=True, exist_ok=True)
        output = base / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output.mkdir()
        workspace = snapshot(root, output, args.payload.resolve())
        manifest = {"prepared": stamp(), "source_root": str(root), "input_run": str(source),
                    "workspace": str(workspace), "hours": args.hours, "max_cases": args.max_cases,
                    "status": "preflight", "stages": [],
                    "question_limit": 4, "candidate_depth": 50, "observed_candidates": 20,
                    "input_sha256": input_hashes(source),
                    "interpretation": "Development diagnostics on saved conversations; offline oracle is not an online method.",
                    "orchestrator_sha256": sha(__file__)}
    status_path = output / "status.json"
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONUNBUFFERED="1", PYTHONPATH=str(workspace / "src"))
    write_json(status_path, manifest)
    print("RUN_DIR=" + str(output), flush=True)

    def stage(label, name, preflight, deadline):
        destination = output / ("preflight" if preflight else "results") / name
        argv = command(workspace, source, destination, name, manifest["max_cases"], preflight=preflight)
        entry = {"label": label, "started": stamp(), "command": argv,
                 "log": str(output / (label + ".log"))}
        manifest["stages"].append(entry)
        write_json(status_path, manifest)
        print(stamp() + " START " + label, flush=True)
        outcome, code = run_child(argv, workspace, env, entry["log"], deadline)
        entry.update(finished=stamp(), outcome=outcome, exit_code=code)
        write_json(status_path, manifest)
        print(stamp() + " END " + label + " " + str(code), flush=True)
        return outcome == "finished" and code == 0

    if not args.run_dir:
        for label, argv in (("environment", [sys.executable, "-c", "import importlib.metadata as m; print('\\n'.join(sorted(d.metadata.get('Name','unknown')+'=='+d.version for d in m.distributions())))"]),
                            ("gpu", ["nvidia-smi"])):
            (output / (label + ".txt")).write_text(subprocess.run(argv, check=True, capture_output=True, text=True).stdout)
        gates = {}
        for name in ("question_headroom", "candidate_verification"):
            gates[name] = stage("preflight_" + name, name, True, time.monotonic() + 900)
        manifest["preflight_gates"] = gates
        manifest["status"] = "ready" if all(gates.values()) else "preflight_failed"
        write_json(status_path, manifest)
        if manifest["status"] != "ready":
            print("Preflight failed; no inference workload launched. " + str(status_path), flush=True)
            return 1
    if args.prepare_only:
        print("READY=" + str(status_path), flush=True)
        return 0
    manifest.update(status="running", started=stamp(), pid=os.getpid())
    write_json(status_path, manifest)
    start = time.monotonic()
    deadline = start + manifest["hours"] * 3600
    # The independent second experiment keeps at least half the allowance.
    headroom_deadline = min(deadline - 300, start + manifest["hours"] * 1800)
    outcomes = []
    try:
        outcomes.append(stage("question_headroom", "question_headroom", False, headroom_deadline))
        outcomes.append(stage("candidate_verification", "candidate_verification", False, deadline - 60))
        manifest["status"] = "complete" if all(outcomes) else "partial_or_failed"
    except BaseException as error:
        manifest.update(status="interrupted", error=repr(error))
        raise
    finally:
        manifest["finished"] = stamp()
        try:
            collect_reports(output)
        finally:
            write_json(status_path, manifest)
        print(manifest["status"] + ": " + str(status_path), flush=True)
    return 0 if manifest["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
