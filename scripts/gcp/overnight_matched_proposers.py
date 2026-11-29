#!/usr/bin/env python3
"""Run a source-pinned three-proposer study in complete paired target blocks.

Run as the live-project owner. All model inference and input preparation are
offline. The inference allowance includes the three-arm smoke check, starts
after preflight, and is capped at eight hours plus thirty seconds for a final
checkpoint. Neither the existing project source nor cloud settings are changed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time


ARMS = ("generalist_shared", "specialist_shared", "specialist_split")
TERMINAL = {"complete", "failed"}
LEO_COMMIT = "2608ecb2e370f3bdc9f323659ec55d17d59c2cee"
LEO_HASHES = {
    "leo/multi_agent.py": "32fc6fd21f1f0d3e3ae72c3f95e18bf30faacade6a68e3ddda907713d0fc17a9",
    "leo/agent_prompts.py": "eff007091053e1f61912ac61a02960fbb11f743a3ab1bbf7e00b170f8f3bc0ba",
}
PAYLOAD_FILES = ("matched_proposer.py", "matched_proposer_targets.json", *LEO_HASHES)
STATES = 11
BOOTSTRAP_SAMPLES = 5000


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".writing")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_payload(payload):
    """Accept only the named worker/cohort and exact reviewed Leo source files."""
    manifest = read_json(payload / "payload_manifest.json")
    if manifest.get("leo_commit") != LEO_COMMIT:
        raise ValueError("Payload must identify the reviewed Leo commit")
    files = manifest.get("files", {})
    for name in PAYLOAD_FILES:
        expected = files.get(name)
        if not isinstance(expected, str) or sha(payload / name) != expected:
            raise ValueError("Payload checksum mismatch: " + name)
        if name in LEO_HASHES and expected != LEO_HASHES[name]:
            raise ValueError("Leo source differs from reviewed commit: " + name)
    return manifest


def cohort(path):
    values = read_json(path)
    if not isinstance(values, list) or not 1 <= len(values) <= 60:
        raise ValueError("Expected one to sixty explicitly selected target records")
    targets = []
    for index, item in enumerate(values):
        if (not isinstance(item, dict) or item.get("index") != index
                or not isinstance(item.get("target"), str)
                or not isinstance(item.get("caption"), str) or not item["caption"].strip()
                or item.get("stratum") not in ("initially_hard", "initially_easy")):
            raise ValueError("Invalid target manifest entry at index " + str(index))
        targets.append(item["target"])
    if len(targets) != len(set(targets)):
        raise ValueError("Target manifest contains duplicate images")
    return values


def snapshot(root, output, payload):
    payload_manifest = validate_payload(payload)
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
    scripts.mkdir(parents=True, exist_ok=True)
    for name in ("matched_proposer.py", "matched_proposer_targets.json"):
        shutil.copy2(payload / name, scripts / name)
    for name in LEO_HASHES:
        shutil.copy2(payload / name, workspace / "src/agentir" / Path(name).name)
    shutil.copy2(__file__, output / "orchestrator_snapshot.py")
    write_json(output / "payload_manifest.json", payload_manifest)
    hashes = {str(p.relative_to(workspace)): sha(p) for p in workspace.rglob("*")
              if p.is_file() and "data" not in p.relative_to(workspace).parts}
    write_json(output / "source_hashes.json", hashes)
    return workspace


def verify_snapshot(output):
    workspace = output / "workspace"
    for name, expected in read_json(output / "source_hashes.json").items():
        if sha(workspace / name) != expected:
            raise ValueError("Prepared source changed: " + name)
    if sha(output / "orchestrator_snapshot.py") != sha(__file__):
        raise ValueError("Orchestrator changed after preparation")
    return workspace


def stop_child(child):
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        child.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()


def run_child(argv, cwd, env, log_path, deadline):
    if time.monotonic() >= deadline:
        return "deadline", None
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(log_path).open("wb") as log:
        child = subprocess.Popen(argv, cwd=cwd, env=env, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return "finished", child.wait(timeout=max(.01, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            stop_child(child)
            return "deadline", child.returncode
        except BaseException:
            stop_child(child)
            raise


def command(workspace, output, index, states=STATES, *, preflight=False):
    argv = [sys.executable, "-u", str(workspace / "scripts/gcp/matched_proposer.py"),
            "--root", str(workspace), "--output", str(output),
            "--targets", str(workspace / "scripts/gcp/matched_proposer_targets.json"),
            "--index", str(index), "--states", str(states)]
    if preflight:
        argv.append("--preflight-only")
    return argv


def arm_endpoints(arm, states_requested=STATES):
    """Failed algorithms retain earlier hits; no hit is capped at eleven questions."""
    rows = arm.get("states", [])
    previous_round, previous_answers = -1, -1
    for row in rows:
        rank, rnd = row.get("target_rank"), row.get("round")
        answers = row.get("answered_questions", rnd)
        if (type(rank) is not int or not 1 <= rank <= 50000
                or type(rnd) is not int or rnd != previous_round + 1
                or type(answers) is not int or answers < previous_answers or answers > rnd):
            raise ValueError("Invalid saved state sequence or displayed rank")
        previous_round, previous_answers = rnd, answers
    if arm.get("status") == "complete" and len(rows) != states_requested:
        raise ValueError("Completed arm does not have all requested states")
    hits = [row for row in rows if row["target_rank"] <= 10]
    first = min((row.get("answered_questions", row["round"]) for row in hits), default=11)
    complete = arm.get("status") == "complete"
    result = {"capped_first_hit_questions": first,
              "ever_hit10_pp": 100 * bool(hits),
              "final_recall10_pp": 100 * bool(complete and rows and rows[-1]["target_rank"] <= 10),
              "algorithm_failure_pp": 100 * (arm.get("status") == "failed")}
    for turn in (1, 3, 5, 10):
        result["success_by_question_" + str(turn) + "_pp"] = 100 * any(
            row.get("answered_questions", row["round"]) <= turn for row in hits)
    return result


def quantile(values, probability):
    ordered = sorted(values)
    location = (len(ordered) - 1) * probability
    lo, hi = math.floor(location), math.ceil(location)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (location - lo)


def summarize_blocks(blocks):
    """Paired target bootstrap; every finished algorithm, including failures, stays in."""
    if not blocks:
        return {"n_targets": 0, "summary": {}, "paired_differences": {}}
    outcomes = {arm: [arm_endpoints(block["arms"][arm]) for block in blocks] for arm in ARMS}
    keys = list(outcomes[ARMS[0]][0])
    summary = {arm: {key: sum(v[key] for v in values) / len(values) for key in keys}
               for arm, values in outcomes.items()}
    rng = random.Random(42)
    draws = [[rng.randrange(len(blocks)) for _ in blocks] for _ in range(BOOTSTRAP_SAMPLES)]
    differences = {}
    for left, right in ((ARMS[1], ARMS[0]), (ARMS[2], ARMS[0]), (ARMS[2], ARMS[1])):
        row = {}
        for key in keys:
            delta = [a[key] - b[key] for a, b in zip(outcomes[left], outcomes[right])]
            boot = [sum(delta[index] for index in draw) / len(draw) for draw in draws]
            row[key] = {"difference": sum(delta) / len(delta),
                        "ci95": [quantile(boot, .025), quantile(boot, .975)]}
        differences[left + " minus " + right] = row
    return {"n_targets": len(blocks), "targets": [b["target"] for b in blocks],
            "summary": summary, "paired_differences": differences,
            "bootstrap": {"samples": BOOTSTRAP_SAMPLES, "seed": 42,
                          "unit": "complete paired target blocks; exploratory intervals"}}


def collect_reports(output, targets):
    terminal, fully_complete, censored, index_rows = [], [], [], []
    total_cost = {arm: {} for arm in ARMS}
    arm_elapsed_seconds = {arm: 0. for arm in ARMS}
    for index, target in enumerate(targets):
        folder = output / "outputs/blocks" / f"{index:03d}"
        paths = {arm: folder / "arms" / (arm + ".json") for arm in ARMS}
        if not any(p.is_file() for p in paths.values()):
            continue
        arms = {arm: read_json(p) for arm, p in paths.items() if p.is_file()}
        for name, arm in arms.items():
            # Validate partial states too; they remain outside paired estimates.
            arm_endpoints(arm)
            for key, value in arm.get("runtime", {}).items():
                if type(value) in (int, float) and math.isfinite(value):
                    total_cost[name][key] = total_cost[name].get(key, 0) + value
            if type(arm.get("seconds")) in (int, float) and math.isfinite(arm["seconds"]):
                arm_elapsed_seconds[name] += arm["seconds"]
        block = {"index": index, "target": target["target"],
                 "historical_stratum": target["stratum"], "arms": arms}
        initial = [a["states"][0]["target_rank"] for a in arms.values() if a.get("states")]
        if len(set(initial)) > 1:
            raise ValueError("Initial displayed ranks differ between matched arms")
        block["initial_rank"] = initial[0] if initial else None
        block["actual_initial_stratum"] = ("initially_easy" if initial[0] <= 10 else "initially_hard") if initial else None
        complete_block = len(arms) == 3 and all(a.get("status") in TERMINAL for a in arms.values())
        if complete_block:
            terminal.append(block)
            if all(a["status"] == "complete" for a in arms.values()):
                fully_complete.append(block)
        else:
            censored.append({"index": index, "target": target["target"],
                             "arm_status": {arm: arms.get(arm, {}).get("status", "not_started") for arm in ARMS},
                             "saved_states": {arm: len(arms.get(arm, {}).get("states", [])) for arm in ARMS}})
        index_rows.append({"index": index, "target": target["target"], "paired_finished": complete_block,
                           "initial_rank": block["initial_rank"], "historical_stratum": target["stratum"],
                           "actual_initial_stratum": block["actual_initial_stratum"],
                           "arm_status": {arm: arms.get(arm, {}).get("status", "not_started") for arm in ARMS},
                           "artifacts": {arm: {"path": str(p), "sha256": sha(p)}
                                         for arm, p in paths.items() if p.is_file()}})
    report = {"updated": stamp(), "planned_targets": len(targets),
              "attempted_blocks_with_artifacts": len(index_rows),
              "n_algorithm_finished_blocks": len(terminal),
              "n_execution_complete_blocks": len(fully_complete),
              "n_algorithm_failed_blocks": len(terminal) - len(fully_complete),
              "n_censored_blocks": len(censored), "censored_blocks": censored,
              "primary_intention_to_treat": summarize_blocks(terminal),
              "execution_complete_sensitivity": summarize_blocks(fully_complete),
              "historical_strata": {name: summarize_blocks([b for b in terminal if b["historical_stratum"] == name])
                                    for name in ("initially_hard", "initially_easy")},
              "actual_initial_strata": {name: summarize_blocks([b for b in terminal if b["actual_initial_stratum"] == name])
                                        for name in ("initially_hard", "initially_easy")},
              "historical_actual_stratum_mismatches": sum(
                  b["actual_initial_stratum"] is not None and b["historical_stratum"] != b["actual_initial_stratum"]
                  for b in index_rows),
              "all_attempted_main_arm_runtime": total_cost,
              "all_attempted_main_arm_elapsed_seconds": arm_elapsed_seconds, "blocks": index_rows,
              "definitions": {"primary": "All three algorithms have finished, including failed algorithms. Earlier hits remain valid; failure without a hit costs eleven questions. A failed algorithm has final success zero.",
                  "censoring": "Deadline/systemic interruption and unstarted arms are not algorithm failures and are excluded from paired estimates. Partial checkpoints are listed separately.",
                  "question_count": "Actual answered_questions, with saved round as a legacy fallback; initial success costs zero.",
                  "smoke": "outputs/smoke is operational validation only and is excluded from every main estimate and cost total.",
                  "runtime": "calls/input_tokens/output_tokens count logical requests, including reused cached requests. new_calls/new_input_tokens/new_output_tokens/new_generation_seconds count newly executed Qwen inference. BLIP2 logical/new/reused calls are separate. Elapsed seconds and new GPU inference reflect this study's rotated execution/cache reuse, not independent standalone-arm latency. Main runtime totals include censored attempts but exclude smoke.",
                  "strata": "historical_strata preserve predeclared cohort labels; actual_initial_strata use the common new GPU-run initial displayed rank. Any disagreement is counted, not used to reseat targets.",
                  "comparison": "Development study; same selected targets. Lower capped questions is better; recall differences are percentage points. Intervals are exploratory and not multiplicity corrected."}}
    write_json(output / "report.json", report)
    return report


def smoke_passed(folder, states=2):
    for name in ARMS:
        path = folder / "arms" / (name + ".json")
        if not path.is_file():
            return False
        arm = read_json(path)
        if arm.get("status") != "complete":
            return False
        arm_endpoints(arm, states)
    return True


def main(argv=None):
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--payload", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--hours", type=float, default=8)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args(argv)
    if not 0 < args.hours <= 8:
        parser.error("Use a positive inference allowance of at most eight hours")
    root = args.root.resolve()
    lock_base = root / "runs/overnight"
    lock_base.mkdir(parents=True, exist_ok=True)
    lock = (lock_base / "overnight.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another overnight job owns the GPU lock")
    busy = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                          check=True, capture_output=True, text=True).stdout.strip()
    if busy:
        raise SystemExit("GPU has existing compute processes; no job launched: " + busy)
    if args.run_dir:
        output = args.run_dir.resolve()
        manifest = read_json(output / "status.json")
        if manifest.get("status") != "ready" or manifest.get("source_root") != str(root):
            raise ValueError("Only this project's prepared ready study may start")
        workspace = verify_snapshot(output)
        if sha(output / "payload_manifest.json") != manifest["payload_manifest_sha256"]:
            raise ValueError("Prepared payload manifest changed")
        if (root / "data").resolve() != Path(manifest["data_path"]):
            raise ValueError("Prepared data symlink destination changed")
    else:
        output = root / "runs/matched_proposers" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output.mkdir(parents=True)
        workspace = snapshot(root, output, args.payload.resolve())
        manifest = {"prepared": stamp(), "status": "preflight", "source_root": str(root),
                    "workspace": str(workspace), "data_path": str((root / "data").resolve()),
                    "hours": args.hours, "states": STATES, "arms": list(ARMS),
                    "stages": [], "orchestrator_sha256": sha(__file__),
                    "payload_manifest_sha256": sha(output / "payload_manifest.json"),
                    "operational_failure_stop": "Two consecutive fully attempted blocks with any failed algorithm; no rank/quality stopping rule.",
                    "note": "A finite sixty-target queue, eight-hour cap, checkpoint grace at most thirty seconds. Models offline; existing source/history preserved; VM stays on."}
    targets = cohort(workspace / "scripts/gcp/matched_proposer_targets.json")
    manifest["planned_targets"] = len(targets)
    status_path = output / "status.json"
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONUNBUFFERED="1", PYTHONPATH=str(workspace / "src"))
    write_json(status_path, manifest)
    print("RUN_DIR=" + str(output), flush=True)

    def stage(label, destination, index, states, deadline, *, preflight=False):
        argv = command(workspace, destination, index, states, preflight=preflight)
        entry = {"label": label, "index": index, "states": states, "started": stamp(),
                 "command": argv, "log": str(output / "logs" / (label + ".log"))}
        manifest["stages"].append(entry)
        write_json(status_path, manifest)
        print(stamp() + " START " + label, flush=True)
        began = time.monotonic()
        outcome, code = run_child(argv, workspace, env, entry["log"], deadline)
        entry.update(finished=stamp(), seconds=time.monotonic() - began, outcome=outcome, exit_code=code)
        if (destination / "report.json").is_file():
            entry["worker_report"] = {"path": str(destination / "report.json"),
                                      "sha256": sha(destination / "report.json")}
        write_json(status_path, manifest)
        print(stamp() + " END " + label + " " + str(code), flush=True)
        return outcome, code

    smoke_index = next((i for i, t in enumerate(targets) if t["stratum"] == "initially_hard"), 0)
    if not args.run_dir:
        for name, argv in (("environment", [sys.executable, "-c", "import importlib.metadata as m; print('\\n'.join(sorted(d.metadata.get('Name','unknown')+'=='+d.version for d in m.distributions())))"]),
                           ("gpu", ["nvidia-smi"])):
            (output / (name + ".txt")).write_text(subprocess.run(argv, check=True, capture_output=True, text=True).stdout)
        outcome, code = stage("preflight", output / "preflight", smoke_index, STATES,
                              time.monotonic() + 900, preflight=True)
        manifest["status"] = "ready" if outcome == "finished" and code == 0 else "preflight_failed"
        write_json(status_path, manifest)
        if manifest["status"] != "ready":
            return 1
    if args.prepare_only:
        print("READY=" + str(status_path), flush=True)
        return 0

    manifest.update(status="running", started=stamp(), pid=os.getpid(), smoke_index=smoke_index)
    started = time.monotonic()
    deadline = started + manifest["hours"] * 3600
    manifest["inference_deadline_utc"] = (datetime.now(timezone.utc) + timedelta(hours=manifest["hours"])).isoformat()
    write_json(status_path, manifest)
    consecutive_failures = 0
    try:
        outcome, code = stage("smoke", output / "outputs/smoke", smoke_index, 2, deadline)
        if outcome == "deadline":
            manifest["status"] = "deadline_reached_during_smoke"
        elif code != 0 or not smoke_passed(output / "outputs/smoke"):
            manifest["status"] = "smoke_failed"
        else:
            for index in range(len(targets)):
                if time.monotonic() >= deadline:
                    manifest["status"] = "deadline_reached"
                    break
                destination = output / "outputs/blocks" / f"{index:03d}"
                outcome, code = stage(f"target_{index:03d}", destination, index, STATES, deadline)
                report = collect_reports(output, targets)
                if outcome == "deadline":
                    manifest["status"] = "deadline_reached"
                    break
                if code != 0:
                    manifest["status"] = "worker_failed"
                    break
                states = {arm: read_json(destination / "arms" / (arm + ".json"))["status"] for arm in ARMS}
                if not all(value in TERMINAL for value in states.values()):
                    manifest["status"] = "worker_incomplete"
                    break
                consecutive_failures = consecutive_failures + 1 if "failed" in states.values() else 0
                manifest["consecutive_algorithm_failed_blocks"] = consecutive_failures
                if "first_complete_block_seconds" not in manifest:
                    seconds = manifest["stages"][-1]["seconds"]
                    manifest["first_complete_block_seconds"] = seconds
                    manifest["estimated_queue_seconds_at_first_block_rate"] = seconds * len(targets)
                    print("FIRST_BLOCK_SECONDS=" + str(round(seconds, 2)), flush=True)
                manifest["algorithm_finished_blocks"] = report["n_algorithm_finished_blocks"]
                write_json(status_path, manifest)
                if consecutive_failures >= 2:
                    manifest["status"] = "stopped_repeated_algorithm_failures"
                    break
            else:
                manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="interrupted", error=repr(error))
        raise
    finally:
        manifest["finished"] = stamp()
        manifest["inference_elapsed_seconds"] = time.monotonic() - started
        try:
            final_report = collect_reports(output, targets)
            manifest["report"] = {"path": str(output / "report.json"), "sha256": sha(output / "report.json"),
                                  "algorithm_finished_blocks": final_report["n_algorithm_finished_blocks"]}
        finally:
            write_json(status_path, manifest)
        print(manifest["status"] + ": " + str(status_path), flush=True)
    return 0 if manifest["status"] in ("complete", "deadline_reached") else 1


if __name__ == "__main__":
    sys.exit(main())
