#!/usr/bin/env python3
"""Bounded KL-versus-random development study, with paired fusion rescoring.

Run from the live project: .venv/bin/python scripts/gcp/overnight_experiments.py
No cloud settings, packages, models or historical outputs are modified. A source
snapshot and fresh conversation namespace live under runs/overnight/<UTC>/.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(".writing")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(root, output):
    workspace = output / "workspace"
    workspace.mkdir()
    for name in ("src", "assets", "third_party", "tests"):
        if (root / name).is_dir():
            shutil.copytree(root / name, workspace / name,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))
    for name in ("run_evaluation.py", "experiment.json", "pyproject.toml"):
        shutil.copy2(root / name, workspace / name)
    (workspace / "data").symlink_to((root / "data").resolve(), target_is_directory=True)
    sources = {str(p.relative_to(workspace)): sha(p) for p in workspace.rglob("*")
               if p.is_file() and "data" not in p.relative_to(workspace).parts}
    write_json(output / "source_hashes.json", sources)
    return workspace


PREFLIGHT = r'''
import importlib.metadata as md
import importlib.util
import json
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from agentir.cache import load_cache, read_json
from agentir.evaluation import matched_queries
from agentir.live import load_candidate_captions, resolve_target_image
from agentir.live_models import QWEN_ID, QWEN_REVISION, BLIP2_ID, BLIP2_REVISION
from agentir.probe_agent import SELECTIONS
import run_evaluation as r
assert torch.cuda.is_available(), 'CUDA unavailable'
assert torch.__version__.split('+')[0] == '2.11.0', 'Keep the project Torch pin'
assert md.version('transformers') == '4.51.3', 'Keep the project Transformers pin'
assert {'plugir_kl', 'random'} <= set(SELECTIONS), 'Runner lacks the requested selectors'
for name in ('accelerate', 'sentencepiece', 'fast_pytorch_kmeans', 'psutil'):
    assert importlib.util.find_spec(name), 'Missing live dependency: ' + name
root = Path.cwd()
config = read_json(root / 'experiment.json')
cache = load_cache(root / config['cache'], root / config['manifest'])
pairs = matched_queries(read_json(root / config['baseline_queries']),
                        read_json(root / config['supplied_queries']), cache.paths)
assert len(pairs) >= COUNT
load_candidate_captions(root / r.CANDIDATE_CAPTIONS, cache.paths)
targets = [a['img'] for a, _ in pairs[:COUNT]]
for target in targets:
    resolve_target_image(root / r.IMAGE_ROOT, target, download=False)
models = []
for model, revision in ((cache.report['model'], cache.revision), (QWEN_ID, QWEN_REVISION),
                        (BLIP2_ID, BLIP2_REVISION)):
    path = Path(snapshot_download(model, revision=revision, local_files_only=True))
    assert (path / 'config.json').is_file(), 'Missing model config: ' + model
    indexes = list(path.glob('*model*.index.json'))
    if indexes:
        for index in indexes:
            for shard in set(json.loads(index.read_text())['weight_map'].values()):
                assert (path / shard).is_file(), 'Missing model shard: ' + shard
    else:
        assert list(path.glob('*.safetensors')) or list(path.glob('pytorch_model*.bin')), 'Missing weights: ' + model
    models.append({'model': model, 'revision': revision, 'path': str(path)})
print(json.dumps({'gpu': torch.cuda.get_device_name(0), 'torch': str(torch.__version__),
                  'cache': cache.report, 'targets': targets, 'models': models}, indent=2))
'''


POSTPROCESS = r'''
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from agentir.cache import load_cache, read_json
from agentir.evaluation import metrics_from_ranks
from agentir.retrieval import BlipRetriever, ranks_for_targets

root = Path.cwd()
out = root.parent / 'fusion_results'
out.mkdir(exist_ok=True)
groups = {name: {} for name in ('plugir_kl', 'random')}
inputs = {}
for path in sorted((root / 'runs/live_upstream').glob('*/dialogues/*.json')):
    value = read_json(path)
    if value.get('status') != 'complete' or len(value.get('states', [])) != 11:
        continue
    identity = value['identity']
    arm = identity.get('selection', 'plugir_kl')
    if arm not in groups:
        continue
    target = identity['target']
    assert target not in groups[arm], 'Duplicate completed target/condition'
    assert [s['round'] for s in value['states']] == list(range(11)), 'Reordered states'
    groups[arm][target] = value
    inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
targets = sorted(set(groups['plugir_kl']) & set(groups['random']))
excluded = {arm: sorted(set(rows) - set(targets)) for arm, rows in groups.items()}
if not targets:
    (out / 'report.json').write_text(json.dumps({'status': 'no_completed_pairs',
        'n_targets': 0, 'excluded_targets': excluded, 'input_sha256': inputs}, indent=2))
    print('No complete matched pairs; no fusion estimates produced.', flush=True)
else:
    config = read_json(root / 'experiment.json')
    cache = load_cache(root / config['cache'], root / config['manifest'])
    retriever = BlipRetriever(cache, device='cuda', batch_size=8, threads=4, local_files_only=True)
    ids = {name: i for i, name in enumerate(cache.paths)}
    ranks, parity = {}, {}
    for arm, rows in groups.items():
        methods = {name: [] for name in ('rewrite', 'fusion_mix', 'history_mix')}
        for target in targets:
            states = rows[target]['states']
            assert states[0]['query'] == groups['plugir_kl'][target]['states'][0]['query'], 'Initial captions differ'
            vectors = retriever.embed_texts([s['query'] for s in states])
            caption = vectors[:1]
            history = normalize(vectors.cumsum(0) / torch.arange(1, 12)[:, None], dim=-1)
            queries = {'rewrite': vectors,
                       'fusion_mix': normalize(.7 * vectors + .3 * caption, dim=-1),
                       'history_mix': normalize(.7 * history + .3 * caption, dim=-1)}
            for name, query in queries.items():
                query[0] = vectors[0]
                measured = ranks_for_targets(retriever.score_vectors(query), [ids[target]] * 11)
                methods[name].append(measured)
        for name, values in methods.items():
            ranks[arm + '/' + name] = torch.stack(values)
        saved = torch.tensor([[s['target_rank'] for s in rows[t]['states']] for t in targets])
        mismatches = (ranks[arm + '/rewrite'] != saved).nonzero().tolist()
        parity[arm] = {'states': saved.numel(), 'mismatches': len(mismatches),
                      'examples': [{'target': targets[i], 'round': r,
                                    'saved': int(saved[i, r]), 'recomputed': int(ranks[arm + '/rewrite'][i, r])}
                                   for i, r in mismatches[:10]]}
    (out / 'parity.json').write_text(json.dumps(parity, indent=2))
    assert not any(v['mismatches'] for v in parity.values()), 'Rewrite parity failed; fusion inference halted'
    def endpoints(value):
        r = value.numpy()
        success = r <= 10
        best = np.minimum.accumulate(r, axis=1)
        log_best = np.log(best)
        return {'final_recall10_pp': 100. * success[:, -1],
                'hits10_pp': 100. * success.any(1),
                'mean_recall10_rounds1_10_pp': 100. * success[:, 1:].mean(1),
                'capped_first_hit_questions': np.where(success.any(1), success.argmax(1), 11),
                'BRI': ((log_best[:, :-1] + log_best[:, 1:]) / 2).mean(1)}
    summaries, per_round = {}, []
    for name, value in ranks.items():
        summaries[name] = {metric: float(x.mean()) for metric, x in endpoints(value).items()}
        metrics, _ = metrics_from_ranks(value.T, [1, 10, 100])
        per_round.extend({'method': name, **row} for row in metrics)
    comparisons = [(arm + '/' + m, arm + '/rewrite') for arm in groups
                   for m in ('fusion_mix', 'history_mix')]
    comparisons += [('random/' + m, 'plugir_kl/' + m) for m in ('rewrite', 'fusion_mix', 'history_mix')]
    rng = np.random.default_rng(42)
    samples = rng.integers(0, len(targets), size=(5000, len(targets)))
    differences = {}
    for left, right in comparisons:
        a, b = endpoints(ranks[left]), endpoints(ranks[right])
        differences[left + ' minus ' + right] = {
            key: {'difference': float((a[key] - b[key]).mean()),
                  'ci95': np.quantile((a[key] - b[key])[samples].mean(1), [.025, .975]).tolist()}
            for key in a}
    report = {'status': 'parity_passed', 'targets': targets, 'n_targets': len(targets),
              'excluded_targets': excluded, 'summary': summaries, 'paired_differences': differences,
              'parity': parity, 'input_sha256': inputs, 'cache': cache.report,
              'bootstrap': {'samples': 5000, 'seed': 42, 'unit': 'complete matched target trajectories'},
              'methods': {'rewrite': 'saved description',
                          'fusion_mix': 'normalize(0.7 rewrite + 0.3 initial caption)',
                          'history_mix': 'normalize(0.7 normalize(prefix mean rewrites) + 0.3 initial caption)'},
              'interpretation': 'Development, display-only paired rescoring. No new questions or facts. Intervals are exploratory and not corrected for multiple comparisons. Lower capped questions and BRI are better.'}
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    with (out / 'per_round.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_round[0]))
        writer.writeheader(); writer.writerows(per_round)
    with (out / 'per_target_ranks.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['target', 'method'] + ['round_' + str(i) for i in range(11)])
        for method, matrix in ranks.items():
            writer.writerows([target, method, *row] for target, row in zip(targets, matrix.tolist()))
    print(json.dumps({'n_targets': len(targets), 'summary': summaries, 'output': str(out)}, indent=2), flush=True)
'''


def command(seed, selection, start, count, states):
    code = f"""from dataclasses import replace
import run_evaluation as r
r.START_TARGET, r.N_TARGETS, r.N_STATES = {start}, {count}, {states}
r.DEVICE = r.LIVE_DEVICE = 'cuda'
r.OFFLINE = True
r.DOWNLOAD_MISSING_TARGETS = False
r.RUN_LIVE_PLUGIR = True
r.SELECTION = {selection!r}
r.EXPERIMENTS = {{}}
r.PREPARED_EXPERIMENTS = {{}}
r.RUN_LABEL = 'overnight_{selection}_target_{start + 1}_states_{states}'
r.SEED = {seed}
r.LIVE = replace(r.LIVE, seed={seed})
r.main()
"""
    return [sys.executable, "-u", "-c", code]


def run_child(argv, cwd, env, log_path, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return "deadline", None
    with log_path.open("wb") as log:
        child = subprocess.Popen(argv, cwd=cwd, env=env, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return "finished", child.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGINT)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            return "deadline", child.returncode
        except BaseException:
            os.killpg(child.pid, signal.SIGINT)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            raise


def main():
    # A background shell can leave SIGINT ignored. Restore it so deadline
    # interruption reaches Python's checkpoint-saving exception handlers.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--hours", type=float, default=8.0)
    parser.add_argument("--targets", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026111402)
    args = parser.parse_args()
    if not 0 < args.hours <= 8 or not 1 <= args.targets <= 30:
        parser.error("Use at most eight hours and thirty development targets")
    deadline = time.monotonic() + args.hours * 3600
    analysis_reserve = min(900.0, args.hours * 3600 / 4)
    live_deadline = deadline - analysis_reserve
    root = args.root.resolve()
    base = root / "runs/overnight"
    base.mkdir(parents=True, exist_ok=True)
    lock = (base / "overnight.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another overnight orchestrator holds the lock")
    busy = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                          check=True, capture_output=True, text=True).stdout.strip()
    if busy:
        raise SystemExit("GPU has existing compute processes; nothing launched: " + busy)
    output = base / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir()
    shutil.copy2(__file__, output / "orchestrator_snapshot.py")
    workspace = snapshot(root, output)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONUNBUFFERED="1", PYTHONPATH=str(workspace / "src"))
    manifest = {"started": stamp(), "pid": os.getpid(), "source_root": str(root),
                "workspace": str(workspace), "hours": args.hours, "seed": args.seed,
                "development_target_indices": list(range(args.targets)),
                "conditions": ["plugir_kl", "random"], "status": "preflight", "stages": [],
                "scorers": ["rewrite", "fusion_mix", "history_mix"],
                "analysis_reserve_seconds": analysis_reserve,
                "note": "New source snapshot and output namespace; existing data symlink is read-only input by convention. No fresh held-out claim. Deadline permits at most thirty seconds checkpoint grace."}
    status_path = output / "status.json"
    write_json(status_path, manifest)
    print(f"Overnight output: {output}", flush=True)
    for label, argv in (("environment", [sys.executable, "-c",
                         "import importlib.metadata as m; "
                         "print('\\n'.join(sorted(d.metadata.get('Name', 'unknown') + '==' + d.version "
                         "for d in m.distributions())))"]),
                        ("gpu", ["nvidia-smi"])):
        result = subprocess.run(argv, capture_output=True, text=True, check=True)
        (output / (label + ".txt")).write_text(result.stdout)
    preflight = [sys.executable, "-u", "-c", f"COUNT={args.targets}\n" + PREFLIGHT]
    queue = [("preflight", preflight), ("smoke_1target_3states", command(args.seed, "plugir_kl", 0, 1, 3))]
    for index in range(args.targets):
        for selection in ("plugir_kl", "random"):
            queue.append((f"target_{index + 1:02}_{selection}", command(args.seed, selection, index, 1, 11)))
    completed_full_jobs = 0
    try:
        for label, argv in queue:
            stage = {"label": label, "started": stamp(), "command": argv,
                     "log": str(output / (label + ".log"))}
            manifest["status"] = "running"
            manifest["stages"].append(stage)
            write_json(status_path, manifest)
            print(f"{stamp()} starting {label}", flush=True)
            outcome, code = run_child(argv, workspace, env, Path(stage["log"]), live_deadline)
            stage.update(finished=stamp(), outcome=outcome, exit_code=code)
            write_json(status_path, manifest)
            if outcome == "deadline":
                manifest["status"] = "deadline_reached"
                break
            if code != 0:
                manifest["status"] = "failed"
                print(f"Failed {label}; inspect {stage['log']}. No later stage launched.", flush=True)
                break
            if label.startswith("target_"):
                completed_full_jobs += 1
        else:
            manifest["status"] = "complete"
        # Completed trajectories remain usable even if the generation budget or a
        # later target failed. Analysis always intersects fully completed arms.
        if completed_full_jobs:
            stage = {"label": "paired_fusion_analysis", "started": stamp(),
                     "log": str(output / "paired_fusion_analysis.log")}
            manifest["stages"].append(stage)
            write_json(status_path, manifest)
            print(f"{stamp()} starting paired_fusion_analysis", flush=True)
            argv = [sys.executable, "-u", "-c", POSTPROCESS]
            outcome, code = run_child(argv, workspace, env, Path(stage["log"]), deadline)
            stage.update(finished=stamp(), outcome=outcome, exit_code=code)
            manifest["fusion_analysis"] = {"outcome": outcome, "exit_code": code,
                                           "output": str(output / "fusion_results")}
            if outcome == "deadline":
                manifest["status"] = "deadline_reached"
            elif code != 0 and manifest["status"] != "failed":
                manifest["status"] = "analysis_failed"
    except BaseException as error:
        manifest["status"], manifest["error"] = "interrupted", repr(error)
        raise
    finally:
        manifest["finished"] = stamp()
        write_json(status_path, manifest)
        print(f"{manifest['status']}: {status_path}", flush=True)
    return 1 if manifest["status"] in ("failed", "analysis_failed") else 0


if __name__ == "__main__":
    sys.exit(main())
