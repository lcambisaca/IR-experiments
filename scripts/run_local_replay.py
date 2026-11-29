"""Compare fixed query-history methods on completed live conversations, entirely offline.

These are exploratory display-only rescoring experiments: no questions/answers are
generated, and the resulting rankings do not steer the saved conversations.
Raw Q+A vectors are a diagnostic, not extracted or verified visual facts.

Run: .venv/bin/python scripts/run_local_replay.py
The newer linked checkout is read only. All outputs/caches stay in this workspace.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch

from agentir.cache import digest, load_cache, read_json
from agentir.evaluation import metrics_from_ranks
from agentir.offline_replay import query_vectors
from agentir.retrieval import BlipRetriever, ranks_for_targets


def load_conversations(folder):
    files = {
        "plugir": folder / "plugir_qwen_targets_31_150.json",
        "agent_v2": folder / "agent_v2_probe_vlm_targets_31_149.json",
    }
    groups = {}
    for arm, path in files.items():
        rows = read_json(path)["conversations"]
        mapping = {row["target"]: row for row in rows}
        if len(mapping) != len(rows):
            raise ValueError(f"Duplicate targets in {path}")
        for row in rows:
            if len(row["states"]) != 11 or [s["round"] for s in row["states"]] != list(range(11)):
                raise ValueError(f"Expected eleven complete ordered states: {row['target']}")
            if row["states"][0]["query"] != row["caption"]:
                raise ValueError("Initial query differs from caption")
        groups[arm] = mapping
    targets = sorted(set.intersection(*(set(rows) for rows in groups.values())))
    if not targets:
        raise ValueError("No common targets")
    for target in targets:
        if len({rows[target]["caption"] for rows in groups.values()}) != 1:
            raise ValueError(f"Mismatched caption: {target}")
    return files, groups, targets


def example_endpoints(ranks):
    """One value per target; resample complete trajectories, never individual rounds."""
    r = np.asarray(ranks)
    success = r <= 10
    first = np.where(success.any(1), success.argmax(1), r.shape[1])
    best = np.minimum.accumulate(r, axis=1)
    logs = np.log(best)
    return {
        "final_recall10_pp": 100.0 * success[:, -1],
        "hits10_pp": 100.0 * success.any(1),
        "mean_recall10_rounds1_10_pp": 100.0 * success[:, 1:].mean(1),
        "questions_to_first_hit_capped11": first.astype(float),
        "bri": ((logs[:, :-1] + logs[:, 1:]) / 2).mean(1),
    }


def paired_differences(ranks, reference, seed, resamples):
    a, b = example_endpoints(ranks), example_endpoints(reference)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(ranks), size=(resamples, len(ranks)))
    result = {}
    for metric, values in a.items():
        delta = values - b[metric]
        bounds = np.quantile(delta[indices].mean(1), [0.025, 0.975])
        result[metric] = {"difference": float(delta.mean()), "ci95": bounds.tolist(),
                          "better": "lower" if metric in ("bri", "questions_to_first_hit_capped11") else "higher"}
    return result


def encode_queries(retriever, texts, cache_dir):
    texts = list(dict.fromkeys(texts))
    identity = {
        "texts": texts, "cache": retriever.cache.report,
        "retrieval_source_sha256": digest(ROOT / "src/agentir/retrieval.py"),
        "transformers": importlib.metadata.version("transformers"),
        "torch": str(torch.__version__), "device": str(retriever.device),
        "batch_size": retriever.batch_size,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = cache_dir / (key + ".pt")
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("Query embedding cache identity mismatch")
        vectors = saved["vectors"]
    else:
        chunks = []
        for start in range(0, len(texts), 128):
            chunks.append(retriever.embed_texts(texts[start:start + 128]))
            print(f"Encoded {min(start + 128, len(texts))}/{len(texts)} unique queries", flush=True)
        vectors = torch.cat(chunks)
        cache_dir.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".writing")
        torch.save({"identity": identity, "vectors": vectors}, temporary)
        temporary.replace(path)
    if vectors.shape != (len(texts), retriever.images.shape[1]) or not torch.isfinite(vectors).all():
        raise ValueError("Invalid query embedding cache")
    if not torch.allclose(vectors.norm(dim=-1), torch.ones(len(texts)), atol=1e-4):
        raise ValueError("Non-normalized cached queries")
    return dict(zip(texts, vectors)), {"path": str(path), "sha256": digest(path), "unique_queries": len(texts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "IR-plugir/results/live_experiments/conversations")
    parser.add_argument("--limit", type=int, help="Smoke-test common target count; omit for all matched targets")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if args.bootstrap < 1 or (args.limit is not None and args.limit < 1):
        parser.error("limit and bootstrap must be positive")
    started = time.perf_counter()
    files, groups, targets = load_conversations(args.source)
    if args.limit is not None:
        targets = targets[:args.limit]
    config = read_json(ROOT / "experiment.json")
    cache = load_cache(ROOT / config["cache"], ROOT / config["manifest"])
    image_ids = {p: i for i, p in enumerate(cache.paths)}
    if any(t not in image_ids for t in targets):
        raise ValueError("Conversation target absent from fixed image manifest")
    seed = 42
    torch.manual_seed(seed)
    retriever = BlipRetriever(cache, device="cpu", batch_size=args.batch_size,
                              threads=args.threads, local_files_only=True)
    qa_text = lambda s: f"{s['question']} {s['answer']}".strip()
    texts = [text for rows in groups.values() for t in targets
             for text in [*[s["query"] for s in rows[t]["states"]],
                          *[qa_text(s) for s in rows[t]["states"][1:]]]]
    embeddings, embedding_info = encode_queries(retriever, texts, ROOT / "data/embeddings/local_replay")
    output = ROOT / "runs/local_replay" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True)
    (output / "runner_snapshot.py").write_bytes(Path(__file__).read_bytes())
    (output / "methods_snapshot.py").write_bytes((ROOT / "src/agentir/offline_replay.py").read_bytes())
    all_ranks, parity = {}, {}
    for arm, rows in groups.items():
        by_method = {}
        for i, target in enumerate(targets):
            states = rows[target]["states"]
            rewrites = torch.stack([embeddings[s["query"]] for s in states])
            qa = torch.stack([embeddings[qa_text(s)] for s in states[1:]])
            vectors = query_vectors(rewrites, qa)
            for method, queries in vectors.items():
                scores = queries @ retriever.images.T
                ranks = ranks_for_targets(scores, [image_ids[target]] * len(queries))
                by_method.setdefault(method, []).append(ranks)
            if (i + 1) % 20 == 0 or i + 1 == len(targets):
                print(f"Scored {arm} {i + 1}/{len(targets)} targets", flush=True)
        for method, matrices in by_method.items():
            all_ranks[f"{arm}/{method}"] = torch.stack(matrices)
        saved = torch.tensor([[s["target_rank"] for s in rows[t]["states"]] for t in targets])
        actual = all_ranks[f"{arm}/rewrite"]
        mismatches = (actual != saved).nonzero().tolist()
        parity[arm] = {"states": saved.numel(), "mismatches": len(mismatches),
                       "examples": [{"target": targets[i], "round": r, "saved": int(saved[i, r]),
                                     "local": int(actual[i, r])} for i, r in mismatches[:10]]}
    summary, per_round = {}, []
    for method, ranks in all_ranks.items():
        metrics, bri = metrics_from_ranks(ranks.T, [1, 10, 100])
        per_round.extend({"method": method, **row} for row in metrics)
        endpoints = example_endpoints(ranks.numpy())
        summary[method] = {k: float(v.mean()) for k, v in endpoints.items()}
        summary[method]["bri"] = bri
        arm = method.split("/")[0]
        summary[method]["paired_vs_caption_mix"] = paired_differences(
            ranks.numpy(), all_ranks[f"{arm}/caption_mix"].numpy(), seed, args.bootstrap)
    report = {
        "status": "parity_passed" if not any(v["mismatches"] for v in parity.values()) else "parity_failed_exploratory_only",
        "interpretation": "Exploratory display-only rescoring on repeatedly inspected development targets; no causal claim about new questions. All comparisons reported, no multiplicity correction.",
        "qa_warning": "Q+A methods embed raw saved questions and answers; these are not extracted or verified facts.",
        "targets": targets, "n_targets": len(targets), "n_states": 11, "seed": seed,
        "bootstrap_resamples": args.bootstrap, "rank_parity": parity, "summary": summary,
        "provenance": {"inputs": {str(p.resolve()): digest(p) for p in files.values()},
                       "sources": {name: digest(ROOT / name) for name in
                                   ("scripts/run_local_replay.py", "src/agentir/offline_replay.py",
                                    "src/agentir/retrieval.py", "src/agentir/evaluation.py")},
                       "cache": cache.report, "query_embeddings": embedding_info,
                       "python": platform.python_version(), "torch": torch.__version__,
                       "transformers": importlib.metadata.version("transformers"),
                       "device": "cpu", "threads": args.threads, "seconds": time.perf_counter() - started},
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    with (output / "per_round.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_round[0]))
        writer.writeheader(); writer.writerows(per_round)
    with (output / "ranks.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["target", "method"] + [f"round_{i}" for i in range(11)])
        for method, ranks in all_ranks.items():
            writer.writerows([target, method, *row] for target, row in zip(targets, ranks.tolist()))
    for method, values in summary.items():
        delta = values["paired_vs_caption_mix"]["final_recall10_pp"]
        print(f"{method:29} R10 {values['final_recall10_pp']:.1f} H10 {values['hits10_pp']:.1f} "
              f"questions {values['questions_to_first_hit_capped11']:.3f} BRI {values['bri']:.3f} "
              f"delta R10 {delta['difference']:+.1f} {delta['ci95']}", flush=True)
    print(f"{report['status']}; saved {output}", flush=True)
    if report["status"] != "parity_passed":
        raise SystemExit("Saved-rank parity failed; do not interpret ablation differences until resolved")


if __name__ == "__main__":
    main()
