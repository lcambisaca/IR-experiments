"""Rerun BLIP's matching head on every report target, because the 300-target run passed its gate.

Reuses the scores saved by rerank_experiment.py and adds the rest of the report half. Fixed
before any of the new targets were scored: the primary setting is the one chosen on tune
targets (depth 50, ITM weight 1.0), the secondary is depth 50, ITM weight 0.5.
Scores are saved every 25 targets, so an interrupted run continues where it stopped.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import random
import shutil
import time

import torch

from agentir.cache import load_cache, read_json
from agentir.evaluation import matched_queries
from agentir.retrieval import BlipRetriever
import rerank_experiment as rerank


SEED = 42
FIRST_RUN = "runs/rerank/20261104T064423Z/scores.pt"
STORE = "runs/rerank/full_report_scores.pt"
OUTPUT = "runs/rerank/full_report_summary.csv"
DEPTH = 50
PRIMARY, SECONDARY = (50, 1.0), (50, 0.5)
IMAGE_DIR = "data/rerank_photos"  # Deleted as it goes; not shared with the live experiments.


def main():
    root = Path(__file__).resolve().parent
    config = read_json(root / "experiment.json")
    paths = {name: (root / value).resolve() for name, value in config.items()}
    cache = load_cache(paths["cache"], paths["manifest"])
    pairs = matched_queries(read_json(paths["baseline_queries"]),
                            read_json(paths["supplied_queries"]), cache.paths)
    retriever = BlipRetriever(cache, device=rerank.DEVICE, batch_size=8)
    path_to_id = {p: i for i, p in enumerate(cache.paths)}

    order = list(range(len(pairs)))
    random.Random(SEED).shuffle(order)
    report = sorted(order[len(order) // 2:])

    store_path = root / STORE
    source = store_path if store_path.is_file() else root / FIRST_RUN
    rows = {row["index"]: row for row in torch.load(source) if row["split"] == "report"}
    missing = [i for i in report if i not in rows]
    print(f"{len(rows)} targets already scored, {len(missing)} to go.", flush=True)

    image_root, started = root / IMAGE_DIR, time.perf_counter()
    for done, index in enumerate(missing, 1):
        caption, target = pairs[index][0]["dialog"][0], pairs[index][0]["img"]
        scores = retriever.scores([caption])[0]
        top = scores.topk(DEPTH)
        names = [cache.paths[i] for i in top.indices.tolist()]
        with ThreadPoolExecutor(8) as pool:
            files = list(pool.map(lambda name: rerank.fetch(name, image_root), names))
        itm, _ = rerank.itm_scores(retriever, caption, files)
        for file in files:
            file.unlink()
        rank = int((scores > scores[path_to_id[target]]).sum()) + 1
        rows[index] = {"index": index, "split": "report", "caption": caption, "target": target,
                       "original_rank": rank, "cosine": top.values, "itm": itm}
        if done % 25 == 0 or done == len(missing):
            torch.save(list(rows.values()), store_path)
            print(f"  {done}/{len(missing)} ({time.perf_counter() - started:.0f}s)", flush=True)

    ordered = [rows[i] for i in report]
    original = [r["original_rank"] for r in ordered]
    print(f"\nAll {len(ordered)} report targets: first-search R@1 {rerank.recall(original, 1):.1f}, R@10 {rerank.recall(original):.1f}")
    table = []
    for label, (depth, weight) in [("primary", PRIMARY), ("secondary", SECONDARY)]:
        ranks = [rerank.blended_rank(r, depth, weight) for r in ordered]
        difference = [(a <= 10) - (b <= 10) for a, b in zip(ranks, original)]
        low, high = rerank.bootstrap(difference)
        row = {"setting": label, "depth": depth, "itm_weight": weight, "recall@1": rerank.recall(ranks, 1),
               "recall@10": rerank.recall(ranks), "change@10": rerank.recall(ranks) - rerank.recall(original),
               "low": low, "high": high, "wins": sum(x == 1 for x in difference), "losses": sum(x == -1 for x in difference)}
        table.append(row)
        print(json.dumps(row))
    with (root / OUTPUT).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    shutil.rmtree(image_root, ignore_errors=True)
    print(f"\nSaved results to: {root / OUTPUT}")


if __name__ == "__main__":
    main()
