"""Rerank experiment: can BLIP's image-text matching head fix the order of the top results?

Open this file in VS Code, check the settings below, then click Run.
The saved vectors find each caption's top results; the ITM head then reads the caption
and each photo together and scores them again. Only the top DEPTH results are rescored,
so a target ranked below DEPTH cannot be rescued.

Photos are downloaded from COCO's public server into data/coco_images/ while each caption
is scored. Settings are chosen on tune targets; only report targets count as results.
They use the same split as ranking_experiments.py.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import random
import time
import urllib.request

from PIL import Image
import torch

from agentir.cache import load_cache, read_json
from agentir.evaluation import matched_queries
from agentir.retrieval import BlipRetriever


# SETTINGS
SEED = 42
N_TUNE = 100
N_REPORT = 300
DEPTH = 100             # Results rescored per caption; smaller depths are read from the same scores.
DEPTHS = [20, 50, 100]
BLEND_WEIGHTS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]  # Weight of the ITM score; 1.0 ignores the first search.
DEVICE = "mps"
BATCH_SIZE = 16
BOOTSTRAP_SAMPLES = 2000
IMAGE_DIR = "data/coco_images"
KEEP_PHOTOS = False     # True keeps them for reruns, up to about 16 MB per caption.
COCO_URL = "http://images.cocodataset.org/"


def fetch(name, root):
    """Download one photo unless it is already on disk."""
    path = root / name
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        with urllib.request.urlopen(COCO_URL + name, timeout=60) as response:
            partial.write_bytes(response.read())
        partial.rename(path)
    return path


def itm_scores(retriever, caption, paths):
    """ITM match logit (matched minus unmatched) for one caption against many photos."""
    model, processor, device = retriever.model, retriever.processor, retriever.device
    text = processor(text=[caption], padding=True, truncation=True, return_tensors="pt").to(device)
    output, image_vectors = [], []
    with torch.inference_mode():
        for start in range(0, len(paths), BATCH_SIZE):
            images = [Image.open(p).convert("RGB") for p in paths[start:start + BATCH_SIZE]]
            pixels = processor(images=images, return_tensors="pt").to(device)["pixel_values"]
            patches = model.vision_model(pixel_values=pixels)[0]
            attention = torch.ones(patches.shape[:-1], dtype=torch.long, device=device)
            hidden = model.text_encoder(
                input_ids=text["input_ids"].expand(len(images), -1),
                attention_mask=text["attention_mask"].expand(len(images), -1),
                encoder_hidden_states=patches, encoder_attention_mask=attention, return_dict=True,
            )[0]
            logits = model.itm_head(hidden[:, 0, :])
            output.append((logits[:, 1] - logits[:, 0]).cpu())
            image_vectors.append(torch.nn.functional.normalize(model.vision_proj(patches[:, 0, :]), dim=-1).cpu())
    return torch.cat(output), torch.cat(image_vectors)


def blended_rank(row, depth, weight):
    """Target rank after rescoring the top `depth` results; deeper results keep their order."""
    if row["original_rank"] > depth:
        return row["original_rank"]
    cosine = row["cosine"][:depth]
    itm = row["itm"][:depth]
    # Scales differ, so each signal is standardized within this caption's candidates.
    standard = lambda x: (x - x.mean()) / x.std().clamp_min(1e-6)
    score = (1 - weight) * standard(cosine) + weight * standard(itm)
    return int((score > score[row["original_rank"] - 1]).sum()) + 1


def recall(ranks, k=10):
    return 100 * sum(r <= k for r in ranks) / len(ranks)


def bootstrap(difference):
    generator = torch.Generator().manual_seed(SEED)
    values = torch.tensor(difference, dtype=torch.float32)
    draws = torch.randint(len(values), (BOOTSTRAP_SAMPLES, len(values)), generator=generator)
    means = values[draws].mean(1).sort().values * 100
    return float(means[int(0.025 * BOOTSTRAP_SAMPLES)]), float(means[int(0.975 * BOOTSTRAP_SAMPLES)])


def main():
    root = Path(__file__).resolve().parent
    config = read_json(root / "experiment.json")
    paths = {name: (root / value).resolve() for name, value in config.items()}
    cache = load_cache(paths["cache"], paths["manifest"])
    pairs = matched_queries(read_json(paths["baseline_queries"]),
                            read_json(paths["supplied_queries"]), cache.paths)
    retriever = BlipRetriever(cache, device=DEVICE, batch_size=8)
    path_to_id = {p: i for i, p in enumerate(cache.paths)}

    # Same split as ranking_experiments.py; a fixed sample inside each half.
    order = list(range(len(pairs)))
    random.Random(SEED).shuffle(order)
    half = len(order) // 2
    sampler = random.Random(SEED)
    tune = sampler.sample(sorted(order[:half]), N_TUNE)
    report = sampler.sample(sorted(order[half:]), N_REPORT)
    image_root = root / IMAGE_DIR

    rows, started, checked = [], time.perf_counter(), False
    for done, index in enumerate(tune + report, 1):
        caption, target = pairs[index][0]["dialog"][0], pairs[index][0]["img"]
        scores = retriever.scores([caption])[0]
        top = scores.topk(DEPTH)
        names = [cache.paths[i] for i in top.indices.tolist()]
        with ThreadPoolExecutor(8) as pool:
            files = list(pool.map(lambda name: fetch(name, image_root), names))
        itm, image_vectors = itm_scores(retriever, caption, files)
        if not KEEP_PHOTOS:  # Scores are saved below, so the photos are not needed again.
            for file in files:
                file.unlink()
        if not checked:  # Photos must be processed exactly as the saved vectors were.
            match = (image_vectors * cache.vectors[top.indices]).sum(1).min()
            print(f"Lowest cosine between recomputed and saved image vectors: {match:.4f} (expect about 1).", flush=True)
            if match < 0.99:
                raise RuntimeError("Recomputed image vectors do not match the saved ones.")
            checked = True
        target_id = path_to_id[target]
        original_rank = int((scores > scores[target_id]).sum()) + 1
        rows.append({"index": index, "split": "tune" if done <= N_TUNE else "report", "caption": caption,
                     "target": target, "original_rank": original_rank, "cosine": top.values, "itm": itm})
        if done % 5 == 0 or done == len(tune) + len(report):
            print(f"  {done}/{len(tune) + len(report)} captions ({time.perf_counter() - started:.0f}s)", flush=True)

    tune_rows = [r for r in rows if r["split"] == "tune"]
    report_rows = [r for r in rows if r["split"] == "report"]
    grid = [(d, w) for d in DEPTHS for w in BLEND_WEIGHTS]
    depth, weight = max(grid, key=lambda g: recall([blended_rank(r, *g) for r in tune_rows]))
    print(f"\nChosen on {len(tune_rows)} tune targets: depth {depth}, ITM weight {weight}.")

    original = [r["original_rank"] for r in report_rows]
    print(f"\nReport targets ({len(report_rows)}): first-search R@1 {recall(original, 1):.1f}, R@10 {recall(original):.1f}")
    table = []
    for d, w in grid:
        ranks = [blended_rank(r, d, w) for r in report_rows]
        difference = [(a <= 10) - (b <= 10) for a, b in zip(ranks, original)]
        low, high = bootstrap(difference)
        table.append({"depth": d, "itm_weight": w, "recall@1": recall(ranks, 1), "recall@10": recall(ranks),
                      "change@10": recall(ranks) - recall(original), "low": low, "high": high,
                      "wins": sum(x == 1 for x in difference), "losses": sum(x == -1 for x in difference),
                      "chosen_on_tune": (d, w) == (depth, weight)})
    print(f"{'depth':>6}{'ITM':>6}{'R@1':>7}{'R@10':>7}{'change':>8}{'95% range':>18}{'wins':>6}{'losses':>7}")
    for row in table:
        mark = "  <- chosen on tune" if row["chosen_on_tune"] else ""
        interval = "[{low:+.1f}, {high:+.1f}]".format(**row)
        print(f"{row['depth']:>6}{row['itm_weight']:>6}{row['recall@1']:>7.1f}{row['recall@10']:>7.1f}{row['change@10']:>+8.1f}"
              f"{interval:>18}{row['wins']:>6}{row['losses']:>7}{mark}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = root / "runs" / "rerank" / stamp
    destination.mkdir(parents=True)
    settings = {"seed": SEED, "n_tune": N_TUNE, "n_report": N_REPORT, "depths": DEPTHS, "weights": BLEND_WEIGHTS,
                "chosen": {"depth": depth, "itm_weight": weight}}
    (destination / "report.json").write_text(json.dumps({"settings": settings, "summary": table}, indent=2), encoding="utf-8")
    with (destination / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    torch.save(rows, destination / "scores.pt")
    (destination / "runner_snapshot.py").write_bytes(Path(__file__).read_bytes())
    print(f"\nSaved results to: {destination}")


if __name__ == "__main__":
    main()
