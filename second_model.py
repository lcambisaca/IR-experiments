"""A second search model: does CLIP see what BLIP misses?

Text variants failed because BLIP's errors stay the same however the text is worded. CLIP was
trained on different data, so its mistakes may differ. This encodes all 50,000 photos with CLIP
once, then adds its scores to BLIP's. It uses the gallery photos from caption_gallery.py.

Usage: python second_model.py encode     CLIP image vectors (continues where it stopped)
       python second_model.py test       report the comparison, on the CPU

The CLIP weight is chosen on the tune half and reported on the other half, the same split as
ranking_experiments.py. Each model's scores are standardized per query before being added.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from pathlib import Path
import random
import sys
import time

from PIL import Image
import torch
from torch.nn.functional import normalize

from agentir.cache import load_cache, read_json
from agentir.evaluation import matched_queries
from ranking_experiments import EMBEDDINGS, ROUNDS, compare, summary


SEED = 42
MODEL_ID = "openai/clip-vit-large-patch14"
DEVICE = "mps"
BATCH_SIZE = 64
SAVE_EVERY = 3200
SCORE_BATCH = 128
CAPTION_SHARE = 0.3      # Fixed before the first live run.
CLIP_WEIGHTS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
PHOTOS = "data/gallery_photos"
IMAGE_VECTORS = "data/embeddings/clip_l14_images.pt"
TEXT_VECTORS = "data/embeddings/clip_l14_plugir_text.pt"
OUTPUT = "runs/second_model"


def load_clip(device):
    from transformers import CLIPModel, CLIPProcessor
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    return CLIPModel.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to(device).eval(), processor


def encode_images(root, names):
    path = root / IMAGE_VECTORS
    saved = torch.load(path) if path.is_file() else {"done": 0, "vectors": []}
    model, processor = load_clip(DEVICE)
    started, done = time.perf_counter(), saved["done"]
    print(f"{done} photos encoded, {len(names) - done} to go.", flush=True)
    opened = lambda name: Image.open(root / PHOTOS / name).convert("RGB")
    with ThreadPoolExecutor(6) as pool:
        for start in range(done, len(names), BATCH_SIZE):
            images = list(pool.map(opened, names[start:start + BATCH_SIZE]))
            pixels = processor(images=images, return_tensors="pt").to(DEVICE)
            with torch.inference_mode():
                saved["vectors"].append(normalize(model.get_image_features(**pixels), dim=-1).cpu())
            saved["done"] = start + len(images)
            if saved["done"] % SAVE_EVERY == 0 or saved["done"] == len(names):
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(saved, path)
                print(f"  {saved['done']}/{len(names)} ({time.perf_counter() - started:.0f}s)", flush=True)


def encode_text(root, pairs):
    """CLIP vectors of PlugIR's saved queries; the first entry of each is the caption."""
    path = root / TEXT_VECTORS
    if path.is_file():
        return torch.load(path)
    model, processor = load_clip("cpu")
    texts = [t for _, plugir in pairs for t in plugir["dialog"][:ROUNDS]]
    output = []
    for start in range(0, len(texts), 64):
        inputs = processor(text=texts[start:start + 64], padding=True, truncation=True, return_tensors="pt")
        with torch.inference_mode():
            output.append(normalize(model.get_text_features(**inputs), dim=-1))
        if start % 6400 == 0:
            print(f"  text {start}/{len(texts)}", flush=True)
    vectors = torch.cat(output).view(len(pairs), ROUNDS, -1)
    torch.save(vectors, path)
    return vectors


def standardized(scores):
    return (scores - scores.mean(1, keepdim=True)) / scores.std(1, keepdim=True)


def combined_ranks(blip_queries, clip_queries, blip_images, clip_images, targets, weight):
    """Target ranks [rounds, examples] when both models' standardized scores are added."""
    examples, rounds, _ = blip_queries.shape
    repeated = targets.repeat_interleave(rounds)
    flat_blip, flat_clip = blip_queries.reshape(examples * rounds, -1), clip_queries.reshape(examples * rounds, -1)
    output = []
    for start in range(0, len(flat_blip), SCORE_BATCH):
        scores = 0.0
        if weight < 1:
            scores = scores + (1 - weight) * standardized(normalize(flat_blip[start:start + SCORE_BATCH], dim=-1) @ blip_images.T)
        if weight > 0:
            scores = scores + weight * standardized(normalize(flat_clip[start:start + SCORE_BATCH], dim=-1) @ clip_images.T)
        chosen = scores.gather(1, repeated[start:start + SCORE_BATCH, None])
        output.append((scores > chosen).sum(1) + 1)
    return torch.cat(output).view(examples, rounds).T


def test(root, cache, pairs):
    torch.set_num_threads(4)
    clip_images = torch.cat(torch.load(root / IMAGE_VECTORS)["vectors"])
    clip_text = encode_text(root, pairs)
    plugir = torch.load(root / EMBEDDINGS)["plugir"]
    blip_caption = torch.load(root / EMBEDDINGS)["raw"][:, :1]
    clip_caption = clip_text[:, :1]
    path_to_id = {p: i for i, p in enumerate(cache.paths)}
    targets = torch.tensor([path_to_id[raw["img"]] for raw, _ in pairs])
    order = list(range(len(pairs)))
    random.Random(SEED).shuffle(order)
    tune, report = sorted(order[:len(order) // 2]), sorted(order[len(order) // 2:])
    images = cache.vectors

    def caption_ranks(indices, weight):
        return combined_ranks(blip_caption[indices], clip_caption[indices], images, clip_images, targets[indices], weight)

    def dialogue_ranks(indices, weight, share):
        blip = (1 - share) * plugir[indices] + share * blip_caption[indices]
        clip = (1 - share) * clip_text[indices] + share * clip_caption[indices]
        return combined_ranks(blip, clip, images, clip_images, targets[indices], weight)

    clip_alone = caption_ranks(report, 1.0)[0]
    blip_alone = caption_ranks(report, 0.0)[0]
    deep = (blip_alone > 10) & (blip_alone <= 100)
    print(f"Report half, captions only: BLIP R@10 {100 * (blip_alone <= 10).float().mean():.1f}, CLIP R@10 {100 * (clip_alone <= 10).float().mean():.1f}")
    print(f"BLIP misses the top 10 on {int((blip_alone > 10).sum())} targets; CLIP finds {int(((blip_alone > 10) & (clip_alone <= 10)).sum())} of them.")
    print(f"BLIP ranks {int(deep.sum())} targets at 11-100; CLIP puts {int((deep & (clip_alone <= 10)).sum())} of those in its top 10.")

    best_caption = max(CLIP_WEIGHTS, key=lambda w: float((caption_ranks(tune, w)[0] <= 10).float().mean()))
    objective = lambda ranks: sum(summary(ranks)["recall"][1:]) + sum(summary(ranks)["hits"][1:])
    best_dialogue = max(CLIP_WEIGHTS, key=lambda w: objective(dialogue_ranks(tune, w, CAPTION_SHARE)))
    print(f"Chosen on the tune half: CLIP weight {best_caption} for captions, {best_dialogue} for dialogues.")

    rows = []

    def show(name, ranks, reference):
        s, change = summary(ranks), compare(ranks, reference)[len(ranks) - 1]
        rows.append({"method": name, "recall@10": s["recall"][-1], "hits@10": s["hits"][-1],
                     "recall_change": change["recall"][0], "recall_low": change["recall"][1], "recall_high": change["recall"][2],
                     "hits_change": change["hits"][0], "hits_low": change["hits"][1], "hits_high": change["hits"][2]})
        print(f"{name:<44}R@10 {s['recall'][-1]:5.1f} ({change['recall'][0]:+.1f} [{change['recall'][1]:+.1f}, {change['recall'][2]:+.1f}])  "
              f"H@10 {s['hits'][-1]:5.1f} ({change['hits'][0]:+.1f} [{change['hits'][1]:+.1f}, {change['hits'][2]:+.1f}])", flush=True)

    caption_base = caption_ranks(report, 0.0)
    show("caption, BLIP alone (baseline)", caption_base, caption_base)
    show("caption, CLIP alone", caption_ranks(report, 1.0), caption_base)
    show("caption, BLIP + CLIP", caption_ranks(report, best_caption), caption_base)
    plugir_base = dialogue_ranks(report, 0.0, 0.0)
    show("saved PlugIR, BLIP alone (baseline)", plugir_base, plugir_base)
    show("saved PlugIR + caption, BLIP", dialogue_ranks(report, 0.0, CAPTION_SHARE), plugir_base)
    show("saved PlugIR, BLIP + CLIP", dialogue_ranks(report, best_dialogue, 0.0), plugir_base)
    show("saved PlugIR + caption, BLIP + CLIP", dialogue_ranks(report, best_dialogue, CAPTION_SHARE), plugir_base)

    destination = root / OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination.mkdir(parents=True)
    with (destination / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved results to: {destination}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("encode", "test"):
        raise SystemExit(__doc__)
    root = Path(__file__).resolve().parent
    config = read_json(root / "experiment.json")
    paths = {name: (root / value).resolve() for name, value in config.items()}
    cache = load_cache(paths["cache"], paths["manifest"])
    if mode == "encode":
        encode_images(root, cache.paths)
    else:
        test(root, cache, matched_queries(read_json(paths["baseline_queries"]),
                                          read_json(paths["supplied_queries"]), cache.paths))


if __name__ == "__main__":
    main()
