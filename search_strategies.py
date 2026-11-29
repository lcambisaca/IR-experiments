"""Search strategies: which kind of extra searches gives the best "best of 6"?

Open this file in VS Code, check the settings below, then click Run.
Tests the strategies our mentor proposed (Nov 2) on the same captions as
paraphrase_experiment.py: for each caption, the original plus 5 variants from
Qwen, each searched against all 50,000 saved image vectors.

Strategies:
    paraphrase  same meaning, different words (reuses paraphrase_experiment.py output)
    focus       same scene, a different main subject in each variant
    split       short single-focus queries, one part of the scene each
    details     same subject, a different set of highlighted details in each variant
    mix         2 focus + 2 split + 1 details, taken from the variants above (no new calls)

Requires the Ollama app running locally with qwen3:4b pulled (see paraphrase_experiment.py).
Variants are saved under data/strategies/ and reused on later runs.
"""
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import time
import urllib.request

import torch

from agentir.cache import load_cache, read_json
from agentir.evaluation import matched_queries
from agentir.retrieval import BlipRetriever, ranks_for_targets


# SETTINGS: keep N_EXAMPLES and SEED equal to paraphrase_experiment.py so the samples match.
N_EXAMPLES = 500        # Random captions from the 2,064 matched targets; None for all.
SEED = 42
N_VARIANTS = 5
MODEL = "qwen3:4b"
TEMPERATURE = 0.7
MAX_ATTEMPTS = 3        # Retries when variants repeat the original caption word for word.
STRATEGIES = ["paraphrase", "focus", "split", "details", "mix"]
DEVICE = "cpu"
CPU_THREADS = 4
OLLAMA_URL = "http://localhost:11434/api/chat"
PARAPHRASE_STORE = "data/paraphrases/qwen3_4b_537c09a0d7ba.json"  # From paraphrase_experiment.py.

PROMPTS = {
    # Asking for the subjects first stops the small model from repeating the caption (it did 79% of the time).
    "focus": (
        "You help an image search engine. Given a short photo description, imagine the photo. "
        "First list {n} different things visible in it (objects, people, animals, parts of things, "
        "the place, the background) in 'subjects'. Then, in 'queries', write one new photo caption "
        "per subject that starts with that subject, written like a normal third-person photo "
        "caption (never 'I'). Example: 'a ginger cat sleeping in a busy street, people in the "
        "background' -> 'a man and woman standing in a busy street with a ginger cat in front of "
        "them'. Keep every fact and never contradict one; you may add things that are surely in "
        "such a photo. Each caption must differ from the original description. At most 25 words each."
    ),
    "split": (
        "You turn an image description into search queries for an image search engine. Write "
        "exactly {n} short queries. Each query describes ONE part of the scene (one object, person "
        "or animal, or one relationship between two things) as a short photo caption of 4 to 12 "
        "words. Example: 'a ginger cat sleeping in a busy street, people in the background' -> "
        "'a ginger cat in the street', 'people in a busy street', 'a cat sleeping on the ground'. "
        "Together the queries cover the whole description. Use only facts from the description and "
        "add nothing new. If there are fewer than {n} parts, combine two parts in the extra queries."
    ),
    # One named field per kind of detail; with a plain list the model repeated the caption 90% of the time.
    "details": (
        "You help an image search engine. Given a short photo description, imagine the photo and "
        "write 5 new, fuller photo captions of it, each keeping the main subject and adding one kind "
        "of detail: 'colors' adds colors and materials, 'setting' adds the place, 'action' adds what "
        "is happening or the state of things, 'count' adds how many things there are and where, "
        "'background' adds what is behind. Add only details that are very likely true; never change "
        "or contradict a fact. Write full captions, not labels. At most 25 words each."
    ),
}
DETAIL_KEYS = ["colors", "setting", "action", "count", "background"]
USER_MESSAGE = 'Photo description: "{caption}"'
MIX = [("focus", 0), ("focus", 1), ("split", 0), ("split", 1), ("details", 0)]


def ask_model(strategy, caption, attempt=0):
    """One local Ollama request returning exactly N_VARIANTS strings, or None."""
    array = {"type": "array", "items": {"type": "string"}, "minItems": N_VARIANTS, "maxItems": N_VARIANTS}
    fields = {"focus": {"subjects": array, "queries": array},
              "details": {key: {"type": "string"} for key in DETAIL_KEYS}}.get(strategy, {"queries": array})
    schema = {"type": "object", "required": list(fields), "properties": fields}
    body = {"model": MODEL, "think": False, "stream": False, "format": schema,
            "options": {"temperature": TEMPERATURE, "seed": SEED + attempt},
            "messages": [{"role": "system", "content": PROMPTS[strategy].format(n=N_VARIANTS)},
                         {"role": "user", "content": USER_MESSAGE.format(caption=caption)}]}
    request = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            answer = json.loads(json.load(response)["message"]["content"])
        items = [answer[key] for key in DETAIL_KEYS] if strategy == "details" else answer["queries"]
    except Exception as error:  # Local model: a failed attempt costs nothing, so we retry.
        print(f"  attempt {attempt + 1} failed: {error}", flush=True)
        return None
    items = [s.strip() for s in items if isinstance(s, str) and s.strip()]
    return items if len(items) == N_VARIANTS else None


def normalize_text(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def copies(caption, items):
    """How many variants just repeat the original caption (the small model often does this)."""
    return sum(normalize_text(item) == normalize_text(caption) for item in items)


def generate(strategy, captions, store_path):
    """Reuse saved variants; ask the model only for captions not yet stored.
    Up to MAX_ATTEMPTS tries per caption, keeping the answer with the fewest copies of the original.
    """
    store = read_json(store_path) if store_path.is_file() else {}
    missing = [c for c in dict.fromkeys(captions) if c not in store]
    print(f"{strategy}: {len(captions) - len(missing)} reused, {len(missing)} to generate with {MODEL}.")
    started = time.perf_counter()
    for i, caption in enumerate(missing, 1):
        best = None
        for attempt in range(MAX_ATTEMPTS):
            items = ask_model(strategy, caption, attempt)
            if items and (best is None or copies(caption, items) < copies(caption, best)):
                best = items
            if best and copies(caption, best) == 0:
                break
        store[caption] = best
        store_path.parent.mkdir(parents=True, exist_ok=True)
        store_path.write_text(json.dumps(store, indent=2, ensure_ascii=False), encoding="utf-8")
        if i % 10 == 0 or i == len(missing):
            print(f"  {i}/{len(missing)} generated ({time.perf_counter() - started:.0f}s)", flush=True)
    return store


def unload_model():
    """Free Qwen's memory before searching (a full run once filled the disk with swap)."""
    body = json.dumps({"model": MODEL, "keep_alive": 0}).encode()
    try:
        urllib.request.urlopen(urllib.request.Request(OLLAMA_URL.replace("chat", "generate"), data=body), timeout=30)
    except Exception:
        pass


def recall(ranks, k):
    return 100 * sum(r <= k for r in ranks) / len(ranks)


def score_example(retriever, texts, target_id):
    """Ranks and pool statistics for one caption searched with the original plus its variants."""
    scores = retriever.embed_texts(texts) @ retriever.images.T
    ranks = ranks_for_targets(scores, [target_id] * len(texts)).tolist()
    top10 = scores.topk(10, dim=1).indices
    pool = set(top10.flatten().tolist())
    original_top = set(top10[0].tolist())
    return {
        "original_rank": ranks[0], "variant_ranks": ranks[1:], "best_rank": min(ranks),
        # Pool = every image shown by the six top-10 lists; at most 60.
        "pool_size": len(pool),
        # How many of a variant's top 10 the original did not already show (0 = adds nothing).
        "new_images": [len(set(row.tolist()) - original_top) for row in top10[1:]],
        # Simple label-free merges from the mentor's email: sort images by max or by mean score.
        "max_score_rank": int(ranks_for_targets(scores.max(0, keepdim=True).values, [target_id])[0]),
        "mean_score_rank": int(ranks_for_targets(scores.mean(0, keepdim=True), [target_id])[0]),
    }


def main():
    root = Path(__file__).resolve().parent
    config = read_json(root / "experiment.json")
    paths = {name: (root / value).resolve() for name, value in config.items()}
    cache = load_cache(paths["cache"], paths["manifest"])
    pairs = matched_queries(read_json(paths["baseline_queries"]),
                            read_json(paths["supplied_queries"]), cache.paths)
    indices = sorted(random.Random(SEED).sample(range(len(pairs)), N_EXAMPLES)) if N_EXAMPLES else list(range(len(pairs)))
    examples = [(i, pairs[i][0]["dialog"][0], pairs[i][0]["img"]) for i in indices]
    captions = [caption for _, caption, _ in examples]
    print(f"Evaluating {len(examples)}/{len(pairs)} captions against {len(cache.paths):,} images.")

    stores = {"paraphrase": read_json(root / PARAPHRASE_STORE)}
    store_files = {"paraphrase": PARAPHRASE_STORE}
    for strategy, prompt in PROMPTS.items():
        if strategy in STRATEGIES or ("mix" in STRATEGIES and any(s == strategy for s, _ in MIX)):
            prompt_id = hashlib.sha256(json.dumps([prompt, USER_MESSAGE, N_VARIANTS, TEMPERATURE, SEED, MAX_ATTEMPTS]).encode()).hexdigest()[:12]
            store_path = root / "data" / "strategies" / f"{strategy}_{MODEL.replace(':', '_')}_{prompt_id}.json"
            stores[strategy] = generate(strategy, captions, store_path)
            store_files[strategy] = str(store_path.relative_to(root))
    unload_model()

    def variants(strategy, caption):
        if strategy == "mix":
            picked = [(stores[s].get(caption) or [None] * N_VARIANTS)[j] for s, j in MIX]
            return picked if all(picked) else []
        return stores[strategy].get(caption) or []

    retriever = BlipRetriever(cache, device=DEVICE, threads=CPU_THREADS)
    path_to_id = {p: i for i, p in enumerate(cache.paths)}
    rows, table = [], []
    for strategy in STRATEGIES:
        results = []
        for index, caption, target in examples:
            found = variants(strategy, caption)
            if not found:
                continue  # Failed generation: left out for this strategy only, and counted below.
            results.append({"strategy": strategy, "example_index": index, "target": target,
                            "original": caption, "variants": found,
                            **score_example(retriever, [caption, *found], path_to_id[target])})
        rows += results
        original = [r["original_rank"] for r in results]
        table.append({
            "strategy": strategy, "examples": len(results),
            "original R@10": recall(original, 10),
            "single variant R@10": statistics.mean(
                recall([r["variant_ranks"][j] for r in results], 10) for j in range(N_VARIANTS)),
            "best of 6 R@10 (oracle*)": recall([r["best_rank"] for r in results], 10),
            # Fair control: the original caption allowed to show as many images as the pool holds.
            "original R@pool (control)": 100 * sum(r["original_rank"] <= r["pool_size"] for r in results) / len(results),
            "avg pool size": statistics.mean(r["pool_size"] for r in results),
            "avg new images per variant": statistics.mean(n for r in results for n in r["new_images"]),
            "% variants copying original": 100 * sum(copies(r["original"], r["variants"]) for r in results) / (N_VARIANTS * len(results)),
            "max-score merge R@10": recall([r["max_score_rank"] for r in results], 10),
            # Examples the merge gets into the top 10 that the original misses, and the reverse.
            "max-score merge wins": sum(r["max_score_rank"] <= 10 < r["original_rank"] for r in results),
            "max-score merge losses": sum(r["original_rank"] <= 10 < r["max_score_rank"] for r in results),
            "mean-score merge R@10": recall([r["mean_score_rank"] for r in results], 10),
            "mean-score merge wins": sum(r["mean_score_rank"] <= 10 < r["original_rank"] for r in results),
            "mean-score merge losses": sum(r["original_rank"] <= 10 < r["mean_score_rank"] for r in results),
            "rescued": sum(r["original_rank"] > 10 and r["best_rank"] <= 10 for r in results),
            "lost": sum(r["original_rank"] <= 10 and min(r["variant_ranks"]) > 10 for r in results),
        })

    columns = list(table[0])[2:]
    print(f"\n{'':<34}" + "".join(f"{s:>11}" for s in STRATEGIES))
    for column in columns:
        print(f"{column:<34}" + "".join(f"{row[column]:>11.1f}" for row in table))
    print(f"{'examples (failed generations dropped)':<34}" + "".join(f"{row['examples']:>11}" for row in table))
    print("* Oracle: picks the best of the 6 searches using the known target; an upper bound, not a method.")
    print("  Compare it with 'original R@pool': the original caption shown as many images as the pool holds.")
    print("  rescued = original missed the top 10 but a variant hit; lost = original hit but every variant missed.")
    example = next((r for r in rows if r["strategy"] == STRATEGIES[1]), None) if len(STRATEGIES) > 1 else None
    if example:
        print(f"\nExample caption: {example['original']}")
        for strategy in STRATEGIES:
            for text in variants(strategy, example["original"])[:2]:
                print(f"  {strategy:<11} {text}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = root / "runs" / "strategies" / stamp
    destination.mkdir(parents=True)
    settings = {"n_examples": len(examples), "seed": SEED, "model": MODEL, "temperature": TEMPERATURE,
                "n_variants": N_VARIANTS, "max_attempts": MAX_ATTEMPTS, "strategies": STRATEGIES, "prompts": PROMPTS, "mix": MIX,
                "variant_stores": store_files, "cache": cache.report}
    (destination / "report.json").write_text(json.dumps(
        {"settings": settings, "summary": table, "examples": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, data in [("summary.csv", table), ("per_example.csv", rows)]:
        with (destination / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v
                              for k, v in row.items()} for row in data)
    (destination / "runner_snapshot.py").write_bytes(Path(__file__).read_bytes())
    print(f"\nSaved results to: {destination}")


if __name__ == "__main__":
    main()
