"""Caption all 50,000 gallery photos, so a question writer can read the search results.

PlugIR feeds its question writer captions of candidate images, but its caption file is not
public. Every photo is captioned here by one model in the same way, and the target's caption
is treated like any other, so no photo gets special treatment.

Usage: python caption_gallery.py download     photos into data/gallery_photos/ (about 8 GB)
       python caption_gallery.py time         seconds per photo on 64 photos; saves nothing
       python caption_gallery.py caption      captions into data/gallery_captions.json
Both long steps continue where they stopped.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

from PIL import Image
import torch

from agentir.cache import load_cache, read_json
from rerank_experiment import fetch


MODEL_ID = "Salesforce/blip-image-captioning-large"
DEVICE = "mps"
BATCH_SIZE = 16
DOWNLOAD_THREADS = 16
SAVE_EVERY = 1600        # Photos between saves.
MAX_NEW_TOKENS = 30
PHOTOS = "data/gallery_photos"
STORE = "data/gallery_captions.json"


def caption_batch(model, processor, paths):
    images = [Image.open(p).convert("RGB") for p in paths]
    inputs = processor(images=images, return_tensors="pt").to(DEVICE)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    return [text.strip() for text in processor.batch_decode(output, skip_special_tokens=True)]


def load_model():
    from transformers import BlipForConditionalGeneration, BlipProcessor
    processor = BlipProcessor.from_pretrained(MODEL_ID)
    return BlipForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to(DEVICE).eval(), processor


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("download", "time", "caption"):
        raise SystemExit(__doc__)
    root = Path(__file__).resolve().parent
    config = read_json(root / "experiment.json")
    cache = load_cache((root / config["cache"]).resolve(), (root / config["manifest"]).resolve())
    photos = root / PHOTOS

    if mode == "download":
        started, failed = time.perf_counter(), []

        def get(name):
            for _ in range(4):
                try:
                    return fetch(name, photos)
                except Exception:
                    time.sleep(2)
            failed.append(name)

        with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
            for done, _ in enumerate(pool.map(get, cache.paths), 1):
                if done % 2000 == 0:
                    print(f"  {done}/{len(cache.paths)} photos ({time.perf_counter() - started:.0f}s)", flush=True)
        print(f"Done; {len(failed)} failed: {failed[:5]}")
        return

    model, processor = load_model()
    if mode == "time":
        names = cache.paths[:64]
        with ThreadPoolExecutor(8) as pool:
            files = list(pool.map(lambda name: fetch(name, photos), names))
        started = time.perf_counter()
        results = []
        for start in range(0, len(files), BATCH_SIZE):
            results += caption_batch(model, processor, files[start:start + BATCH_SIZE])
        seconds = (time.perf_counter() - started) / len(files)
        print(f"{seconds:.2f} s per photo; 50,000 photos would take {seconds * 50000 / 3600:.1f} hours")
        print("\n".join(results[:8]))
        return

    store_path = root / STORE
    store = read_json(store_path) if store_path.is_file() else {}
    missing = [name for name in cache.paths if name not in store]
    print(f"{len(store)} captioned, {len(missing)} to go.", flush=True)
    started = time.perf_counter()
    for start in range(0, len(missing), BATCH_SIZE):
        names = missing[start:start + BATCH_SIZE]
        store.update(zip(names, caption_batch(model, processor, [photos / name for name in names])))
        done = start + len(names)
        if done % SAVE_EVERY == 0 or done == len(missing):
            store_path.write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")
            print(f"  {done}/{len(missing)} ({time.perf_counter() - started:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
