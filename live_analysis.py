"""Try the replay ideas on finished live dialogues: no photos, no LLM calls.

Usage: python live_analysis.py [dialogue store]
Each setting comes from the replay runs, so nothing here is tuned on live results. Several
ideas are compared on about 100 targets without correction, so this only suggests what to
test next. Unlike replay, the turns and rewrites here come from one conversation, so
combining them is something a real system could do.
"""
from pathlib import Path
import random
import sys

import torch

from agentir.cache import load_cache, read_json
from agentir.evaluation import matched_queries
from agentir.retrieval import BlipRetriever
from ranking_experiments import Scorer, compare, ema, summary, turns_so_far
from replay_experiments import NO_ANSWER, encode_short, reserved_ranks


SEED = 42
ROUNDS = 11
CAPTION_SHARE = 0.3      # Fixed before the first live run.
TURN_WEIGHT = 0.25       # Chosen on the replay tune half.
TURN_ONLY_WEIGHT = 0.5   # Chosen on the replay tune half.
AVERAGE_DECAY = 0.5      # Chosen on the replay tune half.
RESERVED = (0.5, 1)      # Chosen on the replay tune half: caption share, slots.
DEFAULT_STORE = "data/live/qwen3_4b_qwen25vl_3b_no_candidates.json"


def main():
    root = Path(__file__).resolve().parent
    config = read_json(root / "experiment.json")
    paths = {name: (root / value).resolve() for name, value in config.items()}
    cache = load_cache(paths["cache"], paths["manifest"])
    pairs = matched_queries(read_json(paths["baseline_queries"]),
                            read_json(paths["supplied_queries"]), cache.paths)
    retriever = BlipRetriever(cache, device="cpu", threads=3)
    path_to_id = {p: i for i, p in enumerate(cache.paths)}
    store_name = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_STORE
    store = read_json(root / store_name)
    keys = list(store)
    rows = [store[k] for k in keys]
    n = len(rows)
    print(f"{store_name}: {n} conversations.")
    scorer = Scorer(retriever.images, torch.tensor([path_to_id[r["target"]] for r in rows]))
    indices = list(range(n))

    embed = lambda texts: retriever.embed_texts(texts)
    live = embed([q for r in rows for q in r["queries"]]).view(n, ROUNDS, -1)
    turns = embed([f"{q} {a}" for r in rows for q, a in r["turns"]]).view(n, ROUNDS - 1, -1)
    questions = embed([q for r in rows for q, _ in r["turns"]]).view(n, ROUNDS - 1, -1)
    short = encode_short(retriever, [q for r in rows for q in r["queries"]]).view(n, ROUNDS, -1)
    no = torch.tensor([[bool(NO_ANSWER.match(a.strip().lower())) for _, a in r["turns"]] for r in rows])[:, :, None]
    caption = live[:, :1]
    mix = lambda query, share=CAPTION_SHARE: (1 - share) * query + share * caption
    subtracted = turns * ~no - questions * no
    print(f"{100 * no.float().mean():.1f}% of answers are a plain no.")

    baseline = scorer.ranks(live, indices)
    methods = {
        "live rewrite (baseline)": baseline,
        f"rewrite + {CAPTION_SHARE} caption": scorer.ranks(mix(live), indices),
        "short rewrite + caption": scorer.ranks(mix(short), indices),
        "rolling average + caption": scorer.ranks(mix(ema(live, AVERAGE_DECAY)), indices),
        "rewrite + caption + turns": scorer.ranks(mix(live) + TURN_WEIGHT * turns_so_far(turns), indices),
        "rewrite + caption + turns, no subtracted": scorer.ranks(mix(live) + TURN_WEIGHT * turns_so_far(subtracted), indices),
        "caption + turns (no rewriting at all)": scorer.ranks(caption + TURN_ONLY_WEIGHT * turns_so_far(turns), indices),
        "caption + turns, no subtracted": scorer.ranks(caption + TURN_ONLY_WEIGHT * turns_so_far(subtracted), indices),
        f"reserved slots {RESERVED}": reserved_ranks(scorer, mix(live, RESERVED[0]), live, RESERVED[1], indices),
    }
    print(f"\n{'Method':<44}{'R@10 r5':>8}{'H@10 r5':>8}{'R@10 r10':>9}{'H@10 r10':>9}   change at round 10")
    for name, ranks in methods.items():
        s, change = summary(ranks), compare(ranks, baseline)[ROUNDS - 1]
        print(f"{name:<44}{s['recall'][5]:>8.1f}{s['hits'][5]:>8.1f}{s['recall'][-1]:>9.1f}{s['hits'][-1]:>9.1f}"
              f"   R {change['recall'][0]:+.1f} [{change['recall'][1]:+.1f}, {change['recall'][2]:+.1f}]"
              f"  H {change['hits'][0]:+.1f} [{change['hits'][1]:+.1f}, {change['hits'][2]:+.1f}]")


if __name__ == "__main__":
    main()
