"""Matched-target comparison of two live question-selection runs (see results/retrieval_selector/PROTOCOL.md).

    PYTHONPATH=src python scripts/compare_selectors.py <run_folder_A> <run_folder_B> [--out file.json] [--rounds 11]

A run folder is runs/live_upstream/<id> (it holds dialogues/*.json). Only targets complete in both runs are
compared. Differences are B minus A, with paired bootstrap 95% CIs that resample whole target
conversations (5,000 resamples, seed 42). Reads saved checkpoints only: no models, no GPU.
"""
import argparse
import json
from pathlib import Path
import random
import statistics

BOOT, SEED = 5000, 42


def load(folder, rounds):
    runs = {}
    for path in sorted((Path(folder) / "dialogues").glob("*.json")):
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("status") == "complete" and len(state["states"]) >= rounds:
            runs[state["identity"]["target"]] = state
    return runs


def bootstrap(values, rng):
    """Mean and 95% CI (percentage points) of per-target values, resampling targets."""
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOT))
    return [round(100 * sum(values) / n, 1), round(100 * means[int(.025 * BOOT)], 1), round(100 * means[int(.975 * BOOT)], 1)]


def describe(ranks, states):
    """Per-method metrics from per-target rank lists (round 0 = caption only)."""
    rounds = len(next(iter(ranks.values())))
    pct = lambda xs: round(100 * sum(xs) / len(xs), 1)
    hit = {t: [r <= 10 for r in rs] for t, rs in ranks.items()}
    found_by = {t: [any(h[:i + 1]) for i in range(rounds)] for t, h in hit.items()}
    out = {"recall@10_by_round": [pct([h[i] for h in hit.values()]) for i in range(rounds)],
           "hits@10_cumulative_by_round": [pct([f[i] for f in found_by.values()]) for i in range(rounds)],
           "recall@1_final": pct([rs[-1] <= 1 for rs in ranks.values()]),
           "median_rank_final": statistics.median(rs[-1] for rs in ranks.values()),
           # Discovered: not in the top 10 at round 0, in it at some later round. Lost: in the top 10 at
           # some round but not at the final round.
           "newly_discovered": sum(not h[0] and any(h[1:]) for h in hit.values()),
           "subsequently_lost": sum(any(h) and not h[-1] for h in hit.values()),
           "n_targets": len(ranks)}
    seconds = [sum(s.get("seconds", 0) for s in st["states"][1:rounds]) for st in states.values()]
    if any(seconds):
        out["seconds_per_target"] = {"mean": round(statistics.mean(seconds), 1), "median": round(statistics.median(seconds), 1)}
    selections = [s["selection"] for st in states.values() for s in st["states"][1:rounds] if s.get("selection")]
    if selections:
        cost = lambda key: sum(s.get("cost", {}).get(key, 0) for s in selections)
        both = [s for s in selections if s["candidates"] and all("retrieval" in c for c in s["candidates"])]
        out["selection"] = {
            "rounds": len(selections),
            "fallback_rate": pct([s["fallback_to_plugir"] for s in selections]),
            "factual_candidates_per_round": round(statistics.mean(len(s["candidates"]) for s in selections), 2),
            "per_target": {key: round(cost(key) / len(states), 1) for key in
                           ("vlm_answers", "simulations", "searches", "simulated_llm_calls", "simulated_llm_new",
                            "vlm_seconds", "simulation_seconds", "seconds")},
        }
        if both:  # Same photos and answers: how often the two scores would pick the same question.
            top = lambda s, key: max(s["candidates"], key=lambda c: c[key])["question"]
            out["selection"]["entropy_and_retrieval_agree"] = pct([top(s, "entropy") == top(s, "retrieval") for s in both])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--rounds", type=int, default=11, help="states compared: caption plus rounds")
    parser.add_argument("--out")
    args = parser.parse_args()
    A, B = load(args.a, args.rounds), load(args.b, args.rounds)
    targets = sorted(set(A) & set(B))
    if not targets:
        raise SystemExit("No target is complete in both runs.")
    labels = [json.loads((Path(f) / "identity.json").read_text()).get("selection", "plugir_kl") +
              "+" + json.loads((Path(f) / "identity.json").read_text()).get("search", "rewrite") for f in (args.a, args.b)]
    rank = lambda runs: {t: [s["target_rank"] for s in runs[t]["states"][:args.rounds]] for t in targets}
    ra, rb = rank(A), rank(B)
    rng = random.Random(SEED)
    diff = lambda f: bootstrap([f(rb[t]) - f(ra[t]) for t in targets], rng)
    report = {"a": {"folder": args.a, "label": labels[0]}, "b": {"folder": args.b, "label": labels[1]},
              "targets": len(targets), "only_in_a": len(set(A) - set(B)), "only_in_b": len(set(B) - set(A)),
              "method_a": describe(ra, {t: A[t] for t in targets}),
              "method_b": describe(rb, {t: B[t] for t in targets}),
              "b_minus_a": {"recall@10_final": diff(lambda rs: rs[-1] <= 10),
                            "hits@10_final": diff(lambda rs: any(r <= 10 for r in rs)),
                            "recall@10_mean_rounds_1_on": diff(lambda rs: sum(r <= 10 for r in rs[1:]) / len(rs[1:])),
                            "recall@1_final": diff(lambda rs: rs[-1] <= 1)},
              "found_only_by_b": sum(any(r <= 10 for r in rb[t]) and not any(r <= 10 for r in ra[t]) for t in targets),
              "found_only_by_a": sum(any(r <= 10 for r in ra[t]) and not any(r <= 10 for r in rb[t]) for t in targets),
              "bootstrap": {"resamples": BOOT, "seed": SEED, "unit": "target conversation"}}
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
