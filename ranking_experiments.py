"""Ranking experiments that only need the saved image vectors: no photos, no LLM calls.

Open this file in VS Code, check the settings below, then click Run.
Asks whether simple changes to how we score the saved vectors beat our baselines:
    prf            pseudo-relevance feedback: pull the query toward its own top images
    nnn            Nearest Neighbor Normalization: penalize "hub" images that match everything
    caption_turns  caption plus each dialogue turn searched as separate evidence
    plugir_caption PlugIR's current query mixed with the original caption
    plugir_ema     PlugIR's queries so far averaged, recent rounds weighted more
    plugir_turns   PlugIR's current query plus the separate dialogue turns
    plugir_blend   the best PlugIR settings above used together

Settings are chosen on the tune half of the targets; the report half stays untouched and
is the only one reported as a result. Dialogues are VisDial and PlugIR's saved ones, so
this screens ideas cheaply; a real claim still needs the live loop.
"""
from datetime import datetime, timezone
import csv
import itertools
import json
from pathlib import Path
import random

import torch
from torch.nn.functional import normalize

from agentir.cache import load_cache, read_json
from agentir.evaluation import matched_queries, metrics_from_ranks
from agentir.retrieval import BlipRetriever


# SETTINGS
SEED = 42
ROUNDS = 11             # Caption plus ten dialogue turns.
K = 10                  # Recall@K and Hits@K.
DEVICE = "mps"          # Apple GPU; use "cpu" if this machine has none.
TEXT_BATCH_SIZE = 32
SCORE_BATCH_SIZE = 256  # Queries scored against all 50,000 images at once.
BOOTSTRAP_SAMPLES = 2000
EMBEDDINGS = "data/embeddings/visdial_plugir_turns.pt"  # Reused on later runs.

GRIDS = {
    "prf": [{"k": k, "beta": b} for k, b in itertools.product([1, 3, 5, 10, 20], [0.1, 0.2, 0.3, 0.5, 1.0])],
    "nnn": [{"k": k, "alpha": a} for k, a in itertools.product([1, 8, 32, 128], [0.1, 0.25, 0.5, 0.75, 1.0])],
    "caption_turns": [{"weight": w} for w in [0.1, 0.25, 0.5, 1.0, 2.0]],
    "plugir_caption": [{"caption": a} for a in [0.1, 0.2, 0.3, 0.5]],
    "plugir_ema": [{"decay": d} for d in [0.25, 0.5, 0.75, 0.9, 1.0]],
    "plugir_turns": [{"weight": w} for w in [0.1, 0.25, 0.5, 1.0]],
}


def load_vectors(retriever, pairs, path):
    """Text vectors shaped [targets, rounds or turns, 256]; encoded once, then read from disk."""
    if path.is_file():
        return torch.load(path)
    raw_texts = [", ".join(raw["dialog"][:r + 1]) for raw, _ in pairs for r in range(ROUNDS)]
    turn_texts = [text for raw, _ in pairs for text in raw["dialog"][1:ROUNDS]]
    plugir_texts = [text for _, plugir in pairs for text in plugir["dialog"][:ROUNDS]]

    def encode(texts, name):
        output = []
        for start in range(0, len(texts), 2000):
            output.append(retriever.embed_texts(texts[start:start + 2000]))
            print(f"  {name}: {min(start + 2000, len(texts))}/{len(texts)} encoded", flush=True)
        return torch.cat(output)

    n = len(pairs)
    vectors = {"raw": encode(raw_texts, "raw").view(n, ROUNDS, -1),
               "turns": encode(turn_texts, "turns").view(n, ROUNDS - 1, -1),
               "plugir": encode(plugir_texts, "plugir").view(n, ROUNDS, -1)}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(vectors, path)
    return vectors


class Scorer:
    """Target ranks for query vectors, without sorting all 50,000 scores each time."""

    def __init__(self, images, targets):
        self.images, self.targets = images, targets.to(images.device)

    def similarities(self, queries):
        return queries.to(self.images.device) @ self.images.T

    def ranks(self, queries, indices, bias=None):
        """queries: [examples, rounds, 256]; returns one-based ranks [rounds, examples]."""
        examples, rounds, size = queries.shape
        flat = queries.reshape(-1, size)
        targets = self.targets[torch.as_tensor(indices, device=self.images.device)].repeat_interleave(rounds)
        output = []
        for start in range(0, len(flat), SCORE_BATCH_SIZE):
            scores = self.similarities(flat[start:start + SCORE_BATCH_SIZE])
            if bias is not None:
                scores = scores - bias
            batch_targets = targets[start:start + SCORE_BATCH_SIZE]
            chosen = scores.gather(1, batch_targets[:, None])
            output.append(((scores > chosen).sum(1) + 1).cpu())
        return torch.cat(output).view(examples, rounds).T

    def feedback(self, queries, k, beta):
        """Pseudo-relevance feedback: move each query toward the mean of its own top k images."""
        examples, rounds, size = queries.shape
        flat, output = normalize(queries.reshape(-1, size), dim=-1), []
        for start in range(0, len(flat), SCORE_BATCH_SIZE):
            batch = flat[start:start + SCORE_BATCH_SIZE].to(self.images.device)
            top = (batch @ self.images.T).topk(k, dim=1).indices
            output.append(normalize(batch + beta * self.images[top].mean(1), dim=-1).cpu())
        return torch.cat(output).view(examples, rounds, size)

    def hub_bias(self, bank_queries, k, alpha):
        """NNN correction: how strongly each image matches its k closest queries in a bank."""
        scores = torch.cat([self.similarities(bank_queries[start:start + SCORE_BATCH_SIZE])
                            for start in range(0, len(bank_queries), SCORE_BATCH_SIZE)])
        return alpha * scores.topk(min(k, len(scores)), dim=0).values.mean(0)


def ema(plugir, decay):
    """Weighted average of a method's queries so far; decay=0 is only the current round."""
    output, state, total = [], 0, 0
    for r in range(plugir.shape[1]):
        state, total = decay * state + plugir[:, r], decay * total + 1
        output.append(state / total)
    return torch.stack(output, dim=1)


def turns_so_far(turns):
    """Mean of each target's dialogue-turn vectors so far; round 0 has none."""
    zero = torch.zeros_like(turns[:, :1])
    return torch.cat([zero, turns.cumsum(1) / torch.arange(1, turns.shape[1] + 1)[None, :, None]], dim=1)


def summary(ranks):
    rows, bri = metrics_from_ranks(ranks, [K])
    return {"recall": [row["recall_percent"] for row in rows], "hits": [row["hits_percent"] for row in rows], "bri": bri}


def dialogue_objective(ranks):
    """Mean Recall@K and Hits@K over the ten dialogue rounds; tuning data only."""
    s = summary(ranks)
    return (sum(s["recall"][1:]) + sum(s["hits"][1:])) / (2 * (len(s["recall"]) - 1))


def bootstrap(difference, seed=SEED):
    """95% range of a per-example difference, in percentage points."""
    generator = torch.Generator().manual_seed(seed)
    draws = torch.randint(len(difference), (BOOTSTRAP_SAMPLES, len(difference)), generator=generator)
    means = difference.float()[draws].mean(1).sort().values * 100
    return float(means[int(0.025 * BOOTSTRAP_SAMPLES)]), float(means[int(0.975 * BOOTSTRAP_SAMPLES)])


def compare(ranks, reference):
    """Per-metric change against a baseline, using the same report examples."""
    best, reference_best = torch.cummin(ranks, 0).values, torch.cummin(reference, 0).values
    rows = {}
    for r in range(len(ranks)):
        recall = (ranks[r] <= K).int() - (reference[r] <= K).int()
        hits = (best[r] <= K).int() - (reference_best[r] <= K).int()
        rows[r] = {"recall": (float(recall.float().mean() * 100), *bootstrap(recall)),
                   "hits": (float(hits.float().mean() * 100), *bootstrap(hits))}
    return rows


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    root = Path(__file__).resolve().parent
    config = read_json(root / "experiment.json")
    paths = {name: (root / value).resolve() for name, value in config.items()}
    cache = load_cache(paths["cache"], paths["manifest"])
    pairs = matched_queries(read_json(paths["baseline_queries"]),
                            read_json(paths["supplied_queries"]), cache.paths)
    retriever = BlipRetriever(cache, device=DEVICE, batch_size=TEXT_BATCH_SIZE)
    vectors = load_vectors(retriever, pairs, root / EMBEDDINGS)
    path_to_id = {p: i for i, p in enumerate(cache.paths)}
    scorer = Scorer(retriever.images, torch.tensor([path_to_id[raw["img"]] for raw, _ in pairs]))
    raw, turns, plugir = vectors["raw"], vectors["turns"], vectors["plugir"]
    caption = raw[:, :1]

    # Trust nothing below unless the known baselines reproduce on all targets.
    everyone = list(range(len(pairs)))
    print(f"\nBaseline check on all {len(pairs)} targets (expected R@10/H@10 at round 10):")
    for name, data, expected in [("raw dialogue", raw, "59.4/85.0"), ("PlugIR saved", plugir, "74.3/91.5")]:
        s = summary(scorer.ranks(data, everyone))
        print(f"  {name}: {s['recall'][-1]:.1f}/{s['hits'][-1]:.1f} (expected {expected}), BRI {s['bri']:.4f}")
    print(f"  caption R@10: {summary(scorer.ranks(caption, everyone))['recall'][0]:.1f} (expected 71.1)")

    order = everyone[:]
    random.Random(SEED).shuffle(order)
    tune, report = sorted(order[:len(order) // 2]), sorted(order[len(order) // 2:])
    # NNN's bank must not hold the queries it scores: part of tune builds it while tuning.
    bank_part, score_part = tune[:len(tune) // 2], tune[len(tune) // 2:]
    print(f"Split: {len(tune)} targets to choose settings, {len(report)} to report. Seed {SEED}.")

    def best_of(name, grid, evaluate):
        scored = [(evaluate(p), p) for p in grid]
        value, chosen = max(scored, key=lambda item: item[0])
        print(f"  {name}: chose {chosen} (tuning score {value:.2f})", flush=True)
        return chosen

    print("\nChoosing settings on the tune half only:")
    caption_score = lambda ranks: summary(ranks)["recall"][0]
    prf = best_of("prf on caption", GRIDS["prf"], lambda p: caption_score(
        scorer.ranks(scorer.feedback(caption[tune], **p), tune)))
    nnn = best_of("nnn on caption", GRIDS["nnn"], lambda p: caption_score(
        scorer.ranks(caption[score_part], score_part, scorer.hub_bias(caption[bank_part, 0], **p))))
    prf_plugir = best_of("prf on PlugIR", GRIDS["prf"], lambda p: dialogue_objective(
        scorer.ranks(scorer.feedback(plugir[tune], **p), tune)))
    nnn_plugir = best_of("nnn on PlugIR", GRIDS["nnn"], lambda p: dialogue_objective(
        scorer.ranks(plugir[score_part], score_part, scorer.hub_bias(caption[bank_part, 0], **p))))
    with_turns = lambda c, t, w: c + w * turns_so_far(t)
    caption_turns = best_of("caption + turns", GRIDS["caption_turns"], lambda p: dialogue_objective(
        scorer.ranks(with_turns(caption[tune].expand(-1, ROUNDS, -1), turns[tune], p["weight"]), tune)))
    with_caption = lambda q, c, a: (1 - a) * q + a * c
    plugir_caption = best_of("PlugIR + caption", GRIDS["plugir_caption"], lambda p: dialogue_objective(
        scorer.ranks(with_caption(plugir[tune], caption[tune], p["caption"]), tune)))
    plugir_ema = best_of("PlugIR rolling average", GRIDS["plugir_ema"], lambda p: dialogue_objective(
        scorer.ranks(ema(plugir[tune], p["decay"]), tune)))
    plugir_turns = best_of("PlugIR + turns", GRIDS["plugir_turns"], lambda p: dialogue_objective(
        scorer.ranks(with_turns(plugir[tune], turns[tune], p["weight"]), tune)))

    def blend(indices):
        query = ema(plugir[indices], plugir_ema["decay"])
        query = with_caption(query, caption[indices], plugir_caption["caption"])
        return with_turns(query, turns[indices], plugir_turns["weight"])

    # Evaluated once, on targets that played no part in any choice above.
    bank = caption[tune, 0]
    methods = {
        "caption (baseline)": ("caption", scorer.ranks(caption[report], report)),
        "caption + feedback (prf)": ("caption", scorer.ranks(scorer.feedback(caption[report], **prf), report)),
        "caption + hub correction (nnn)": ("caption", scorer.ranks(caption[report], report, scorer.hub_bias(bank, **nnn))),
        "raw dialogue (baseline)": ("raw", scorer.ranks(raw[report], report)),
        "caption + separate turns": ("raw", scorer.ranks(with_turns(
            caption[report].expand(-1, ROUNDS, -1), turns[report], caption_turns["weight"]), report)),
        "PlugIR saved (baseline)": ("plugir", scorer.ranks(plugir[report], report)),
        "PlugIR + feedback (prf)": ("plugir", scorer.ranks(scorer.feedback(plugir[report], **prf_plugir), report)),
        "PlugIR + hub correction (nnn)": ("plugir", scorer.ranks(plugir[report], report, scorer.hub_bias(bank, **nnn_plugir))),
        "PlugIR + caption": ("plugir", scorer.ranks(with_caption(plugir[report], caption[report], plugir_caption["caption"]), report)),
        "PlugIR rolling average": ("plugir", scorer.ranks(ema(plugir[report], plugir_ema["decay"]), report)),
        "PlugIR + separate turns": ("plugir", scorer.ranks(with_turns(plugir[report], turns[report], plugir_turns["weight"]), report)),
        "PlugIR blend": ("plugir", scorer.ranks(blend(report), report)),
    }
    baselines = {"caption": "caption (baseline)", "raw": "raw dialogue (baseline)", "plugir": "PlugIR saved (baseline)"}

    table, per_round = [], []
    print(f"\nResults on the {len(report)} report targets. Change is against the group's baseline, 95% range in brackets.")
    print(f"{'Method':<32}{'R@10 r5':>9}{'H@10 r5':>9}{'R@10 r10':>10}{'H@10 r10':>10}{'BRI':>8}")
    for name, (group, ranks) in methods.items():
        s = summary(ranks)
        changes = compare(ranks, methods[baselines[group]][1])
        for r in range(len(ranks)):
            per_round.append({"method": name, "round": r, "recall@10": s["recall"][r], "hits@10": s["hits"][r],
                              "recall_change": changes[r]["recall"][0], "recall_low": changes[r]["recall"][1], "recall_high": changes[r]["recall"][2],
                              "hits_change": changes[r]["hits"][0], "hits_low": changes[r]["hits"][1], "hits_high": changes[r]["hits"][2]})
        last = len(ranks) - 1
        table.append({"method": name, "baseline": baselines[group], **{f"{m}@10_round{last}": s[m][last] for m in ("recall", "hits")},
                      "recall_change": changes[last]["recall"], "hits_change": changes[last]["hits"], "bri": s["bri"]})
        if last == 0:
            low, high = changes[0]["recall"][1:]
            print(f"{name:<32}{'round 0 only: R@10':>18} {s['recall'][0]:.1f}  change {changes[0]['recall'][0]:+.1f} [{low:+.1f}, {high:+.1f}]")
            continue
        print(f"{name:<32}{s['recall'][5]:>9.1f}{s['hits'][5]:>9.1f}{s['recall'][last]:>10.1f}{s['hits'][last]:>10.1f}{s['bri']:>8.3f}")
        if not name.endswith("(baseline)"):
            for label, metric in [("R@10", "recall"), ("H@10", "hits")]:
                texts = [f"r{r}: {changes[r][metric][0]:+.1f} [{changes[r][metric][1]:+.1f}, {changes[r][metric][2]:+.1f}]" for r in (5, last)]
                print(f"    {label} change  " + "   ".join(texts))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = root / "runs" / "ranking" / stamp
    destination.mkdir(parents=True)
    chosen = {"prf": prf, "nnn": nnn, "prf_plugir": prf_plugir, "nnn_plugir": nnn_plugir, "caption_turns": caption_turns,
              "plugir_caption": plugir_caption, "plugir_ema": plugir_ema, "plugir_turns": plugir_turns}
    (destination / "report.json").write_text(json.dumps(
        {"settings": {"seed": SEED, "tune_targets": len(tune), "report_targets": len(report), "grids": GRIDS, "chosen": chosen},
         "summary": table}, indent=2), encoding="utf-8")
    with (destination / "per_round.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_round[0]))
        writer.writeheader()
        writer.writerows(per_round)
    torch.save({"report": report, "ranks": {name: ranks for name, (_, ranks) in methods.items()}}, destination / "ranks.pt")
    (destination / "runner_snapshot.py").write_bytes(Path(__file__).read_bytes())
    print(f"\nSaved results to: {destination}")


if __name__ == "__main__":
    main()
