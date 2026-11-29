"""More ranking ideas screened on saved dialogues: no photos, no LLM calls.

Open this file in VS Code, check the settings below, then click Run.
    reserved_slots  show mostly the mixed search, with a few slots kept for PlugIR's own top images
    short_query     cut PlugIR's query to BLIP's training length before mixing in the caption
    average_mix     PlugIR's queries averaged over rounds, then the caption mixed in
    no_answers      caption plus VisDial turns, where a "no" answer is dropped or subtracted

Settings are chosen on the tune half and reported on the other half, the same split as
ranking_experiments.py. Replay only screens ideas; a real claim still needs live conversations.
"""
from datetime import datetime, timezone
import csv
import itertools
from pathlib import Path
import random
import re

import torch
from torch.nn.functional import normalize

from agentir.cache import load_cache, read_json
from agentir.evaluation import matched_queries
from agentir.retrieval import BlipRetriever
from ranking_experiments import EMBEDDINGS, ROUNDS, Scorer, compare, dialogue_objective, ema, summary, turns_so_far


# SETTINGS
SEED = 42
DEVICE = "cpu"
CPU_THREADS = 3         # Leaves room for whatever else is running.
SHORT_TOKENS = 35       # The caption length BLIP was trained with.
EXTRA_EMBEDDINGS = "data/embeddings/short_queries_and_questions.pt"
NO_ANSWER = re.compile(r"^(no|nope|not)\b")

SLOT_GRID = list(itertools.product([0.3, 0.5], [1, 2, 3, 5]))
SHORT_GRID = [0.0, 0.1, 0.2, 0.3, 0.5]
AVERAGE_GRID = list(itertools.product([0.5, 0.75, 0.9], [0.1, 0.2, 0.3, 0.5]))
TURN_WEIGHTS = [0.05, 0.1, 0.25, 0.5, 1.0]


def split_turn(turn):
    """A VisDial turn holds 'question? answer'."""
    question, _, reply = turn.partition("? ")
    return question + "?", reply


def encode_short(retriever, texts):
    """BLIP text vectors with the query cut to SHORT_TOKENS, in the saved vectors' space."""
    output = []
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            inputs = retriever.processor(text=texts[start:start + 32], padding=True, truncation=True,
                                         max_length=SHORT_TOKENS, return_tensors="pt").to(retriever.device)
            hidden = retriever.model.text_encoder(**inputs, return_dict=True).last_hidden_state
            output.append(normalize(retriever.model.text_proj(hidden[:, 0, :]), dim=-1).cpu())
            if start % 3200 == 0:
                print(f"  short queries: {start}/{len(texts)}", flush=True)
    return torch.cat(output)


def load_extra(retriever, pairs, path):
    """Vectors for shortened PlugIR queries and for the questions alone; encoded once."""
    if path.is_file():
        return torch.load(path)
    n = len(pairs)
    short = encode_short(retriever, [t for _, plugir in pairs for t in plugir["dialog"][:ROUNDS]]).view(n, ROUNDS, -1)
    questions = [split_turn(t)[0] for raw, _ in pairs for t in raw["dialog"][1:ROUNDS]]
    output = []
    for start in range(0, len(questions), 2000):
        output.append(retriever.embed_texts(questions[start:start + 2000]))
        print(f"  questions: {start + 2000}/{len(questions)}", flush=True)
    extra = {"short": short, "questions": torch.cat(output).view(n, ROUNDS - 1, -1)}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(extra, path)
    return extra


def reserved_ranks(scorer, mixed, own, slots, indices):
    """Top 10 shown = mixed search's top (10 - slots), then the unmixed search's best new images.
    Returns 1 when the target is shown and 11 when not, so only Recall@10 and Hits@10 are valid.
    """
    examples, rounds, size = mixed.shape
    targets = scorer.targets[torch.as_tensor(indices)].repeat_interleave(rounds).tolist()
    flat_mixed, flat_own = mixed.reshape(-1, size), own.reshape(-1, size)
    shown = []
    for start in range(0, len(flat_mixed), 256):
        top_mixed = scorer.similarities(flat_mixed[start:start + 256]).topk(10, dim=1).indices.tolist()
        top_own = scorer.similarities(flat_own[start:start + 256]).topk(10, dim=1).indices.tolist()
        for a, b, target in zip(top_mixed, top_own, targets[start:start + 256]):
            kept = a[:10 - slots]
            kept += [i for i in b if i not in kept][:slots]
            shown.append(1 if target in kept else 11)
    return torch.tensor(shown).view(examples, rounds).T


def main():
    root = Path(__file__).resolve().parent
    torch.manual_seed(SEED)
    config = read_json(root / "experiment.json")
    paths = {name: (root / value).resolve() for name, value in config.items()}
    cache = load_cache(paths["cache"], paths["manifest"])
    pairs = matched_queries(read_json(paths["baseline_queries"]),
                            read_json(paths["supplied_queries"]), cache.paths)
    retriever = BlipRetriever(cache, device=DEVICE, threads=CPU_THREADS)
    vectors = torch.load(root / EMBEDDINGS)
    extra = load_extra(retriever, pairs, root / EXTRA_EMBEDDINGS)
    path_to_id = {p: i for i, p in enumerate(cache.paths)}
    scorer = Scorer(retriever.images, torch.tensor([path_to_id[raw["img"]] for raw, _ in pairs]))
    raw, turns, plugir = vectors["raw"], vectors["turns"], vectors["plugir"]
    caption, short, questions = raw[:, :1], extra["short"], extra["questions"]

    order = list(range(len(pairs)))
    random.Random(SEED).shuffle(order)
    tune, report = sorted(order[:len(order) // 2]), sorted(order[len(order) // 2:])
    no_mask = torch.tensor([[bool(NO_ANSWER.match(split_turn(t)[1].strip().lower())) for t in pair[0]["dialog"][1:ROUNDS]] for pair in pairs])

    mix = lambda query, c, a: (1 - a) * query + a * c

    def no_query(indices, weight, mode):
        """Caption plus turns; "no" turns are dropped or replaced by minus the question."""
        keep = ~no_mask[indices][:, :, None]
        evidence = turns[indices] * keep
        if mode == "subtract":
            evidence = evidence - questions[indices] * ~keep
        return caption[indices] + weight * turns_so_far(evidence)

    def best(name, grid, evaluate):
        value, chosen = max(((evaluate(p), p) for p in grid), key=lambda item: item[0])
        print(f"  {name}: chose {chosen} (tuning score {value:.2f})", flush=True)
        return chosen

    print("Choosing settings on the tune half only:")
    slots = best("reserved slots", SLOT_GRID, lambda p: dialogue_objective(reserved_ranks(
        scorer, mix(plugir[tune], caption[tune], p[0]), plugir[tune], p[1], tune)))
    short_mix = best("short query + caption", SHORT_GRID, lambda a: dialogue_objective(
        scorer.ranks(mix(short[tune], caption[tune], a), tune)))
    average = best("rolling average + caption", AVERAGE_GRID, lambda p: dialogue_objective(
        scorer.ranks(mix(ema(plugir[tune], p[0]), caption[tune], p[1]), tune)))
    everyone = best("all turns", TURN_WEIGHTS, lambda w: dialogue_objective(
        scorer.ranks(caption[tune] + w * turns_so_far(turns[tune]), tune)))
    dropped = best("drop no", TURN_WEIGHTS, lambda w: dialogue_objective(scorer.ranks(no_query(tune, w, "drop"), tune)))
    subtracted = best("subtract no", TURN_WEIGHTS, lambda w: dialogue_objective(scorer.ranks(no_query(tune, w, "subtract"), tune)))

    fixed_mix = mix(plugir[report], caption[report], 0.3)
    baseline = scorer.ranks(plugir[report], report)
    caption_base = scorer.ranks(caption[report].expand(-1, ROUNDS, -1), report)
    methods = {
        "PlugIR saved (baseline)": (baseline, baseline),
        "PlugIR + 0.3 caption": (scorer.ranks(fixed_mix, report), baseline),
        f"reserved slots {slots}": (reserved_ranks(scorer, mix(plugir[report], caption[report], slots[0]), plugir[report], slots[1], report), baseline),
        f"short query + {short_mix} caption": (scorer.ranks(mix(short[report], caption[report], short_mix), report), baseline),
        f"average {average[0]} + {average[1]} caption": (scorer.ranks(mix(ema(plugir[report], average[0]), caption[report], average[1]), report), baseline),
        "caption only (baseline for turns)": (caption_base, caption_base),
        f"caption + all turns w={everyone}": (scorer.ranks(caption[report] + everyone * turns_so_far(turns[report]), report), caption_base),
        f"caption + turns, drop no w={dropped}": (scorer.ranks(no_query(report, dropped, "drop"), report), caption_base),
        f"caption + turns, subtract no w={subtracted}": (scorer.ranks(no_query(report, subtracted, "subtract"), report), caption_base),
    }

    print(f"\nResults on the {len(report)} report targets, round 10; change is against the group's baseline.")
    table = []
    for name, (ranks, reference) in methods.items():
        s, changes = summary(ranks), compare(ranks, reference)[ROUNDS - 1]
        row = {"method": name, "recall@10": s["recall"][-1], "hits@10": s["hits"][-1],
               "recall_change": changes["recall"][0], "recall_low": changes["recall"][1], "recall_high": changes["recall"][2],
               "hits_change": changes["hits"][0], "hits_low": changes["hits"][1], "hits_high": changes["hits"][2]}
        table.append(row)
        print(f"{name:<46}R@10 {row['recall@10']:5.1f} ({row['recall_change']:+.1f} [{row['recall_low']:+.1f}, {row['recall_high']:+.1f}])  "
              f"H@10 {row['hits@10']:5.1f} ({row['hits_change']:+.1f} [{row['hits_low']:+.1f}, {row['hits_high']:+.1f}])", flush=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = root / "runs" / "replay" / stamp
    destination.mkdir(parents=True)
    with (destination / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    (destination / "runner_snapshot.py").write_bytes(Path(__file__).read_bytes())
    print(f"\nSaved results to: {destination}")


if __name__ == "__main__":
    main()
