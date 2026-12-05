"""Questions-to-find: how many questions until the target photo first reaches the top K.

AgentIR asks whether agents get the photo found in fewer questions. Hits@K at fixed rounds answers
that indirectly; this counts, for each search, the first round at which the target's rank is <= K
(round 0 = the caption alone, before any question) and compares methods on the same searches.

Comparisons, each paired on its own targets (all saved runs, no new model calls):
    question agent   PlugIR vs the answer-entropy agent (agent v2), targets 31-149, BLIP-2 user
    simulated user   BLIP-2 vs Qwen2.5-VL-3B as the user, targets 151-250, PlugIR's questions
    vision judge     PlugIR vs PlugIR + the Qwen2.5-VL-3B judge on its top 50 (BLIP-2 dialogues, 99 targets)
    fact fusion      PlugIR's rewrite vs fact fusion (post hoc), targets 31-149 and 151-250

A search that never reaches the top K within 10 questions counts as 11 in the mean (a restricted
mean) and is also reported as "not found". Paired bootstrap 95% intervals, 5,000 resamples, seed 42.

    python scripts/questions_to_find.py      # prints the table, writes results/questions_to_find/
"""
import csv
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "questions_to_find"
ROUNDS = 11          # round 0 (caption only) to round 10
NOT_FOUND = 11       # value used in the mean for a search never found within 10 questions
RESAMPLES = 5000
SEED = 42


def first_hit(ranks, k):
    """First round at which the rank is <= k, or None if it never is."""
    return next((r for r, rank in enumerate(ranks[:ROUNDS]) if rank <= k), None)


def capped(hit):
    return NOT_FOUND if hit is None else hit


def csv_ranks(path, method):
    return {row["target"]: [int(row[f"round_{r}"]) for r in range(ROUNDS)]
            for row in csv.DictReader(open(path)) if row["method"] == method}


def conversation_ranks(path):
    data = json.loads(Path(path).read_text())
    return {c["target"]: [s["target_rank"] for s in c["states"][:ROUNDS]] for c in data["conversations"]}


def judge_ranks(path):
    """PlugIR's rank and the rank after the judge's rule (accepted photos first, each group in PlugIR's
    order; ranks below 50 unchanged), per target and round, from the judge's saved verdicts."""
    groups = defaultdict(list)
    for line in gzip.open(path, "rt"):
        row = json.loads(line)
        groups[(row["target"], row["round"])].append(row)
    plugir, judged = defaultdict(dict), defaultdict(dict)
    for (target, rnd), rows in groups.items():
        rows.sort(key=lambda x: x["blip_rank"])
        order = [x for x in rows if x["label"] == "accept"] + [x for x in rows if x["label"] != "accept"]
        base = rows[0]["target_blip_rank"]
        plugir[target][rnd] = base
        judged[target][rnd] = next((i for i, x in enumerate(order, 1) if x["kind"] == "target"), base)
    complete = [t for t in plugir if len(plugir[t]) == ROUNDS]
    as_lists = lambda d: {t: [d[t][r] for r in range(ROUNDS)] for t in complete}
    return as_lists(plugir), as_lists(judged)


def interval(values, seed=SEED):
    rng, n = random.Random(seed), len(values)
    boots = sorted(sum(rng.choices(values, k=n)) / n for _ in range(RESAMPLES))
    return [round(sum(values) / n, 2), round(boots[int(0.025 * RESAMPLES)], 2), round(boots[int(0.975 * RESAMPLES) - 1], 2)]


def compare(name, base_name, base, ours_name, ours, k):
    targets = sorted(set(base) & set(ours))
    hb = [first_hit(base[t], k) for t in targets]
    ho = [first_hit(ours[t], k) for t in targets]
    cb, co = [capped(h) for h in hb], [capped(h) for h in ho]
    n = len(targets)
    found_by = lambda hits: [round(100 * sum(h is not None and h <= r for h in hits) / n, 1) for r in range(ROUNDS)]
    return {
        "comparison": name, "k": k, "n": n, "baseline": base_name, "ours": ours_name,
        "mean_questions": {base_name: round(sum(cb) / n, 2), ours_name: round(sum(co) / n, 2)},
        "not_found_pct": {base_name: round(100 * hb.count(None) / n, 1), ours_name: round(100 * ho.count(None) / n, 1)},
        "found_by_round_pct": {base_name: found_by(hb), ours_name: found_by(ho)},
        "difference_ours_minus_baseline": interval([o - b for o, b in zip(co, cb)]),
        "sooner_later_same": [sum(o < b for o, b in zip(co, cb)), sum(o > b for o, b in zip(co, cb)),
                              sum(o == b for o, b in zip(co, cb))],
    }


def main():
    fact_targets = {}
    for f in ("ranks_plugir_119.csv", "ranks_confirm_151_250.csv"):
        fact_targets.setdefault("rewrite", {}).update(csv_ranks(RESULTS / "fact_fusion" / f, "rewrite"))
        fact_targets.setdefault("facts_only", {}).update(csv_ranks(RESULTS / "fact_fusion" / f, "facts_only"))
    judge_base, judged = judge_ranks(RESULTS / "vlm_rerank" / "rerank_3b.jsonl.gz")
    pairs = [
        ("question agent", "PlugIR", csv_ranks(RESULTS / "agent_v2_vlm_probe/per_target_ranks.csv", "plugir"),
         "answer-entropy agent", csv_ranks(RESULTS / "agent_v2_vlm_probe/per_target_ranks.csv", "agent_v2")),
        ("simulated user", "BLIP-2 user", conversation_ranks(RESULTS / "conversations/plugir_qwen_targets_151_250.json"),
         "Qwen2.5-VL-3B user", conversation_ranks(RESULTS / "conversations/plugir_qwen_qwenuser_targets_151_250.json")),
        ("vision judge", "PlugIR", judge_base, "+ vision judge", judged),
        ("fact fusion", "PlugIR rewrite", fact_targets["rewrite"], "fact fusion", fact_targets["facts_only"]),
    ]
    rows = [compare(*p[:5], k) for p in pairs for k in (10, 1)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1))
    print(f"Questions until the target first reaches the top K (0 = caption alone; never within 10 counts as {NOT_FOUND}).")
    print(f"{'comparison':16s} {'K':>3s} {'n':>4s}  {'baseline':>22s}  {'ours':>22s}  {'ours - baseline [95% CI]':>27s}  sooner/later/same")
    for r in rows:
        b, o = r["baseline"], r["ours"]
        fmt = lambda m: f"{r['mean_questions'][m]:.2f} ({r['not_found_pct'][m]:.0f}% never)"
        d = r["difference_ours_minus_baseline"]
        print(f"{r['comparison']:16s} {r['k']:>3d} {r['n']:>4d}  {fmt(b):>22s}  {fmt(o):>22s}  {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]  "
              + "/".join(map(str, r["sooner_later_same"])))
    print(f"\nWrote {OUT / 'summary.json'}")
    return rows


if __name__ == "__main__":
    main()
