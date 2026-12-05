"""Our 3B single-photo judge on 119 Qwen2.5-VL-7B-user chats (targets 31-150), no GPU.

    python scripts/compare_devin.py [rerank_3b_devin119.jsonl.gz]  ->  results/figures/devin119.{png,pdf,json}

Same scoring as combine_qwenuser.py: Hits@k cumulative, rerank = accepted photos first (BLIP order inside)
over BLIP's top `depth`. Arms: plain PlugIR, rerank every round (top 20/30/50), rerank at round 0 only (top 50).
"""
import gzip, json, random, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PATH = sys.argv[1] if len(sys.argv) > 1 else "results/vlm_rerank/rerank_3b_devin119.jsonl.gz"
NAME = sys.argv[2] if len(sys.argv) > 2 else "devin119"
LABEL = sys.argv[3] if len(sys.argv) > 3 else "our 3B judge"
ROUNDS = range(11)

by = {}
for line in gzip.open(PATH, 'rt') if str(PATH).endswith('.gz') else open(PATH):
    r = json.loads(line)
    by.setdefault((r["target"], r["round"]), []).append(r)
targets = sorted({t for t, _ in by if all(len(by.get((t, q), [])) == 50 for q in ROUNDS)})


def rank(items, depth, ok=("accept",)):
    base = items[0]["target_blip_rank"]
    if depth == 0 or base > depth:
        return base
    order = sorted(sorted(items, key=lambda r: r["blip_rank"])[:depth], key=lambda r: (r["label"] not in ok, r["blip_rank"]))
    return next(k for k, r in enumerate(order, 1) if r["kind"] == "target")


def ci(rows, seed=0, n=4000):
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(rows) for _ in rows) / len(rows) for _ in range(n))
    return [round(100 * sum(rows) / len(rows), 1), round(100 * boots[int(.025 * n)], 1), round(100 * boots[int(.975 * n)], 1)]


arms = {"Plain PlugIR": lambda q: 0, "Rerank every round, top 20": lambda q: 20,
        "Rerank every round, top 30": lambda q: 30, "Rerank every round, top 50": lambda q: 50,
        "Rerank round 0 only, top 50": lambda q: 50 if q == 0 else 0,
        "Rerank rounds 1-10 only, top 50": lambda q: 50 if q >= 1 else 0,
        "Rerank every round, top 50, partial counts as accept": lambda q: 50}
ranks = {a: [[rank(by[(t, q)], f(q), ("accept", "partial") if "partial" in a else ("accept",)) for q in ROUNDS] for t in targets]
         for a, f in arms.items()}
hits = {a: {k: [[int(any(rs[q] <= k for q in range(t + 1))) for t in ROUNDS] for rs in ranks[a]] for k in (1, 10)} for a in arms}

out = {"n_targets": len(targets), "arms": {}}
base = hits["Plain PlugIR"]
for a in arms:
    h = hits[a]
    d = {"hits10": [round(100 * sum(r[t] for r in h[10]) / len(targets), 1) for t in ROUNDS],
         "hits1": [round(100 * sum(r[t] for r in h[1]) / len(targets), 1) for t in ROUNDS]}
    first = [next((q for q in ROUNDS if rs[q] <= 10), 11) for rs in ranks[a]]
    d["mean_first_hit_round"] = round(sum(first) / len(first), 2)  # 11 = never in top 10
    if a != "Plain PlugIR":
        for k in (10, 1):
            d[f"minus_plain_hits{k}"] = {f"r{t}": ci([x[t] - y[t] for x, y in zip(h[k], base[k])], seed=t) for t in (0, 1, 2, 3, 5, 10)}
        d["gained_lost_r10"] = [sum(x[10] > y[10] for x, y in zip(h[10], base[10])), sum(x[10] < y[10] for x, y in zip(h[10], base[10]))]
    out["arms"][a] = d

dest = Path(f"results/figures/{NAME}")
dest.parent.mkdir(parents=True, exist_ok=True)
acc = {}
for q in ROUNDS:
    tg = [r for t in targets for r in by[(t, q)] if r["kind"] == "target"]
    ot = [r for t in targets for r in by[(t, q)] if r["kind"] != "target"]
    acc[q] = {"target_accept": round(100 * sum(r["label"] == "accept" for r in tg) / max(len(tg), 1), 1), "n_target_in_top50": len(tg),
              "wrong_accept": round(100 * sum(r["label"] == "accept" for r in ot) / max(len(ot), 1), 1)}
out["acceptance_by_round"] = acc
json.dump(out, open(dest.with_suffix(".json"), "w"), indent=1)
print(json.dumps(out, indent=1))

colors = {"Rerank rounds 1-10 only, top 50": "#c0392b", "Rerank every round, top 50, partial counts as accept": "#16a085", "Plain PlugIR": "#2a78d6", "Rerank every round, top 20": "#eb6834", "Rerank every round, top 30": "#9b59b6",
          "Rerank every round, top 50": "#1baf7a", "Rerank round 0 only, top 50": "#888888"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(7.5, 4.8))
SHOW = ("Plain PlugIR", "Rerank every round, top 30", "Rerank every round, top 50", "Rerank round 0 only, top 50")
for a, c in out["arms"].items():
    if a not in SHOW:
        continue
    ax.plot(ROUNDS, c["hits10"], color=colors[a], marker="o", markersize=4, linewidth=2, label=f"{a}: Hits@10")
    ax.plot(ROUNDS, c["hits1"], color=colors[a], marker="s", markersize=3, linewidth=1.5, linestyle="--", label=f"{a}: Hits@1")
ax.set_xticks(list(ROUNDS)); ax.set_ylim(30, 101); ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
ax.set_xlabel("Dialogue round (0 = caption only)"); ax.set_ylabel("% of targets")
ax.set_title(f"Devin's chats (Qwen2.5-VL-7B user), {LABEL}, targets 31-150 (n={len(targets)})", fontsize=10)
ax.legend(fontsize=6.5, frameon=False, loc="lower right", ncol=2)
fig.tight_layout(); fig.savefig(dest.with_suffix(".png"), dpi=200); fig.savefig(dest.with_suffix(".pdf"))
