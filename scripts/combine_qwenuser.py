"""Qwen-user PlugIR + single-photo vision rerank, targets 151-250 and 251-310 combined (no GPU).

    python scripts/combine_qwenuser.py  ->  results/figures/qwen_user_160.{png,pdf,json}

Hits@k at round t = share of targets ranked <= k at any round <= t. Rerank = accepted photos first,
PlugIR order inside, over PlugIR's top `depth`. 95% CIs: bootstrap over targets (paired for differences).
"""
import gzip, json, random
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FILES = {"151-250": "results/vlm_rerank/rerank_3b_qwenuser.jsonl.gz",
         "251-310": "results/vlm_rerank/rerank_3b_qwenuser251.jsonl.gz"}
DEPTH, ROUNDS = 50, range(11)


def load(path):
    by = {}
    for line in gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path):
        r = json.loads(line)
        by.setdefault((r["target"], r["round"]), []).append(r)
    targets = sorted({t for t, _ in by if all(len(by.get((t, q), [])) == DEPTH for q in ROUNDS)})
    return by, targets


def rank(items, depth):
    base = items[0]["target_blip_rank"]
    if depth == 0 or base > depth:
        return base
    order = sorted(sorted(items, key=lambda r: r["blip_rank"])[:depth], key=lambda r: (r["label"] != "accept", r["blip_rank"]))
    return next(k for k, r in enumerate(order, 1) if r["kind"] == "target")


def hit_matrix(ranks, k):  # per target, cumulative hit at each round
    return [[int(any(rs[q] <= k for q in range(t + 1))) for t in ROUNDS] for rs in ranks]


def ci(rows, seed=0, n=4000):
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(rows) for _ in rows) / len(rows) for _ in range(n))
    return [round(100 * sum(rows) / len(rows), 1), round(100 * boots[int(.025 * n)], 1), round(100 * boots[int(.975 * n)], 1)]


methods = {"PlugIR (Qwen user)": 0, "+ vision rerank, top 20": 20, "+ vision rerank, top 50": 50}
ranks = {m: [] for m in methods}
subset = []
for name, path in FILES.items():
    by, targets = load(path)
    for t in targets:
        subset.append(name)
        for m, depth in methods.items():
            ranks[m].append([rank(by[(t, q)], depth) for q in ROUNDS])

out = {"n_targets": len(subset), "n_by_subset": {s: subset.count(s) for s in FILES}, "methods": {}}
for m in methods:
    h10, h1 = hit_matrix(ranks[m], 10), hit_matrix(ranks[m], 1)
    out["methods"][m] = {"hits10": [round(100 * sum(r[t] for r in h10) / len(h10), 1) for t in ROUNDS],
                         "hits1": [round(100 * sum(r[t] for r in h1) / len(h1), 1) for t in ROUNDS],
                         "hits10_r10_ci": ci([r[10] for r in h10]), "hits1_r10_ci": ci([r[10] for r in h1]),
                         "hits10_r10_by_subset": {s: round(100 * sum(r[10] for r, x in zip(h10, subset) if x == s) / subset.count(s), 1) for s in FILES}}
base10, base1 = hit_matrix(ranks["PlugIR (Qwen user)"], 10), hit_matrix(ranks["PlugIR (Qwen user)"], 1)
for m in list(methods)[1:]:
    h10, h1 = hit_matrix(ranks[m], 10), hit_matrix(ranks[m], 1)
    out["methods"][m]["minus_plugir"] = {
        f"hits10_r{t}": ci([a[t] - b[t] for a, b in zip(h10, base10)], seed=t) for t in (0, 2, 5, 10)} | {
        f"hits1_r{t}": ci([a[t] - b[t] for a, b in zip(h1, base1)], seed=t) for t in (0, 2, 5, 10)}

dest = Path("results/figures/qwen_user_160")
dest.parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(dest.with_suffix(".json"), "w"), indent=1)
print(json.dumps(out, indent=1))

colors = {"PlugIR (Qwen user)": "#2a78d6", "+ vision rerank, top 20": "#eb6834", "+ vision rerank, top 50": "#1baf7a"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(7.5, 4.8))
for m, c in out["methods"].items():
    ax.plot(ROUNDS, c["hits10"], color=colors[m], marker="o", markersize=4, linewidth=2, label=f"{m}: Hits@10")
    ax.plot(ROUNDS, c["hits1"], color=colors[m], marker="s", markersize=3, linewidth=1.5, linestyle="--", label=f"{m}: Hits@1")
    for key in ("hits10", "hits1"):
        ax.annotate(f"{c[key][-1]:.0f}", (10, c[key][-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8, color="#333")
ax.set_xticks(list(ROUNDS)); ax.set_ylim(30, 100); ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
ax.set_xlabel("Dialogue round (0 = caption only)"); ax.set_ylabel("% of targets")
ax.set_title(f"Qwen3-4B questioner, Qwen2.5-VL-3B user, BLIP over 50K images (n={len(subset)})", fontsize=10)
ax.legend(fontsize=7.5, frameon=False, loc="lower right", ncol=2)
fig.tight_layout(); fig.savefig(dest.with_suffix(".png"), dpi=200); fig.savefig(dest.with_suffix(".pdf"))
