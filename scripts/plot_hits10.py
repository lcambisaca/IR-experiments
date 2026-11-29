"""Hits@10 and Recall@10 by round: PlugIR vs fact fusion (saved rank files only, no GPU).

    python scripts/plot_hits10.py   ->  results/figures/hits10_plugir_vs_fact_fusion.{png,pdf,json}

Hits@10 at round t = share of targets ranked in the top 10 at any round <= t (PlugIR's definition).
Recall@10 at round t = share of targets in the top 10 at round t.
"""
import csv, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("results")
def ranks(path, method):
    with open(path) as f:
        return [[int(row[f"round_{i}"]) for i in range(11)] for row in csv.DictReader(f) if row["method"] == method]

def curves(rows):
    n = len(rows)
    hits = [100 * sum(any(r <= 10 for r in rs[:t + 1]) for rs in rows) / n for t in range(11)]
    recall = [100 * sum(rs[t] <= 10 for rs in rows) / n for t in range(11)]
    return {"n": n, "hits@10": [round(x, 1) for x in hits], "recall@10": [round(x, 1) for x in recall]}

saved = [R / "fact_fusion/ranks_plugir_119.csv", R / "fact_fusion/ranks_confirm_151_250.csv"]
panels = {
    "Rescored saved PlugIR conversations": {
        "PlugIR (Qwen3-4B rewrite)": curves(sum((ranks(p, "rewrite") for p in saved), [])),
        "Fact fusion (ours)": curves(sum((ranks(p, "facts_only") for p in saved), []))},
    "Live run, new targets 151-250": {
        "PlugIR (Qwen3-4B rewrite)": curves(ranks(R / "fact_fusion_confirm/e2e_ranks.csv", "plugir_rewrite")),
        "Fact fusion (ours)": curves(ranks(R / "fact_fusion_confirm/e2e_ranks.csv", "e2e_facts"))},
}
colors = {"PlugIR (Qwen3-4B rewrite)": "#2a78d6", "Fact fusion (ours)": "#eb6834"}
markers = {"PlugIR (Qwen3-4B rewrite)": "o", "Fact fusion (ours)": "s"}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
for col, (title, methods) in enumerate(panels.items()):
    for row, metric in enumerate(["hits@10", "recall@10"]):
        ax = axes[row, col]
        for name, c in methods.items():
            ys = c[metric]
            ax.plot(range(11), ys, color=colors[name], marker=markers[name], markersize=5, linewidth=2, label=name)
            ax.annotate(f"{ys[-1]:.1f}", (10, ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color="#333")
        ax.set_ylim(55, 100)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_xticks(range(11))
        ax.set_ylabel(("Hits@10 (%)" if metric == "hits@10" else "Recall@10 (%)"))
        if row == 0:
            ax.set_title(f"{title} (n={next(iter(methods.values()))['n']})", fontsize=10)
        if row == 1:
            ax.set_xlabel("Dialogue round (0 = caption only)")
axes[0, 0].legend(loc="lower right", frameon=False)
fig.suptitle("PlugIR vs fact fusion: same Qwen3-4B, BLIP-2 answerer, BLIP retriever, 50K images", fontsize=11)
fig.tight_layout()
out = R / "figures/hits10_plugir_vs_fact_fusion"
fig.savefig(out.with_suffix(".png"), dpi=200)
fig.savefig(out.with_suffix(".pdf"))
out.with_suffix(".json").write_text(json.dumps(panels, indent=1) + "\n")
for t, m in panels.items():
    for name, c in m.items():
        print(t, "|", name, "| H@10 r10", c["hits@10"][-1], "| R@10 r10", c["recall@10"][-1])
