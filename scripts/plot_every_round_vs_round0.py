"""Plain PlugIR vs rerank round 0 only vs rerank every round (3B judge, BLIP top 50), Hits@10 solid, Hits@1 dashed.
Plain uses the BLIP ranks saved in the conversation files; reranked arms use the judge rows. No GPU.

    python scripts/plot_every_round_vs_round0.py  ->  results/figures/every_round_vs_round0.{png,pdf,json}
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, D = list(range(11)), 50
SETS = [("Our 160 targets (Qwen2.5-VL-3B user)",
         ["results/vm_fetch_final/rerank_qwenuser/rerank_3b_qwenuser.jsonl",
          "results/vm_fetch_night1124/runs/vlm_judge/rerank_3b_qwenuser251.jsonl"],
         ["results/conversations/plugir_qwen_qwenuser_targets_151_250.json",
          "results/vm_fetch_night1124/results/conversations/plugir_qwen_qwenuser_targets_251_plus.json"]),
        ("Devin's 117 targets (Qwen2.5-VL-7B user)", ["results/vm_fetch_devin119/rerank_3b_devin119.jsonl"],
         ["results/vm_fetch_devin119/plugir_qwen_vl_user_targets_31_150.json"])]


def rank(items, depth):
    base = items[0]["target_blip_rank"]
    if depth == 0 or base > depth:
        return base
    o = sorted(sorted(items, key=lambda r: r["blip_rank"])[:depth], key=lambda r: (r["label"] != "accept", r["blip_rank"]))
    return next(k for k, r in enumerate(o, 1) if r["kind"] == "target")


ARMS = {"PlugIR + Qwen (baseline)": (None, "#2a78d6"), "Rerank round 0 only": (lambda q: D if q == 0 else 0, "#888888"),
        "Rerank every round": (lambda q: D, "#1baf7a")}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
out = {}
for ax, (title, judged, convs) in zip(axs, SETS):
    by, saved = {}, {}
    for p in judged:
        for line in open(p):
            r = json.loads(line)
            by.setdefault((r["target"], r["round"]), []).append(r)
    for p in convs:
        d = json.load(open(p))
        for c in d["conversations"] if isinstance(d, dict) else d:
            saved[c["target"]] = [s["target_rank"] for s in c["states"]]
    T = sorted(t for t in {t for t, _ in by} if all(len(by.get((t, q), [])) >= D for q in R))
    for a, (f, c) in ARMS.items():
        rk = [saved[t][:11] if f is None else [rank(by[(t, q)], f(q)) for q in R] for t in T]
        for k, ls, m in ((10, "-", "o"), (1, "--", "s")):
            h = [100 * sum(any(rs[x] <= k for x in range(q + 1)) for rs in rk) / len(T) for q in R]
            ax.plot(R, h, color=c, ls=ls, marker=m, ms=3.5, lw=2 if k == 10 else 1.5, label=f"{a}: Hits@{k}")
            out.setdefault(title, {"n": len(T)})[f"{a} hits{k}"] = [round(v, 1) for v in h]
    for k in (10, 1):  # end labels: one per distinct value to avoid overlap
        ends = sorted({round(out[title][f"{a} hits{k}"][-1], 1) for a in ARMS})
        for v in ends:
            ax.annotate(f"{v:.1f}", (10, v), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7, color="#333")
    ax.set_title(f"{title}, n={len(T)}, judge Qwen2.5-VL-3B, BLIP top 50", fontsize=9)
    ax.set_xticks(R); ax.set_ylim(30, 101); ax.grid(axis="y", color="#e5e5e5")
    ax.set_xlabel("Dialogue round (0 = caption only)")
axs[0].set_ylabel("% of targets"); axs[1].legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig("results/figures/every_round_vs_round0.png", dpi=200); fig.savefig("results/figures/every_round_vs_round0.pdf")
json.dump(out, open("results/figures/every_round_vs_round0.json", "w"), indent=1)
print(json.dumps({t: {k: v[-1] if isinstance(v, list) else v for k, v in d.items()} for t, d in out.items()}, indent=1))
