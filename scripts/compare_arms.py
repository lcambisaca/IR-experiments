"""Compare live arms on their shared targets against the saved PlugIR + Qwen control (3B user, targets 151-250).

    python3 scripts/compare_arms.py --name debate_30 Debate=results/debate/debate_30.json "Agent Probe=results/agent_probe/agent_probe_60.json"
      -> results/arms/<name>.{json,png,pdf}, <name>_ranks.csv (target, round, rank per arm)
Hits@k(t): in top k at any round <= t. Recall@10(t): in top 10 at round t. Paired bootstrap CI vs PlugIR.
"""
import argparse, csv, json, math, random, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("arms", nargs="+")
a = ap.parse_args()
control = json.load(open("results/conversations/plugir_qwen_qwenuser_targets_151_250.json"))["conversations"]
arms = {"PlugIR + Qwen": {c["target"]: c for c in control}}
for spec in a.arms:
    label, path = spec.split("=", 1)
    arms[label] = {c["target"]: c for c in json.load(open(path))["conversations"]}
first_arm = next(iter(list(arms)[1:]))
order = [c["target"] for c in json.load(open(a.arms[0].split("=", 1)[1]))["conversations"]]
targets = [t for t in order if all(t in v for v in arms.values())]
n = len(targets)
R = {k: {t: [s["target_rank"] for s in v[t]["states"]][:11] for t in targets} for k, v in arms.items()}
r0 = {k: [t for t in targets if R[k][t][0] != R["PlugIR + Qwen"][t][0]] for k in arms}
hit = lambda rs, t, k: any(r <= k for r in rs[:t + 1])
norm = lambda q: re.sub(r"[^a-z ]", "", (q or "").lower()).strip()
random.seed(0)
def paired(k_arm, t, k):
    d = [hit(R[k_arm][x], t, k) - hit(R["PlugIR + Qwen"][x], t, k) for x in targets]
    b = sorted(100 * sum(random.choice(d) for _ in d) / n for _ in range(10000))
    return {"diff": round(100 * sum(d) / n, 1), "ci95": [round(b[250], 1), round(b[9750], 1)], "gained": d.count(1), "lost": d.count(-1)}
out = {"n": n, "targets": targets, "round0_mismatch": r0, "arms": {}}
for k in arms:
    qs = [[norm(s.get("question")) for s in arms[k][t]["states"][1:]] for t in targets]
    asked = [q for row in qs for q in row if q]
    out["arms"][k] = {
        "hits@10": [round(100 * sum(hit(R[k][x], t, 10) for x in targets) / n, 1) for t in range(11)],
        "hits@1": [round(100 * sum(hit(R[k][x], t, 1) for x in targets) / n, 1) for t in range(11)],
        "recall@10": [round(100 * sum(R[k][x][t] <= 10 for x in targets) / n, 1) for t in range(11)],
        "mean_first_hit_round": sum(next((i for i, r in enumerate(R[k][x]) if r <= 10), 11) for x in targets) / n,
        "mean_BRI": sum(sum(math.log2(min(R[k][x][:t + 1])) for t in range(11)) / 11 for x in targets) / n,
        "repeated_question_rate": sum(q in row[:i] for row in qs for i, q in enumerate(row) if q) / max(1, len(asked)),
        "no_question_rate": 1 - len(asked) / (10 * n),
        "paired_hits@10_vs_plugir": {f"R{t}": paired(k, t, 10) for t in (1, 2, 3, 5, 10)} if k != "PlugIR + Qwen" else None,
        "paired_hits@1_vs_plugir": {f"R{t}": paired(k, t, 1) for t in (3, 10)} if k != "PlugIR + Qwen" else None}
od = Path("results/arms"); od.mkdir(parents=True, exist_ok=True)
json.dump(out, open(od / f"{a.name}.json", "w"), indent=1)
with open(od / f"{a.name}_ranks.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["target", "round"] + list(arms))
    for t in targets:
        for i in range(11): w.writerow([t, i] + [R[k][t][i] for k in arms])
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(6.6, 4.3))
for (k, v), col in zip(out["arms"].items(), ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"]):
    ax.plot(range(11), v["hits@10"], "-o", color=col, lw=2, ms=4, label=f"{k} Hits@10")
    ax.plot(range(11), v["hits@1"], "--o", color=col, lw=2, ms=4, label=f"{k} Hits@1")
ax.set(xlabel="Round", ylabel="% of targets", xticks=range(11), ylim=(0, 100),
       title=f"Live arms vs PlugIR + Qwen (3B user, {n} shared targets)")
ax.grid(axis="y", alpha=.3); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(od / f"{a.name}.png", dpi=180); fig.savefig(od / f"{a.name}.pdf")
for k, v in out["arms"].items():
    print(f"\n== {k}  (round-0 mismatches: {len(r0[k])})")
    for m in ("hits@10", "hits@1", "recall@10"): print(m, [v[m][i] for i in (0, 1, 2, 3, 5, 10)])
    print({m: round(v[m], 3) for m in ("mean_first_hit_round", "mean_BRI", "repeated_question_rate", "no_question_rate")})
    if v["paired_hits@10_vs_plugir"]: print("H@10 vs PlugIR", v["paired_hits@10_vs_plugir"]); print("H@1 vs PlugIR", v["paired_hits@1_vs_plugir"])
print("\nn shared =", n)
