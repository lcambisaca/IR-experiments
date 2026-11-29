"""Interim comparison: live Agent Probe (probe_vlm) vs plain PlugIR + Qwen, same targets, same 3B user.

    python3 scripts/agent_probe_interim.py results/agent_probe/agent_probe_30.json
      -> results/agent_probe/interim_<n>.{json,png,pdf}, ranks_<n>.csv (target, round, rank for both arms)

Hits@k(t): target in top k at any round <= t. Recall@10(t): in top 10 at round t.
First-hit round: first round with rank <= 10 (11 if never). BRI: mean over rounds 0-10 of log2(best rank so far).
Repeated question: same normalized question asked earlier in the dialogue.
"""
import csv, json, math, random, re, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

probe_path = Path(sys.argv[1])
control_path = Path("results/conversations/plugir_qwen_qwenuser_targets_151_250.json")
probe = {c["target"]: c for c in json.load(open(probe_path))["conversations"]}
control = {c["target"]: c for c in json.load(open(control_path))["conversations"]}
order = [c["target"] for c in json.load(open(control_path))["conversations"]]
targets = [t for t in order if t in probe]
assert len(targets) == len(probe), "probe has targets outside the control"
n = len(targets)
R = lambda c: [s["target_rank"] for s in c["states"]][:11]
P = {t: R(probe[t]) for t in targets}; C = {t: R(control[t]) for t in targets}
r0_mismatch = [t for t in targets if P[t][0] != C[t][0]]

def hit(rs, t, k): return any(r <= k for r in rs[:t + 1])
def curve(A, k): return [100 * sum(hit(A[x], t, k) for x in targets) / n for t in range(11)]
def rcurve(A): return [100 * sum(A[x][t] <= 10 for x in targets) / n for t in range(11)]
def first(rs): return next((i for i, r in enumerate(rs) if r <= 10), 11)
def bri(rs): return sum(math.log2(min(rs[:t + 1])) for t in range(11)) / 11
def norm(q): return re.sub(r"[^a-z ]", "", (q or "").lower().replace("**question:**", "")).strip()
def repeats(c):
    qs = [norm(s.get("question")) for s in c["states"][1:]]
    return sum(q in qs[:i] for i, q in enumerate(qs)), len(qs)

random.seed(0)
def paired(t, k):
    d = [hit(P[x], t, k) - hit(C[x], t, k) for x in targets]
    boots = sorted(100 * sum(random.choice(d) for _ in d) / n for _ in range(10000))
    return {"diff": round(100 * sum(d) / n, 1), "ci95": [round(boots[250], 1), round(boots[9750], 1)],
            "gained": d.count(1), "lost": d.count(-1)}

rep_p = [repeats(probe[t]) for t in targets]; rep_c = [repeats(control[t]) for t in targets]
fb = [s["selection"].get("fallback_to_plugir") for t in targets for s in probe[t]["states"][1:]]
out = {"n": n, "targets": targets, "round0_mismatch": r0_mismatch,
       "hits@10": {"probe": curve(P, 10), "plugir": curve(C, 10)},
       "hits@1": {"probe": curve(P, 1), "plugir": curve(C, 1)},
       "recall@10": {"probe": rcurve(P), "plugir": rcurve(C)},
       "paired_hits@10": {f"R{t}": paired(t, 10) for t in (1, 2, 3, 5, 10)},
       "paired_hits@1": {f"R{t}": paired(t, 1) for t in (3, 10)},
       "mean_first_hit_round": {"probe": sum(map(first, P.values())) / n, "plugir": sum(map(first, C.values())) / n},
       "mean_BRI": {"probe": sum(map(bri, P.values())) / n, "plugir": sum(map(bri, C.values())) / n},
       "repeated_question_rate": {"probe": sum(a for a, _ in rep_p) / sum(b for _, b in rep_p),
                                  "plugir": sum(a for a, _ in rep_c) / sum(b for _, b in rep_c)},
       "probe_fallback_rate": sum(bool(f) for f in fb) / len(fb)}
od = probe_path.parent
json.dump(out, open(od / f"interim_{n}.json", "w"), indent=1)
with open(od / f"ranks_{n}.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["target", "round", "rank_agent_probe", "rank_plugir"])
    for t in targets:
        for i in range(11): w.writerow([t, i, P[t][i], C[t][i]])

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for name, col, key in [("PlugIR + Qwen", "#2a78d6", "plugir"), ("Agent Probe", "#eb6834", "probe")]:
    ax.plot(range(11), out["hits@10"][key], "-o", color=col, lw=2, ms=4, label=f"{name} Hits@10")
    ax.plot(range(11), out["hits@1"][key], "--o", color=col, lw=2, ms=4, label=f"{name} Hits@1")
ax.set(xlabel="Round", ylabel="% of targets", title=f"Live Agent Probe vs PlugIR + Qwen (3B user, {n} targets)",
       xticks=range(11), ylim=(0, 100)); ax.grid(axis="y", alpha=.3); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(od / f"interim_{n}.png", dpi=180); fig.savefig(od / f"interim_{n}.pdf")
print(json.dumps({k: v for k, v in out.items() if k != "targets"}, indent=1))
