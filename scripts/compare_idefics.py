"""Independent-judge test: Idefics3-8B (Llama 3.1 + SigLIP) vs Qwen2.5-VL-3B as the single-photo judge on the same
Qwen-3B-user chats (targets 151-310), BLIP top 20, accept_first. No GPU.

    python scripts/compare_idefics.py  ->  results/figures/idefics_vs_qwen.{png,pdf,json}

The Idefics3 run skipped judging later rounds once the judge put the target at rank 1 in a round >= 1 ("skipped" rows),
so those rounds count as already hit for the reranked arms (cumulative Hits cannot change); plain PlugIR and the
round-0-only arm use the BLIP rank stored on every row. The shared-family bias question is about rounds 1-10 (round 0
sees only the caption), so the "rounds 1-10 only" arm is the main comparison.
"""
import gzip, json, random
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEPTH, ROUNDS = 20, range(11)
FILES = {"qwen3b": ["results/vlm_rerank/rerank_3b_qwenuser.jsonl.gz",
                    "results/vlm_rerank/rerank_3b_qwenuser251.jsonl.gz"],
         "idefics3": ["results/vlm_rerank/rerank_idefics3_qwenuser160.jsonl.gz"]}


def load(paths):
    by = {}
    for p in paths:
        for line in gzip.open(p, 'rt') if str(p).endswith('.gz') else open(p):
            r = json.loads(line)
            by.setdefault((r["target"], r["round"]), []).append(r)
    return by


def complete(by, t):
    return all((t, q) in by and (by[(t, q)][0]["kind"] == "skipped" or
               len(by[(t, q)]) >= min(DEPTH, 20)) for q in ROUNDS)


def rank(items, depth):
    """(BLIP rank, reranked rank or None if the round was skipped)."""
    base = items[0]["target_blip_rank"]
    if items[0]["kind"] == "skipped":
        return base, None
    if depth == 0 or base > depth:
        return base, base
    order = sorted(sorted(items, key=lambda r: r["blip_rank"])[:depth], key=lambda r: (r["label"] != "accept", r["blip_rank"]))
    return base, next(k for k, r in enumerate(order, 1) if r["kind"] == "target")


def ci(rows, seed=0, n=4000):
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(rows) for _ in rows) / len(rows) for _ in range(n))
    return [round(100 * sum(rows) / len(rows), 1), round(100 * boots[int(.025 * n)], 1), round(100 * boots[int(.975 * n)], 1)]


data = {j: load(p) for j, p in FILES.items()}
targets = sorted({t for t, _ in data["idefics3"]} & {t for t, _ in data["qwen3b"]})
targets = [t for t in targets if all(complete(data[j], t) for j in data)]

ARMS = {"every round": lambda q: True, "round 0 only": lambda q: q == 0, "rounds 1-10 only": lambda q: q >= 1}


def per_round_ranks(judge, arm):
    out = []
    for t in targets:
        rs, hit1 = [], False
        for q in ROUNDS:
            base, rr = rank(data[judge][(t, q)], DEPTH)
            if not ARMS[arm](q):
                rs.append(base)
            elif rr is None:  # skipped: judge already put the target at rank 1 in an earlier round >= 1
                rs.append(1)
            else:
                rs.append(rr)
        out.append(rs)
    return out


def hits(ranks, k):
    return [[int(any(rs[q] <= k for q in range(t + 1))) for t in ROUNDS] for rs in ranks]


plain = [[data["qwen3b"][(t, q)][0]["target_blip_rank"] for q in ROUNDS] for t in targets]
out = {"n_targets": len(targets), "depth": DEPTH, "arms": {}}
base = {k: hits(plain, k) for k in (1, 10)}
out["arms"]["Plain PlugIR"] = {f"hits{k}": [round(100 * sum(r[t] for r in base[k]) / len(targets), 1) for t in ROUNDS] for k in (1, 10)}
out["arms"]["Plain PlugIR"]["mean_first_hit_round"] = round(sum(next((q for q in ROUNDS if rs[q] <= 10), 11) for rs in plain) / len(targets), 2)
for judge in ("qwen3b", "idefics3"):
    for arm in ARMS:
        rk = per_round_ranks(judge, arm)
        h = {k: hits(rk, k) for k in (1, 10)}
        d = {f"hits{k}": [round(100 * sum(r[t] for r in h[k]) / len(targets), 1) for t in ROUNDS] for k in (1, 10)}
        d["mean_first_hit_round"] = round(sum(next((q for q in ROUNDS if rs[q] <= 10), 11) for rs in rk) / len(targets), 2)
        for k in (10, 1):
            d[f"minus_plain_hits{k}"] = {f"r{t}": ci([x[t] - y[t] for x, y in zip(h[k], base[k])], seed=t) for t in (0, 1, 2, 3, 5, 10)}
        d["gained_lost_r10"] = [sum(x[10] > y[10] for x, y in zip(h[10], base[10])), sum(x[10] < y[10] for x, y in zip(h[10], base[10]))]
        out["arms"][f"{judge}, {arm}"] = d
    if judge == "idefics3":
        hq = hits(per_round_ranks("qwen3b", "every round"), 10)
        hi = hits(per_round_ranks("idefics3", "every round"), 10)
        out["idefics3_minus_qwen3b_every_round_hits10"] = {f"r{t}": ci([x[t] - y[t] for x, y in zip(hi, hq)], seed=t) for t in (1, 3, 5, 10)}

acc = {}
for judge in data:
    acc[judge] = {}
    for q in ROUNDS:
        rows = [r for t in targets for r in data[judge][(t, q)] if r["kind"] != "skipped" and (r["blip_rank"] or 99) <= DEPTH]
        tg = [r for r in rows if r["kind"] == "target"]; ot = [r for r in rows if r["kind"] == "other"]
        acc[judge][q] = {"target_accept": round(100 * sum(r["label"] == "accept" for r in tg) / max(len(tg), 1), 1),
                         "wrong_accept": round(100 * sum(r["label"] == "accept" for r in ot) / max(len(ot), 1), 1),
                         "partial_share": round(100 * sum(r["label"] == "partial" for r in rows) / max(len(rows), 1), 1),
                         "n_target": len(tg)}
out["acceptance_by_round_top20"] = acc

dest = Path("results/figures/idefics_vs_qwen")
json.dump(out, open(dest.with_suffix(".json"), "w"), indent=1)
print(json.dumps(out, indent=1))

colors = {"Plain PlugIR": "#2a78d6", "qwen3b, every round": "#eb6834", "idefics3, every round": "#1baf7a",
          "idefics3, round 0 only": "#888888"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(7.5, 4.8))
names = {"Plain PlugIR": "Plain PlugIR", "qwen3b, every round": "Qwen2.5-VL-3B judge, every round",
         "idefics3, every round": "Idefics3-8B judge, every round", "idefics3, round 0 only": "Idefics3-8B judge, round 0 only"}
for a, c in colors.items():
    v = out["arms"][a]
    ax.plot(ROUNDS, v["hits10"], color=c, marker="o", markersize=4, linewidth=2, label=f"{names[a]}: Hits@10")
    ax.plot(ROUNDS, v["hits1"], color=c, marker="s", markersize=3, linewidth=1.5, linestyle="--", label=f"{names[a]}: Hits@1")
    for key in ("hits10", "hits1") if a != "idefics3, round 0 only" else ():
        if key == "hits1" and a == "idefics3, every round":
            continue
        ax.annotate(f"{v[key][-1]:.0f}", (10, v[key][-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8, color="#333")
ax.set_xticks(list(ROUNDS)); ax.set_ylim(30, 101); ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
ax.set_xlabel("Dialogue round (0 = caption only)"); ax.set_ylabel("% of targets")
ax.set_title(f"Independent judge, Qwen2.5-VL-3B user, BLIP top 20, targets 151-310 (n={len(targets)})", fontsize=10)
ax.legend(fontsize=6.5, frameon=False, loc="lower right", ncol=2)
fig.tight_layout(); fig.savefig(dest.with_suffix(".png"), dpi=200); fig.savefig(dest.with_suffix(".pdf"))
