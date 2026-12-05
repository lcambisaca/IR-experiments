"""Follow-up analyses of the vision reranker, all from saved judgements (CPU).

    A. When does the judge help or miss? Accept rates for the target and for wrong photos, by BLIP rank.
    B. How deep to rerank? Rerank only the top k (10, 20, 30, 40, 50) and compare Hits@10 / Hits@1.
    C. Would a deeper rerank (top 200) help? Where is the target when it is not in the top 10?
    D. Negative feedback: push the next search away from photos the judge rejected in earlier rounds,
       V' = normalize(V - alpha * mean(rejected image vectors)). alpha and the rejection threshold are
       chosen on a random half of the targets and reported on the other half.
       Offline caveat: the changed search changes only what the user is shown here; in a live run it
       would also change PlugIR's next question.

    PYTHONPATH=src python scripts/rerank_analysis.py --name qwen_user160 \
        --judgements results/vlm_rerank/rerank_3b_qwenuser.jsonl.gz results/vlm_rerank/rerank_3b_qwenuser251.jsonl.gz \
        --conversations results/conversations/plugir_qwen_qwenuser_targets_151_250.json \
                        results/conversations/plugir_qwen_qwenuser_targets_251_plus.json
"""
import argparse
import gzip
import json
from pathlib import Path
import random
import sys

import torch
from torch.nn.functional import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from vlm_judge import rerank_rank  # noqa: E402

ROUNDS = list(range(11))
DEPTH = 50
SEED = 42
ALPHAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
THRESHOLDS = [0.5, 0.8, 0.95]  # P(reject) needed to count a photo as a confident reject
BUCKETS = [(1, 1), (2, 5), (6, 10), (11, 20), (21, 50)]


def load(judgements, conversations):
    by, convs = {}, {}
    for path in judgements:
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                by.setdefault((r["target"], r["round"]), []).append(r)
    for path in conversations:
        convs.update({c["target"]: c for c in json.load(open(path))["conversations"]})
    targets = [t for t in convs if all(len(by.get((t, r), [])) == DEPTH for r in ROUNDS)]
    for items in by.values():
        items.sort(key=lambda r: r["blip_rank"])
    return by, convs, targets


def hits(ranks, targets, k):
    """Cumulative Hits@k per round (%): reached the top k at any round so far."""
    return [100 * sum(any(ranks[t][q] <= k for q in ROUNDS if q <= r) for t in targets) / len(targets) for r in ROUNDS]


def rerank_at_depth(items, depth):
    """Target's new rank when only PlugIR's top `depth` is reordered (accepted first, PlugIR order inside)."""
    base = items[0]["target_blip_rank"]
    if base > depth:
        return base
    return rerank_rank(items[:depth], "accept_first")


def stats(by, targets):
    out = {"by_round": [], "by_bucket": []}
    for r in ROUNDS:
        rows = [x for t in targets for x in by[(t, r)]]
        tgt = [x for x in rows if x["kind"] == "target"]
        other = [x for x in rows if x["kind"] != "target"]
        acc = [x for x in rows if x["label"] == "accept"]
        out["by_round"].append({"round": r, "target_in_top50": len(tgt),
            "target_accepted_%": round(100 * sum(x["label"] == "accept" for x in tgt) / max(len(tgt), 1), 1),
            "wrong_accepted_%": round(100 * sum(x["label"] == "accept" for x in other) / len(other), 1),
            "accepted_per_round": round(len(acc) / len(targets), 1)})
    for lo, hi in BUCKETS:
        rows = [x for t in targets for r in ROUNDS for x in by[(t, r)] if lo <= x["blip_rank"] <= hi]
        tgt = [x for x in rows if x["kind"] == "target"]
        other = [x for x in rows if x["kind"] != "target"]
        out["by_bucket"].append({"blip_rank": f"{lo}-{hi}" if lo != hi else str(lo), "target_cases": len(tgt),
            "target_accepted_%": round(100 * sum(x["label"] == "accept" for x in tgt) / max(len(tgt), 1), 1),
            "wrong_accepted_%": round(100 * sum(x["label"] == "accept" for x in other) / max(len(other), 1), 1)})
    moves = {"rescued_into_top10": 0, "pushed_out_of_top10": 0, "moved_up": 0, "moved_down": 0, "same": 0}
    for t in targets:
        for r in ROUNDS:
            items = by[(t, r)]
            base = items[0]["target_blip_rank"]
            if base > DEPTH:
                continue
            new = rerank_at_depth(items, DEPTH)
            if base > 10 >= new:
                moves["rescued_into_top10"] += 1
            elif base <= 10 < new:
                moves["pushed_out_of_top10"] += 1
            elif new < base:
                moves["moved_up"] += 1
            elif new > base:
                moves["moved_down"] += 1
            else:
                moves["same"] += 1
    out["target_moves_(target,round)_pairs"] = moves
    rejected = [x for t in targets for r in ROUNDS for x in by[(t, r)] if x["kind"] == "target" and x["label"] == "reject"]
    out["missed_target_p_reject_quantiles"] = [round(q, 3) for q in torch.tensor(
        [x["p_reject"] for x in rejected] or [float("nan")]).quantile(torch.tensor([.1, .5, .9])).tolist()]
    return out


def depth_curves(by, targets):
    curves = {}
    for depth in (0, 10, 20, 30, 40, 50):
        ranks = {t: [rerank_at_depth(by[(t, r)], depth) if depth else by[(t, r)][0]["target_blip_rank"]
                     for r in ROUNDS] for t in targets}
        curves[str(depth)] = {"hits10": hits(ranks, targets, 10), "hits1": hits(ranks, targets, 1)}
    return curves


def deeper_upper_bound(convs, targets):
    """Where the target sits when it is not in the top 10, and how many never-found targets a top-200 rerank could reach."""
    buckets = {"11-50": 0, "51-200": 0, "201-1000": 0, ">1000": 0}
    for t in targets:
        for s in convs[t]["states"]:
            k = s["target_rank"]
            if k <= 10:
                continue
            buckets["11-50" if k <= 50 else "51-200" if k <= 200 else "201-1000" if k <= 1000 else ">1000"] += 1
    never = [t for t in targets if all(s["target_rank"] > 10 for s in convs[t]["states"])]
    reach50 = sum(any(s["target_rank"] <= 50 for s in convs[t]["states"]) for t in never)
    reach200 = sum(any(s["target_rank"] <= 200 for s in convs[t]["states"]) for t in never)
    return {"not_in_top10_(target,round)_by_rank": buckets, "never_found_targets": len(never),
            "never_found_but_in_top50_some_round": reach50, "never_found_but_in_top200_some_round": reach200}


def negative_feedback(by, convs, targets):
    from agentir.cache import load_cache, read_json
    from agentir.retrieval import BlipRetriever
    config = read_json(ROOT / "experiment.json")
    cache = load_cache((ROOT / config["cache"]).resolve(), (ROOT / config["manifest"]).resolve())
    retriever = BlipRetriever(cache, device="cpu", local_files_only=True)
    index = {p: i for i, p in enumerate(cache.paths)}
    images = retriever.images
    queries = {t: retriever.embed_texts([s["query"] for s in convs[t]["states"]]) for t in targets}
    mismatches = 0

    def rank(vector, target_id):
        scores = vector @ images.T
        return int((scores > scores[target_id]).sum()) + 1

    def run(alpha, threshold, subset, include_current=False):
        ranks = {}
        for t in subset:
            tid, seen, row = index[t], [], []
            for r in ROUNDS:
                pool = seen + ([x for x in by[(t, r)] if x["p_reject"] >= threshold] if include_current else [])
                v = queries[t][r]
                if alpha and pool:
                    bad = normalize(images[[index[x["image"]] for x in pool]].mean(0), dim=-1)
                    v = normalize(v - alpha * bad, dim=-1)
                row.append(rank(v, tid))
                seen += [x for x in by[(t, r)] if x["p_reject"] >= threshold]
            ranks[t] = row
        return ranks

    base = run(0.0, 1.0, targets)
    for t in targets:
        mismatches += sum(base[t][r] != by[(t, r)][0]["target_blip_rank"] for r in ROUNDS)
    order = sorted(targets)
    random.Random(SEED).shuffle(order)
    tune, test = sorted(order[: len(order) // 2]), sorted(order[len(order) // 2:])
    grid = []
    for alpha in ALPHAS[1:]:
        for threshold in THRESHOLDS:
            h = hits(run(alpha, threshold, tune), tune, 10)
            grid.append({"alpha": alpha, "threshold": threshold, "tune_mean_hits10_rounds1_10": round(sum(h[1:]) / 10, 2)})
    base_tune = hits({t: base[t] for t in tune}, tune, 10)
    best = max(grid, key=lambda g: g["tune_mean_hits10_rounds1_10"])
    chosen = best if best["tune_mean_hits10_rounds1_10"] > sum(base_tune[1:]) / 10 else {"alpha": 0.0, "threshold": 1.0}
    nf_test = run(chosen["alpha"], chosen["threshold"], test)
    nf_test_current = run(chosen["alpha"], chosen["threshold"], test, include_current=True)
    base_test = {t: base[t] for t in test}
    diff = [any(nf_test[t][q] <= 10 for q in ROUNDS) - any(base_test[t][q] <= 10 for q in ROUNDS) for t in test]
    return {"rank_mismatches_vs_saved": mismatches, "tune_targets": len(tune), "test_targets": len(test),
            "baseline_tune_mean_hits10_rounds1_10": round(sum(base_tune[1:]) / 10, 2), "grid": grid, "chosen": chosen,
            "test": {"plugir": {"hits10": hits(base_test, test, 10), "hits1": hits(base_test, test, 1)},
                     "negative_feedback": {"hits10": hits(nf_test, test, 10), "hits1": hits(nf_test, test, 1)},
                     "negative_feedback_incl_current_round": {"hits10": hits(nf_test_current, test, 10),
                                                              "hits1": hits(nf_test_current, test, 1)}},
            "test_round10_hits10_only_nf": diff.count(1), "test_round10_hits10_only_plugir": diff.count(-1),
            "target_rejected_and_subtracted_(target,round)": sum(
                1 for t in test for r in ROUNDS for x in by[(t, r)]
                if x["kind"] == "target" and x["p_reject"] >= chosen["threshold"])}


def figures(name, summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grey, blue, orange = "#7a7a7a", "#2563eb", "#d97706"

    def curve(ax, values, label, color, style="-"):
        ax.plot(ROUNDS, values, ls=style, marker="o", ms=3.5, lw=2, color=color, label=label)
        ax.annotate(f"{values[-1]:.0f}", (10, values[-1]), textcoords="offset points", xytext=(6, -3), fontsize=8, color=color)

    def style(ax, title):
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xticks(ROUNDS); ax.set_xlim(-0.5, 11.2); ax.set_xlabel("Round (questions asked)")
        ax.grid(axis="y", color="#e5e5e5")
        for k in ("top", "right"):
            ax.spines[k].set_visible(False)

    # 1. Judge statistics by BLIP rank.
    fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=200)
    b = summary["A_judge_stats"]["by_bucket"]
    x = range(len(b))
    ax.bar([i - 0.2 for i in x], [r["target_accepted_%"] for r in b], 0.38, color=blue, label="Target accepted")
    ax.bar([i + 0.2 for i in x], [r["wrong_accepted_%"] for r in b], 0.38, color=grey, label="Wrong photo accepted")
    for i, r in zip(x, b):
        ax.text(i - 0.2, r["target_accepted_%"] + 1.5, f"{r['target_accepted_%']:.0f}", ha="center", fontsize=8)
        ax.text(i + 0.2, r["wrong_accepted_%"] + 1.5, f"{r['wrong_accepted_%']:.0f}", ha="center", fontsize=8)
    ax.set_xticks(list(x)); ax.set_xticklabels([r["blip_rank"] for r in b]); ax.set_xlabel("Photo's position in PlugIR's results")
    ax.set_ylabel("% accepted by the judge"); ax.set_ylim(0, 105); ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"Judge accept rates by position ({name})", fontsize=10, loc="left")
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "judge_accept_rates.png"); plt.close(fig)

    # 2. Depth.
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), dpi=200, sharey=False)
    colors = {"0": grey, "10": "#93c5fd", "20": "#60a5fa", "30": "#3b82f6", "40": "#1d4ed8", "50": "#1e3a8a"}
    for depth, c in summary["B_depth"].items():
        label = "PlugIR" if depth == "0" else f"rerank top {depth}"
        curve(axs[0], c["hits10"], label, colors[depth]); curve(axs[1], c["hits1"], label, colors[depth], "--")
    style(axs[0], f"Hits@10 by rerank depth ({name})"); style(axs[1], "Hits@1 by rerank depth")
    axs[0].set_ylabel("% of targets found"); axs[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "rerank_depth.png"); plt.close(fig)

    # 3. Negative feedback (test half).
    nf = summary["D_negative_feedback"]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    for key, label, color in (("plugir", "PlugIR", grey), ("negative_feedback", "negative feedback", orange)):
        curve(ax, nf["test"][key]["hits10"], f"{label}: Hits@10", color)
        curve(ax, nf["test"][key]["hits1"], f"{label}: Hits@1", color, "--")
    ch = nf["chosen"]
    style(ax, f"Negative feedback, {nf['test_targets']} test targets ({name}); "
              f"alpha={ch['alpha']}, P(reject)>={ch['threshold']}")
    ax.set_ylabel("% of targets found"); ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "negative_feedback.png"); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--judgements", nargs="+", required=True)
    parser.add_argument("--conversations", nargs="+", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--skip-feedback", action="store_true")
    args = parser.parse_args()
    by, convs, targets = load([ROOT / p for p in args.judgements], [ROOT / p for p in args.conversations])
    out = ROOT / "results" / "rerank_analysis" / args.name
    out.mkdir(parents=True, exist_ok=True)
    summary = {"name": args.name, "targets": len(targets), "A_judge_stats": stats(by, targets),
               "B_depth": depth_curves(by, targets), "C_deeper_rerank_upper_bound": deeper_upper_bound(convs, targets)}
    if not args.skip_feedback:
        summary["D_negative_feedback"] = negative_feedback(by, convs, targets)
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    if not args.skip_feedback:
        figures(args.name, summary, out)
    print(json.dumps({k: v for k, v in summary.items() if k != "B_depth"}, indent=1)[:6000])
    for depth, c in summary["B_depth"].items():
        print(f"depth {depth:>2}: H@10 r0 {c['hits10'][0]:.1f} r2 {c['hits10'][2]:.1f} r10 {c['hits10'][10]:.1f} | "
              f"H@1 r0 {c['hits1'][0]:.1f} r10 {c['hits1'][10]:.1f}")


if __name__ == "__main__":
    main()
