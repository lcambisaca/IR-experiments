"""Side-by-side judge: fewer look-alikes accepted (follow-up to Matan's Nov 23 email).

The single-photo judge (vlm_judge.py) accepts the target ~85% of the time but also ~30% of wrong photos,
59% at rank 1. Here the vision model sees PlugIR's top 20 four at a time, as one numbered 2x2 grid, with
the dialogue, and answers which photo it is (1-4) or 0 for none. A photo's score is P(its number).
Every round is judged twice: groups in PlugIR order, and groups after a seeded shuffle; scores are
averaged so grid position does not decide.

Rules (fixed before any comparison ran). Only the top 20 is reordered; ranks below 20 never change.
    compare_winners (primary): photos with score >= 0.5 first, in PlugIR order, then the rest in PlugIR order.
    compare_sorted:            top 20 sorted by score.
    hybrid:                    single-judge accepted photos first, sorted by score, then the rest in PlugIR order.
    accept_first_top20:        the single-photo judge's rule at depth 20 (what we try to beat).

    PYTHONPATH=src python scripts/vlm_compare.py compare --conversations results/conversations/plugir_qwen_qwenuser_targets_151_250.json
    PYTHONPATH=src python scripts/vlm_compare.py score --judgements runs/vlm_judge/rerank_3b_qwenuser.jsonl  # CPU
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import vlm_judge as vj  # noqa: E402

DEPTH = 20
GROUP = 4
TILE = 448
MAX_PIXELS = 1024 * 28 * 28  # The 2x2 grid keeps each photo at roughly the single-judge resolution.
ROUNDS = list(range(11))
SEED = 42
PROMPT = ("A user is searching a photo collection for one specific photo. Everything the user has told us so far:\n"
          "{dialogue}\n\n"
          "The image shows four candidate photos, numbered 1 to 4. Which one is the photo the user is looking for? "
          "Reply with only its number (1, 2, 3 or 4), or 0 if none of them fits.")
OUT = ROOT / "runs" / "vlm_judge" / "compare_3b.jsonl"


def make_grid(paths):
    """2x2 grid with a large number in each tile's corner."""
    from PIL import Image, ImageDraw, ImageFont
    grid = Image.new("RGB", (2 * TILE, 2 * TILE), "white")
    try:
        font = ImageFont.load_default(size=64)
    except TypeError:
        font = ImageFont.load_default()
    for i, path in enumerate(paths):
        photo = Image.open(path).convert("RGB")
        photo.thumbnail((TILE - 8, TILE - 8))
        x, y = (i % 2) * TILE, (i // 2) * TILE
        grid.paste(photo, (x + (TILE - photo.width) // 2, y + (TILE - photo.height) // 2))
        draw = ImageDraw.Draw(grid)
        draw.rectangle([x + 4, y + 4, x + 84, y + 84], fill="black")
        draw.text((x + 26, y + 8), str(i + 1), fill="white", font=font)
    return grid


class GridJudge:
    def __init__(self):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(vj.MODELS["3b"], max_pixels=MAX_PIXELS)
        self.processor.tokenizer.padding_side = "left"
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            vj.MODELS["3b"], torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).eval().to("cuda")
        self.ids = [self.processor.tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(GROUP + 1)]
        assert len(set(self.ids)) == GROUP + 1, self.ids

    def __call__(self, dialogue, grids):
        """P(0..4) for each grid."""
        messages = [{"role": "user", "content": [{"type": "image"},
                     {"type": "text", "text": PROMPT.format(dialogue=dialogue)}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text] * len(grids), images=grids, padding=True, return_tensors="pt").to("cuda")
        with self.torch.inference_mode():
            logits = self.model(**inputs).logits[:, -1, :].float()
        return logits[:, self.ids].softmax(-1).tolist()


def groupings(names, key):
    """Two groupings of the top 20: PlugIR order, and a seeded shuffle."""
    shuffled = names[:]
    random.Random(f"{SEED}-{key}").shuffle(shuffled)
    return [[names[i:i + GROUP] for i in range(0, len(names), GROUP)],
            [shuffled[i:i + GROUP] for i in range(0, len(shuffled), GROUP)]]


def compare(args):
    retriever, index, image = vj.setup()
    judge = GridJudge()
    paths = retriever.cache.paths
    conversations = [c for f in args.conversations for c in json.load(open(ROOT / f))["conversations"]]
    if args.limit:
        conversations = conversations[:args.limit]
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.is_file():
        done = {(r["target"], r["round"]) for r in map(json.loads, open(out))}
    started, rounds_done, mismatches = time.time(), 0, 0
    with open(out, "a") as sink:
        for n, conv in enumerate(conversations, 1):
            target = index[conv["target"]]
            for r in ROUNDS:
                if (conv["target"], r) in done or r >= len(conv["states"]):
                    continue
                scores, top = vj.top_list(retriever, conv["states"][r]["query"], DEPTH)
                rank = int((scores > scores[target]).sum()) + 1
                mismatches += rank != conv["states"][r]["target_rank"]
                names = [paths[i] for i in top]
                with ThreadPoolExecutor(8) as pool:
                    files = dict(zip(names, pool.map(image, names)))
                score = {name: [] for name in names}
                none = []
                for grouping in groupings(names, f"{conv['target']}-{r}"):
                    grids = [make_grid([files[n_] for n_ in g]) for g in grouping]
                    for g, probs in zip(grouping, judge(vj.dialogue_text(conv, r), grids)):
                        none.append(probs[0])
                        for k, name in enumerate(g):
                            score[name].append(probs[k + 1])
                sink.write(json.dumps({"target": conv["target"], "round": r, "target_blip_rank": rank,
                    "saved_target_rank": conv["states"][r]["target_rank"], "p_none_mean": sum(none) / len(none),
                    "photos": [{"image": name, "blip_rank": k + 1, "kind": "target" if top[k] == target else "other",
                                "scores": score[name], "score": sum(score[name]) / len(score[name])}
                               for k, name in enumerate(names)]}) + "\n")
                rounds_done += 1
            sink.flush()
            rate = rounds_done / max(time.time() - started, 1) * 60
            print(f"{time.strftime('%H:%M:%S')} compare target {n}/{len(conversations)} rounds {rounds_done} "
                  f"({rate:.1f}/min) rank mismatches {mismatches}", flush=True)


def new_rank(row, single, rule):
    """Target's displayed rank after reordering PlugIR's top 20 with one rule."""
    base = row["target_blip_rank"]
    if base > DEPTH:
        return base
    photos = row["photos"]
    accepted = {x["image"] for x in single[:DEPTH] if x["label"] == "accept"}
    if rule == "compare_winners":
        key = lambda p: (p["score"] < 0.5, p["blip_rank"])
    elif rule == "compare_sorted":
        key = lambda p: (-p["score"], p["blip_rank"])
    elif rule == "hybrid":
        key = lambda p: (p["image"] not in accepted, -p["score"] if p["image"] in accepted else 0, p["blip_rank"])
    else:  # accept_first_top20
        key = lambda p: (p["image"] not in accepted, p["blip_rank"])
    return next(k for k, p in enumerate(sorted(photos, key=key), 1) if p["kind"] == "target")


def score(args):
    rows = {}
    opener = gzip.open if args.compare.endswith(".gz") else open
    for r in map(json.loads, opener(ROOT / args.compare, "rt")):
        rows[(r["target"], r["round"])] = r
    opener = gzip.open if args.judgements.endswith(".gz") else open
    single = {}
    for r in map(json.loads, opener(ROOT / args.judgements, "rt")):
        single.setdefault((r["target"], r["round"]), []).append(r)
    for items in single.values():
        items.sort(key=lambda x: x["blip_rank"])
    targets = sorted({t for t, _ in rows if all((t, r) in rows and len(single.get((t, r), [])) == 50 for r in ROUNDS)})
    rules = ["plugir", "accept_first_top20", "compare_winners", "compare_sorted", "hybrid"]
    ranks = {rule: {t: [rows[(t, r)]["target_blip_rank"] if rule == "plugir" else new_rank(rows[(t, r)], single[(t, r)], rule)
                        for r in ROUNDS] for t in targets} for rule in rules}
    hits = lambda rule, k: [100 * sum(any(ranks[rule][t][q] <= k for q in ROUNDS if q <= r) for t in targets) / len(targets)
                            for r in ROUNDS]
    table = {rule: {"hits10": hits(rule, 10), "hits1": hits(rule, 1)} for rule in rules}
    # Judge quality: how often the target wins its group vs how often a wrong photo does.
    win_t = [p["score"] >= 0.5 for t in targets for r in ROUNDS for p in rows[(t, r)]["photos"] if p["kind"] == "target"]
    win_o = [p["score"] >= 0.5 for t in targets for r in ROUNDS for p in rows[(t, r)]["photos"] if p["kind"] != "target"]
    rng = random.Random(SEED)
    boot = {}
    for rule in rules[1:]:
        out = []
        for r in ROUNDS:
            d = [any(ranks[rule][t][q] <= 10 for q in ROUNDS if q <= r) - any(ranks["plugir"][t][q] <= 10 for q in ROUNDS if q <= r)
                 for t in targets]
            b = sorted(sum(rng.choice(d) for _ in d) * 100 / len(d) for _ in range(2000))
            out.append([r, round(100 * sum(d) / len(d), 1), round(b[50], 1), round(b[1949], 1)])
        boot[rule] = out
    summary = {"targets": len(targets), "table": table,
               "target_wins_group_%": round(100 * sum(win_t) / max(len(win_t), 1), 1),
               "wrong_photo_wins_group_%": round(100 * sum(win_o) / max(len(win_o), 1), 1),
               "winners_per_round": round((sum(win_t) + sum(win_o)) / (len(targets) * len(ROUNDS)), 2),
               "hits10_minus_plugir_by_round [round, mean, 2.5%, 97.5%]": boot}
    dest = ROOT / args.output
    dest.parent.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(dest, "w"), indent=1)
    print(f"{len(targets)} targets; target wins its group {summary['target_wins_group_%']}%, "
          f"wrong photo wins {summary['wrong_photo_wins_group_%']}%, winners per round {summary['winners_per_round']}")
    for rule in rules:
        print(f"{rule:>19} H@10 " + " ".join(f"{x:5.1f}" for x in table[rule]["hits10"]))
        print(f"{'':>19} H@1  " + " ".join(f"{x:5.1f}" for x in table[rule]["hits1"]))
    if args.figure:
        figure(summary, ROOT / args.figure)


def figure(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = [("plugir", "PlugIR (Qwen user)", "#7a7a7a"), ("accept_first_top20", "single-photo judge, top 20", "#2563eb"),
            ("compare_winners", "side-by-side judge, top 20", "#d97706")]
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=200)
    ends = []
    for rule, label, color in show:
        for metric, style in (("hits10", "-"), ("hits1", "--")):
            y = summary["table"][rule][metric]
            ax.plot(ROUNDS, y, ls=style, marker="o", ms=3.5, lw=2, color=color,
                    label=f"{label}: {'Hits@10' if metric == 'hits10' else 'Hits@1'}")
            ends.append((y[-1], color))
    ends.sort()
    placed = []
    for y, color in ends:
        yy = max(y, placed[-1] + 2.6) if placed else y
        placed.append(yy)
        ax.annotate(f"{y:.0f}", xy=(10, y), xytext=(10.35, yy), fontsize=8, color=color, va="center")
    ax.set_title(f"Side-by-side vs single-photo judge, {summary['targets']} targets (151-250)", fontsize=10, loc="left")
    ax.set_xticks(ROUNDS); ax.set_xlim(-0.5, 11.4); ax.set_xlabel("Round (questions asked)")
    ax.set_ylabel("% of targets found"); ax.grid(axis="y", color="#e5e5e5")
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.text(0.5, 0.01, "Solid = reached top 10 at any round so far.  Dashed = reached #1.", ha="center", fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["compare", "score"])
    parser.add_argument("--conversations", nargs="+",
                        default=["results/conversations/plugir_qwen_qwenuser_targets_151_250.json"])
    parser.add_argument("--limit", type=int, default=0, help="first N targets only (smoke test)")
    parser.add_argument("--compare", default="runs/vlm_judge/compare_3b.jsonl")
    parser.add_argument("--judgements", default="runs/vlm_judge/rerank_3b_qwenuser.jsonl")
    parser.add_argument("--output", default="runs/vlm_judge/compare_3b.jsonl",
                        help="compare: judgements file; score: summary json")
    parser.add_argument("--figure", default="")
    args = parser.parse_args()
    if args.mode == "score" and args.output == parser.get_default("output"):
        args.output = "runs/vlm_judge/compare_3b_summary.json"  # Never overwrite the judgements.
    {"compare": compare, "score": score}[args.mode](args)
