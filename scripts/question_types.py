"""Which questions and answers move the target up? A descriptive analysis of every saved live round.

For each round (question t, answer t) we take the target's rank before (round t-1) and after (round t),
and record whether it moved up, down or stayed. Rounds are grouped by
  question type   colour, count, other objects, setting, action, people, type/material, other
                  (keyword rules, checked in that order, so "what colour is his shirt" is colour), and
  answer type     new detail (a content word not already in the caption, the question or an earlier
                  answer), nothing new (only repeats those), non-answer ("not visible", "no specified"),
                  or yes/no,
plus repeated questions (the same normalised question asked earlier in the same dialogue).

Dialogues (all live, 10 rounds, BLIP retriever, Qwen3-4B questioner and rewriter):
  PlugIR + BLIP-2 user (targets 31-150 and 151-250), PlugIR + Qwen2.5-VL-3B user (151-250),
  answer-entropy agent + BLIP-2 user (31-149).
The rank after a round also reflects PlugIR's rewrite of the whole dialogue, so this is descriptive,
not causal. Intervals are 95% cluster bootstraps over dialogues (5,000 resamples, seed 42).

    python scripts/question_types.py     # prints the tables, writes results/question_types/summary.json
"""
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONV = ROOT / "results" / "conversations"
OUT = ROOT / "results" / "question_types"
RESAMPLES = 5000
SEED = 42

DIALOGUES = [
    ("PlugIR", "BLIP-2", "plugir_qwen_targets_31_150.json"),
    ("PlugIR", "BLIP-2", "plugir_qwen_targets_151_250.json"),
    ("PlugIR", "Qwen2.5-VL-3B", "plugir_qwen_qwenuser_targets_151_250.json"),
    ("answer-entropy agent", "BLIP-2", "agent_v2_probe_vlm_targets_31_149.json"),
]

QUESTION_TYPES = [
    ("colour", r"\bcolou?rs?\b"),
    ("count", r"\bhow many\b|\bnumber of\b"),
    ("other objects", r"\bother objects?\b|\bwhat else\b|\bbesides\b|\banything else\b|\bwhat (?:objects|items)\b|\bother (?:items|things)\b"),
    ("setting", r"\bwhere\b|\blocation\b|\bsetting\b|\bbackground\b|\bindoors?\b|\boutdoors?\b|\benvironment\b|\btime of day\b|\bweather\b"),
    ("action", r"\bdoing\b|\baction\b|\bactivity\b|\bposture\b"),
    ("people", r"\bwho\b|\bperson\b|\bpeople\b|\bgender\b|\bage\b|\bwearing\b|\bclothing\b"),
    ("type / material", r"\btype of\b|\bkind of\b|\bmaterial\b|\bstyle\b|\bshape\b|\bsize\b|\bdesign\b|\bspecies\b|\bbreed\b|\bbrand\b"),
]
NON_ANSWER = re.compile(r"\bnot (?:visible|specified|sure|clear|shown)\b|\bno specified\b|\bunknown\b|\bcan(?:'|no)t\b|\bunclear\b|\bnone\b", re.I)
STOP = set("a an the and or of on in at to with is are was were be it its this that there their his her they he she "
           "by for from as into near next some two one image photo picture".split())


def words(text):
    return {w for w in re.findall(r"[a-z]+", (text or "").lower()) if w not in STOP}


def question_type(question):
    q = (question or "").lower()
    return next((name for name, pattern in QUESTION_TYPES if re.search(pattern, q)), "other")


def answer_type(answer, known):
    a = (answer or "").strip().lower().rstrip(".")
    if a in {"yes", "no"}:
        return "yes/no"
    if not a or NON_ANSWER.search(a):
        return "non-answer"
    return "new detail" if words(a) - known else "nothing new"


def normalise(question):
    return re.sub(r"[^a-z ]", "", re.sub(r"\*\*question:\*\*", "", (question or "").lower())).strip()


def rounds():
    """One record per live round: who asked, who answered, types, rank before and after."""
    out = []
    for questioner, user, name in DIALOGUES:
        for conv in json.loads((CONV / name).read_text())["conversations"]:
            states = conv["states"][:11]
            known, asked = words(conv["caption"]), set()
            for t in range(1, len(states)):
                s, before = states[t], states[t - 1]["target_rank"]
                if not s.get("question"):
                    continue
                q = normalise(s["question"])
                out.append({"dialogue": f"{name}|{conv['target']}", "questioner": questioner, "user": user,
                            "question_type": question_type(s["question"]), "repeat": q in asked,
                            "answer_type": answer_type(s.get("answer"), known | words(s["question"])),
                            "before": before, "after": s["target_rank"]})
                asked.add(q)
                known |= words(s["question"]) | words(s.get("answer"))
    return out


def summarise(records, key, seed=SEED):
    """Per group: rounds, share moved up / down, mean change in log10 rank, with cluster-bootstrap CIs."""
    by_dialogue = defaultdict(list)
    for r in records:
        by_dialogue[r["dialogue"]].append(r)
    dialogues = list(by_dialogue)

    def stats(sample):
        acc = defaultdict(lambda: [0, 0, 0, 0.0])  # rounds, up, down, sum of log change
        for d in sample:
            for r in by_dialogue[d]:
                a = acc[key(r)]
                a[0] += 1
                a[1] += r["after"] < r["before"]
                a[2] += r["after"] > r["before"]
                a[3] += math.log10(r["after"]) - math.log10(r["before"])
        return {g: (100 * up / n, 100 * down / n, change / n, n) for g, (n, up, down, change) in acc.items()}

    point = stats(dialogues)
    rng = random.Random(seed)
    boots = defaultdict(lambda: ([], [], []))
    for _ in range(RESAMPLES):
        for g, (up, down, change, _n) in stats(rng.choices(dialogues, k=len(dialogues))).items():
            boots[g][0].append(up); boots[g][1].append(down); boots[g][2].append(change)
    ci = lambda xs: [round(sorted(xs)[int(0.025 * len(xs))], 3), round(sorted(xs)[int(0.975 * len(xs)) - 1], 3)]
    total = sum(v[3] for v in point.values())
    return {g: {"rounds": n, "share_pct": round(100 * n / total, 1),
                "moved_up_pct": round(up, 1), "moved_up_ci": ci(boots[g][0]),
                "moved_down_pct": round(down, 1), "moved_down_ci": ci(boots[g][1]),
                "mean_log10_rank_change": round(change, 3), "mean_log10_rank_change_ci": ci(boots[g][2])}
            for g, (up, down, change, n) in sorted(point.items(), key=lambda kv: -kv[1][3])}


def main():
    recs = rounds()
    tables = {
        "question type (all dialogues)": summarise(recs, lambda r: r["question_type"]),
        "answer type, BLIP-2 user": summarise([r for r in recs if r["user"] == "BLIP-2"], lambda r: r["answer_type"]),
        "answer type, Qwen2.5-VL-3B user": summarise([r for r in recs if r["user"] == "Qwen2.5-VL-3B"], lambda r: r["answer_type"]),
        "repeated question (all dialogues)": summarise(recs, lambda r: "repeat" if r["repeat"] else "new question"),
        "question type mix by questioner (BLIP-2 user, PlugIR 31-150 vs agent 31-149)": summarise(
            [r for r in recs if r["user"] == "BLIP-2" and "151_250" not in r["dialogue"]],
            lambda r: f"{r['questioner']}: {r['question_type']}"),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"rounds": len(recs), "tables": tables}, indent=1))
    print(f"{len(recs)} live rounds. Moved up/down = share of rounds where the target's rank improved/worsened; "
          "change = mean change in log10 rank (negative = better).")
    for title, table in tables.items():
        print(f"\n{title}")
        for g, s in table.items():
            print(f"  {g:44s} n={s['rounds']:5d} ({s['share_pct']:4.1f}%)  up {s['moved_up_pct']:5.1f}%  "
                  f"down {s['moved_down_pct']:5.1f}%  change {s['mean_log10_rank_change']:+.3f} "
                  f"[{s['mean_log10_rank_change_ci'][0]:+.3f}, {s['mean_log10_rank_change_ci'][1]:+.3f}]")
    return recs, tables


if __name__ == "__main__":
    main()
