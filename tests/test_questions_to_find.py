"""Questions-to-find: first hits, the not-found cap, the judge's reordering rule and paired comparisons."""
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import questions_to_find as q  # noqa: E402


def test_first_hit_and_cap():
    ranks = [30, 12, 9, 1] + [1] * 7
    assert q.first_hit(ranks, 10) == 2 and q.first_hit(ranks, 1) == 3
    assert q.first_hit([50] * 11, 10) is None and q.capped(None) == q.NOT_FOUND


def test_judge_rule_moves_accepted_photos_first_and_keeps_ranks_below_50(tmp_path):
    rows = []
    for rnd in range(q.ROUNDS):
        # Target at rank 4; ranks 1-3 rejected, so the accepted target moves to the front.
        for rank, kind, label in [(1, "near_miss", "reject"), (2, "near_miss", "reject"), (3, "near_miss", "reject"),
                                  (4, "target", "accept"), (5, "near_miss", "accept")]:
            rows.append({"target": "t1", "round": rnd, "kind": kind, "label": label, "blip_rank": rank, "target_blip_rank": 4})
        # Target below the top 50: its rank is unchanged.
        rows.append({"target": "t2", "round": rnd, "kind": "near_miss", "label": "accept", "blip_rank": 1, "target_blip_rank": 70})
    path = tmp_path / "rerank.jsonl.gz"
    with gzip.open(path, "wt") as f:
        f.write("\n".join(json.dumps(r) for r in rows))
    base, judged = q.judge_ranks(path)
    assert base["t1"][0] == 4 and judged["t1"][0] == 1
    assert base["t2"][0] == judged["t2"][0] == 70


def test_compare_counts_sooner_and_reports_found_by_round():
    base = {"a": [20] * 11, "b": [5] * 11}
    ours = {"a": [20, 8] + [8] * 9, "b": [5] * 11}
    r = q.compare("x", "base", base, "ours", ours, 10)
    assert r["mean_questions"] == {"base": (11 + 0) / 2, "ours": (1 + 0) / 2}
    assert r["sooner_later_same"] == [1, 0, 1]
    assert r["found_by_round_pct"]["base"][10] == 50.0 and r["found_by_round_pct"]["ours"][1] == 100.0
    assert r["difference_ours_minus_baseline"][0] == -5.0


def test_reproduces_reported_hits_on_the_saved_runs():
    rows = {(r["comparison"], r["k"]): r for r in q.main()}
    agent = rows[("question agent", 10)]["found_by_round_pct"]
    assert agent["PlugIR"][10] == 80.7 and agent["answer-entropy agent"][10] == 78.2   # agent v2 README
    judge = rows[("vision judge", 10)]["found_by_round_pct"]
    assert judge["PlugIR"][0] == 75.8 and judge["+ vision judge"][0] == 81.8             # QWEN_USER_BASELINE.md
    users = rows[("simulated user", 1)]["found_by_round_pct"]
    assert users["BLIP-2 user"][10] == 60.0 and users["Qwen2.5-VL-3B user"][10] == 81.0
