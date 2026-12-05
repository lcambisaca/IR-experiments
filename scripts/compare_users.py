"""Live PlugIR with the BLIP-2 user vs the Qwen2.5-VL user on the same targets (Table 4, CPU).

    python scripts/compare_users.py
"""
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1] / "results" / "conversations"
BLOCKS = [
    ("Targets 31-150, Qwen2.5-VL-7B user",
     ROOT / "plugir_qwen_targets_31_150.json", ROOT / "plugir_qwen_vl_user_targets_31_150.json"),
    ("Targets 151-250, Qwen2.5-VL-3B user",
     ROOT / "plugir_qwen_targets_151_250.json", ROOT / "plugir_qwen_qwenuser_targets_151_250.json"),
]
ROUNDS = range(11)
RESAMPLES = 10_000


def ranks(path):
    return {c["target"]: [s["target_rank"] for s in c["states"]] for c in json.load(open(path))["conversations"]}


def hit(row, k, t):
    """The target reached the top k at any round up to t."""
    return any(x <= k for x in row[:t + 1])


def paired(blip2, qwen, k, t, seed=0):
    diff = [hit(qwen[i], k, t) - hit(blip2[i], k, t) for i in range(len(qwen))]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(diff) for _ in diff) * 100 / len(diff) for _ in range(RESAMPLES))
    lo, hi = boots[int(0.025 * RESAMPLES)], boots[int(0.975 * RESAMPLES) - 1]
    return 100 * sum(diff) / len(diff), lo, hi, diff.count(1), diff.count(-1)


def main():
    for title, blip2_path, qwen_path in BLOCKS:
        blip2, qwen = ranks(blip2_path), ranks(qwen_path)
        targets = sorted(set(blip2) & set(qwen))
        b, q = [blip2[t] for t in targets], [qwen[t] for t in targets]
        print(f"\n{title}, n = {len(targets)}")
        for name, rows in (("BLIP-2", b), ("Qwen", q)):
            print(f"  {name:<7}Hits@10   " + " ".join(f"{100 * sum(hit(r, 10, t) for r in rows) / len(rows):5.1f}" for t in ROUNDS))
            print(f"  {'':<7}Hits@1    " + " ".join(f"{100 * sum(hit(r, 1, t) for r in rows) / len(rows):5.1f}" for t in ROUNDS))
            print(f"  {'':<7}Recall@10 " + " ".join(f"{100 * sum(r[t] <= 10 for r in rows) / len(rows):5.1f}" for t in ROUNDS))
        for label, k, t in (("Hits@10, R1", 10, 1), ("Hits@10, R10", 10, 10), ("Hits@1, R10", 1, 10)):
            d, lo, hi, gained, lost = paired(b, q, k, t)
            print(f"  Qwen - BLIP-2, {label:<12} {d:+5.1f} [{lo:+.1f}, {hi:+.1f}]  gained {gained}, lost {lost}")


if __name__ == "__main__":
    main()
