#!/usr/bin/env python3
"""Analyze completed live runs without models, tensor libraries, or network calls.

All comparisons resample complete target trajectories. The audit CSV is an unlabeled,
stratified sample for human inspection; long answers are a heuristic, not an error label.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import mean


METHODS = ("plugir", "plugir+mix", "agent_v2", "agent_v2+mix")
COMPARISONS = (("plugir+mix", "plugir"), ("agent_v2", "plugir"),
               ("agent_v2+mix", "agent_v2"), ("agent_v2+mix", "plugir+mix"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized_question(text):
    return " ".join(re.findall(r"\w+", (text or "").casefold()))


def first_hit(ranks, k=10):
    """Questions before first success; failures cost one beyond the final budget."""
    return next((i for i, rank in enumerate(ranks) if rank <= k), len(ranks))


def bri(ranks):
    """Upstream trapezoidal integral of log best-so-far one-based rank."""
    if len(ranks) < 2:
        return None
    best, values = math.inf, []
    for rank in ranks:
        best = min(best, rank)
        values.append(math.log(best))
    return sum((a + b) / 2 for a, b in zip(values, values[1:])) / (len(values) - 1)


def read_ranks(path, methods=METHODS):
    """Validate trajectories, then explicitly select the common target cohort."""
    tables = {method: {} for method in methods}
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        rounds = [field for field in fields if field.startswith("round_")]
        if rounds != [f"round_{i}" for i in range(len(rounds))] or len(rounds) < 2:
            raise ValueError("Expected consecutive round_0..round_T columns and at least two states.")
        for row in reader:
            method = row["method"]
            if method not in tables:
                continue
            target = row["target"]
            if not target or target in tables[method]:
                raise ValueError(f"Empty or duplicate target for {method}: {target!r}")
            try:
                values = [int(row[field]) for field in rounds]
            except (ValueError, TypeError) as error:
                raise ValueError("Every rank must be an integer.") from error
            if any(value < 1 for value in values):
                raise ValueError("Every rank must be positive and one based.")
            tables[method][target] = values
    if any(not table for table in tables.values()):
        raise ValueError("Every requested method must have at least one target.")
    common = sorted(set.intersection(*(set(table) for table in tables.values())))
    if not common:
        raise ValueError("Methods have no common targets.")
    for target in common:
        if len({tables[method][target][0] for method in methods}) != 1:
            raise ValueError(f"Methods have different initial ranks for {target}.")
    excluded = {method: sorted(set(table) - set(common)) for method, table in tables.items()}
    return {method: {target: table[target] for target in common} for method, table in tables.items()}, excluded


def target_metrics(ranks):
    values = {f"final_recall@{k}": float(ranks[-1] <= k) for k in (1, 10, 100)}
    values["final_hits@10"] = float(min(ranks) <= 10)
    values["mean_recall@10_rounds_1_T"] = mean(float(rank <= 10) for rank in ranks[1:])
    values["questions_to_first_hit@10_capped"] = first_hit(ranks)
    values["BRI"] = bri(ranks)
    return values


def summarize(table):
    trajectories = list(table.values())
    easy = [r for r in trajectories if r[0] <= 10]
    hard = [r for r in trajectories if r[0] > 10]
    per_target = [target_metrics(r) for r in trajectories]
    result = {key: mean(row[key] for row in per_target) for key in per_target[0]}
    result.update(n_targets=len(table), n_states=len(trajectories[0]),
                  initial_successes=len(easy), initially_hard=len(hard),
                  initial_successes_retained_final=sum(r[-1] <= 10 for r in easy),
                  initial_successes_lost_final=sum(r[-1] > 10 for r in easy),
                  hard_targets_ever_recovered=sum(min(r[1:]) <= 10 for r in hard),
                  hard_targets_recovered_final=sum(r[-1] <= 10 for r in hard))
    result["initial_success_retention_fraction"] = result["initial_successes_retained_final"] / len(easy) if easy else None
    result["hard_recovery_ever_fraction"] = result["hard_targets_ever_recovered"] / len(hard) if hard else None
    result["hard_recovery_final_fraction"] = result["hard_targets_recovered_final"] / len(hard) if hard else None
    return result


def paired_bootstrap(differences, *, samples=5000, seed=42):
    """Percentile CI for the mean paired target difference, in input units."""
    if not differences or samples < 2:
        raise ValueError("Need target differences and at least two bootstrap samples.")
    rng = random.Random(seed)
    n = len(differences)
    values = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    return {"difference": mean(differences),
            "ci95": [values[int(0.025 * samples)], values[min(samples - 1, int(0.975 * samples))]]}


def per_round_rows(method, table):
    trajectories = list(table.values())
    rows = []
    for rnd in range(len(trajectories[0])):
        rows.append({"method": method, "round": rnd, "n_targets": len(table),
                     **{f"recall@{k}_percent": 100 * mean(r[rnd] <= k for r in trajectories) for k in (1, 10, 100)},
                     "hits@10_percent": 100 * mean(min(r[:rnd + 1]) <= 10 for r in trajectories)})
    return rows


def load_conversations(path, table, method):
    rows = json.loads(Path(path).read_text())["conversations"]
    selected, seen = {}, set()
    for row in rows:
        target = row["target"]
        if target in seen:
            raise ValueError(f"Duplicate conversation target: {target}")
        seen.add(target)
        if target not in table:
            continue
        states = row["states"]
        if len(states) != len(table[target]) or [s["round"] for s in states] != list(range(len(states))):
            raise ValueError(f"Incomplete or reordered states for {target}.")
        if [s["target_rank"] for s in states] != table[target]:
            raise ValueError(f"Conversation ranks disagree with CSV for {method}/{target}.")
        selected[target] = row
    if set(selected) != set(table):
        raise ValueError(f"Conversations do not cover common cohort for {method}.")
    return selected


def question_analysis(method, conversations, table):
    records, pool_sizes = [], []
    for target in sorted(conversations):
        row, asked = conversations[target], set()
        for state in row["states"][1:]:
            question = state.get("question") or ""
            key = normalized_question(question)
            repeated = bool(key) and key in asked
            if key:
                asked.add(key)
            answer = state.get("answer") or ""
            pool = {normalized_question(q) for q in state.get("candidate_questions", []) if normalized_question(q)}
            pool_sizes.append(len(pool))
            rnd = state["round"]
            records.append({"method": method, "target": target, "round": rnd,
                            "initial_top10": table[target][0] <= 10,
                            "phase": "early" if rnd <= 3 else "middle" if rnd <= 7 else "late",
                            "caption": row["caption"], "question": question, "answer": answer,
                            "previous_query": row["states"][rnd - 1]["query"], "query": state["query"],
                            "rank_before": table[target][rnd - 1], "rank_after": table[target][rnd],
                            "exact_normalized_repeat": repeated,
                            "long_answer_ge7_words_heuristic": len(re.findall(r"\w+", answer)) >= 7,
                            "distinct_normalized_proposed_questions": len(pool)})
    return {"n_rounds": len(records), "exact_normalized_repeat_count": sum(r["exact_normalized_repeat"] for r in records),
            "long_answer_ge7_words_count": sum(r["long_answer_ge7_words_heuristic"] for r in records),
            "mean_distinct_normalized_proposed_questions": mean(pool_sizes),
            "single_distinct_question_rounds": sum(size == 1 for size in pool_sizes),
            "caution": "Long answers are an unvalidated heuristic, not an error or non-answer label; exact repeats miss semantic repeats."}, records


def audit_sample(records, seed=42, per_stratum=5):
    """Sample each method x phase x initial-success stratum; no semantic labels generated."""
    strata = {}
    for record in records:
        strata.setdefault((record["method"], record["phase"], record["initial_top10"]), []).append(record)
    rng, result = random.Random(seed), []
    for key, candidates in sorted(strata.items()):
        for row in rng.sample(candidates, min(per_stratum, len(candidates))):
            result.append({**row, "review_question_quality": "", "review_answer_correctness": "",
                           "review_rewrite_fidelity": "", "review_notes": ""})
    return result


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=root.parent / "IR-plugir")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    source = args.source_root.resolve()
    rank_path = source / "results/agent_v2_vlm_probe/per_target_ranks.csv"
    conv_dir = source / "results/live_experiments/conversations"
    conversation_paths = {"plugir": conv_dir / "plugir_qwen_targets_31_150.json",
                          "agent_v2": conv_dir / "agent_v2_probe_vlm_targets_31_149.json"}
    tables, excluded = read_ranks(rank_path)
    summaries = {method: summarize(table) for method, table in tables.items()}
    differences = {}
    for left, right in COMPARISONS:
        left_values = {t: target_metrics(r) for t, r in tables[left].items()}
        right_values = {t: target_metrics(r) for t, r in tables[right].items()}
        result = {}
        for metric in next(iter(left_values.values())):
            unit = "questions" if metric.startswith("questions") else "log_rank" if metric == "BRI" else "percentage_points"
            scale = 1 if unit != "percentage_points" else 100
            delta = [scale * (left_values[t][metric] - right_values[t][metric]) for t in tables[left]]
            result[metric] = {"units": unit, **paired_bootstrap(delta, samples=args.bootstrap, seed=args.seed)}
        differences[f"{left} minus {right}"] = result
    diagnostics, audit_rows = {}, []
    for method, path in conversation_paths.items():
        convs = load_conversations(path, tables[method], method)
        diagnostics[method], rows = question_analysis(method, convs, tables[method])
        audit_rows.extend(rows)
    output = args.output or root / "runs/local_analysis" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = output.resolve()
    if not output.is_relative_to(root / "runs"):
        raise ValueError("Outputs must remain under this repository's runs directory.")
    output.mkdir(parents=True, exist_ok=False)
    report = {"description": "Exploratory reanalysis of already examined live trajectories; not a fresh test.",
              "provenance": {"source_root": str(source), "seed": args.seed, "bootstrap_samples": args.bootstrap,
                             "inputs": {str(p): sha256(p) for p in [rank_path, *conversation_paths.values()]},
                             "analysis_source_sha256": sha256(__file__)},
              "targets": list(tables["plugir"]), "excluded_targets": excluded,
              "metric_units": "Recall/Hits summaries are fractions; paired differences explicitly give units. BRI lower is better; first-hit questions include state-0 successes and cap failures at 11.",
              "summary": summaries, "paired_differences": differences, "question_diagnostics": diagnostics}
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    rows = [row for method, table in tables.items() for row in per_round_rows(method, table)]
    for filename, content in (("metrics.csv", rows), ("manual_audit_sample.csv", audit_sample(audit_rows, args.seed))):
        with (output / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(content[0]))
            writer.writeheader()
            writer.writerows(content)
    print(f"Analyzed {len(tables['plugir'])} common targets; outputs: {output}")
    for method, values in summaries.items():
        print(f"{method:15} R10={100 * values['final_recall@10']:.2f}% H10={100 * values['final_hits@10']:.2f}% "
              f"BRI={values['BRI']:.4f} questions={values['questions_to_first_hit@10_capped']:.3f}")


if __name__ == "__main__":
    main()
