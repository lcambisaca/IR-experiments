#!/usr/bin/env python3
"""Offline-oracle question-headroom diagnostic on completed development states.

This worker is NOT an online question selector. Known target pixels answer each
candidate question solely to measure an offline upper bound. The original
checksum-verified PlugIR answer/reconstruction helpers and pinned transports are
used unchanged. A saved-policy control is replayed exactly before alternatives.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".writing")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def normalized_question(question):
    return " ".join(question.split()).casefold()


def question_subset(state, maximum=4):
    """Include the selected control before bounded exact-normalized alternatives."""
    if not 1 <= maximum <= 4:
        raise ValueError("At most four questions per state")
    selected = state.get("question")
    if not isinstance(selected, str) or not selected.strip():
        raise ValueError("Missing selected question")
    result, seen = [], set()
    for question in [selected, *state.get("candidate_questions", [])]:
        if not isinstance(question, str) or not question.strip():
            continue
        key = normalized_question(question)
        if key not in seen:
            result.append(question)
            seen.add(key)
        if len(result) >= maximum:
            break
    return result


def prefix_dialogue(value, question_round):
    """Only the caption and already answered turns enter a counterfactual update."""
    states = value["states"]
    if not 1 <= question_round < len(states):
        raise ValueError("Question round outside completed states")
    prefix = [states[0]["query"]]
    prefix += [s["question"] + " " + s["answer"] for s in states[1:question_round]]
    if "dialog" in value and value["dialog"][:question_round] != prefix:
        raise ValueError("Saved dialogue does not match reconstructed historical prefix")
    return prefix


def original_reconstruction_slot(state):
    """Recover original RNG slot, needed for upstream's stochastic fallback."""
    calls = [v["request"] for v in state.get("llm_calls", [])
             if v.get("request", {}).get("upstream_function") == "reconstruct_dialog"]
    if len(calls) != 1:
        raise ValueError("Need exactly one original reconstruct_dialog trace for strict control replay")
    request = calls[0]
    slot = request["slot"]
    if not {"case", "round", "ordinal"} <= set(slot):
        raise ValueError("Missing original Qwen RNG slot")
    return dict(slot)


def load_cases(input_run, maximum=20):
    """One deterministic question state per target; question rounds cycle 1,3,5."""
    if not 1 <= maximum <= 20:
        raise ValueError("At most twenty development cases")
    folder = Path(input_run) / "workspace/runs/live_upstream"
    if not folder.is_dir():
        folder = Path(input_run) / "runs/live_upstream"
    rows = {}
    for path in sorted(folder.glob("*/dialogues/*.json")):
        value = json.loads(path.read_text())
        if value.get("status") != "complete" or len(value.get("states", [])) != 11:
            continue
        if value["identity"].get("selection", "plugir_kl") != "plugir_kl":
            continue
        if [v["round"] for v in value["states"]] != list(range(11)):
            raise ValueError("Reordered saved states")
        target = value["identity"]["target"]
        if target in rows:
            raise ValueError("Duplicate completed KL target")
        rows[target] = (path, value)
    if not rows:
        raise ValueError("No complete eleven-state KL checkpoints")
    result = []
    for index, target in enumerate(sorted(rows)[:maximum]):
        path, value = rows[target]
        rnd = (1, 3, 5)[index % 3]
        state = value["states"][rnd]
        prefix = prefix_dialogue(value, rnd)
        slot = original_reconstruction_slot(state)
        if slot["round"] != rnd - 1:
            raise ValueError("Original trace round does not match the selected saved state")
        result.append({"case_id": identity({"target": target, "question_round": rnd})[:20],
                       "target": target, "question_round": rnd,
                       "source_checkpoint": str(path.resolve()), "source_sha256": sha(path),
                       "value": value, "prefix": prefix, "slot": slot})
    return result


def summarize(cases, records):
    complete = []
    for case in cases:
        rows = [records.get(case["case_id"] + ":" + str(j))
                for j in range(len(case["questions"]))]
        if any(row is None for row in rows):
            continue
        selected = rows[0]
        if "control_parity" in selected and not all(selected["control_parity"].values()):
            continue
        best = min(rows, key=lambda row: row["rank_after"])
        complete.append({"case_id": case["case_id"], "target": case["target"],
            "question_round": case["question_round"], "questions_evaluated": len(rows),
            "prefix_ever_top10": case["prefix_ever_top10"],
            "rank_before": selected["rank_before"], "selected_rank": selected["rank_after"],
            "oracle_best_rank": best["rank_after"], "oracle_question": best["question"],
            "selected_best_tie": selected["rank_after"] == best["rank_after"],
            "log_rank_headroom": math.log(selected["rank_after"]) - math.log(best["rank_after"]),
            "selected_new_hit10": not case["prefix_ever_top10"] and selected["rank_after"] <= 10,
            "oracle_new_hit10": not case["prefix_ever_top10"] and best["rank_after"] <= 10})
    n = len(complete)
    return {"n_cases": len(cases), "n_targets": len({v["target"] for v in cases}),
            "n_complete": n, "n_branches": len(records), "completed_cases": n,
            "completed_branches": len(records),
            "cases_with_multiple_questions": sum(v["questions_evaluated"] > 1 for v in complete),
            "mean_log_rank_headroom": sum(v["log_rank_headroom"] for v in complete) / n if n else None,
            "selected_new_hits10": sum(v["selected_new_hit10"] for v in complete),
            "oracle_new_hits10": sum(v["oracle_new_hit10"] for v in complete),
            "never_successful_prefix_cases": sum(not v["prefix_ever_top10"] for v in complete),
            "cases": complete}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--input-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-cases", type=int, default=20)
    parser.add_argument("--max-questions", type=int, default=4)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.max_cases <= 20 or not 1 <= args.max_questions <= 4:
        parser.error("Limit to twenty cases and four questions per case")
    root, output = args.root.resolve(), args.output.resolve()
    sys.path.insert(0, str(root / "src"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    cases = load_cases(args.input_run, args.max_cases)
    public_cases = []
    for case in cases:
        rnd, value = case["question_round"], case["value"]
        questions = question_subset(value["states"][rnd], args.max_questions)
        case["questions"] = questions
        case["prefix_ever_top10"] = any(s["target_rank"] <= 10 for s in value["states"][:rnd])
        public_cases.append({key: value for key, value in case.items() if key != "value"})
    manifest = {"kind": "offline_oracle_question_headroom_v1", "worker_sha256": sha(__file__),
                "root": str(root), "input_run": str(args.input_run.resolve()),
                "max_cases": args.max_cases, "max_questions": args.max_questions,
                "cases": public_cases,
                "source_sha256": {name: sha(root / name) for name in
                    ("src/agentir/live_models.py", "src/agentir/live.py", "src/agentir/plugir_upstream.py",
                     "src/agentir/retrieval.py", "experiment.json", "third_party/PlugIR/generate_dialog.py")}}
    if args.plan_only:
        print(json.dumps(manifest, indent=2))
        return 0
    import torch
    from PIL import Image
    from types import SimpleNamespace
    from typing import Optional
    from torch.nn.functional import normalize
    from agentir.cache import digest, load_cache, read_json
    from agentir.live import resolve_target_image
    from agentir.live_models import Qwen3, Blip2Answerer, QWEN_ID, QWEN_REVISION, BLIP2_ID, BLIP2_REVISION
    from agentir.plugir_upstream import load_generator, bind_original_text_encoder, provenance
    from agentir.retrieval import BlipRetriever, ranks_for_targets
    import importlib.metadata as md
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable; no counterfactual inference started")
    manifest.update(models={"qwen": [QWEN_ID, QWEN_REVISION], "answerer": [BLIP2_ID, BLIP2_REVISION]},
                    runtime={"torch": str(torch.__version__), "transformers": md.version("transformers")},
                    upstream=provenance())
    config = read_json(root / "experiment.json")
    cache = load_cache(root / config["cache"], root / config["manifest"])
    manifest["cache"] = cache.report
    if args.preflight_only:
        from huggingface_hub import snapshot_download
        models = []
        for model, revision in ((cache.report["model"], cache.revision), (QWEN_ID, QWEN_REVISION),
                                (BLIP2_ID, BLIP2_REVISION)):
            local = Path(snapshot_download(model, revision=revision, local_files_only=True))
            if not (local / "config.json").is_file():
                raise ValueError("Missing model config: " + model)
            indexes = list(local.glob("*model*.index.json"))
            if indexes:
                for index in indexes:
                    shards = set(json.loads(index.read_text())["weight_map"].values())
                    if any(not (local / shard).is_file() for shard in shards):
                        raise ValueError("Missing model shard: " + model)
            elif not list(local.glob("*.safetensors")) and not list(local.glob("pytorch_model*.bin")):
                raise ValueError("Missing model weights: " + model)
            models.append({"model": model, "revision": revision, "path": str(local)})
        for case in cases:
            image = resolve_target_image(root / "data/images", case["target"], download=False)
            if digest(image) != case["value"]["identity"]["image_sha256"]:
                raise ValueError("Target image differs from historical control")
            settings = case["value"]["identity"]["settings"]
            if not settings["reconstruct"]:
                raise ValueError("Headroom worker requires the original reconstructed-query policy")
        # Executing only checksum-verified definitions validates prompt structure
        # and availability; no model is constructed or inference requested.
        from transformers import BlipForImageTextRetrieval
        original_ns = {"torch": torch, "normalize": normalize, "Optional": Optional,
                       "Image": Image, "time": time, "BlipForImageTextRetrieval": BlipForImageTextRetrieval}
        load_generator(original_ns)
        result = {"status": "preflight_passed", "n_cases": len(cases),
                  "n_targets": len(cases), "max_branches": sum(len(v["questions"]) for v in cases),
                  "models": models, "manifest_sha256": identity(manifest)}
        save(output / "preflight.json", result)
        print(json.dumps(result, indent=2))
        return 0
    output.mkdir(parents=True, exist_ok=True)
    identity_path = output / "identity.json"
    if identity_path.exists() and read_json(identity_path) != manifest:
        raise ValueError("Output identity differs; use a fresh output directory")
    save(identity_path, manifest)
    # BLIP remains on CPU so Qwen and BLIP-2 do not compete with retrieval VRAM.
    retriever = BlipRetriever(cache, device="cpu", batch_size=8, threads=4, local_files_only=True)
    questioner = Qwen3(output / "qwen_calls", device="cuda", offline=True,
                       seed=cases[0]["value"]["identity"]["settings"]["seed"])
    answerer = Blip2Answerer(output / "blip2_calls", device="cuda", offline=True)
    namespace = {"torch": torch, "normalize": normalize, "Optional": Optional, "Image": Image,
                 "time": time, "BlipForImageTextRetrieval": type(retriever.model),
                 "openai": SimpleNamespace(ChatCompletion=questioner), "device": answerer.device,
                 "SEED": questioner.seed}
    original_answer, _, _ = load_generator(namespace)
    bind_original_text_encoder(namespace, retriever)
    path_to_id = {name: i for i, name in enumerate(cache.paths)}

    def rank(text, target):
        with torch.inference_mode():
            vector = normalize(namespace["get_text_features"](text), dim=-1)
            return int(ranks_for_targets((vector @ retriever.images.T).cpu(), [path_to_id[target]])[0])

    records = {}
    for path in sorted((output / "branches").glob("*.json")):
        record = read_json(path)
        if record["manifest_sha256"] != identity(manifest):
            raise ValueError("Cached branch identity mismatch")
        if record.get("kind") == "selected_control" and not all(record.get("control_parity", {}).values()):
            raise ValueError("Cached selected control failed parity; use a fresh corrected study")
        records[record["key"]] = record
    status, error = "running", None
    started = utc()
    try:
        parity = []
        for case in cases:
            rnd = case["question_round"]
            for j in (rnd - 1, rnd):
                state = case["value"]["states"][j]
                actual = rank(state["query"], case["target"])
                parity.append({"case_id": case["case_id"], "round": j,
                               "saved": state["target_rank"], "recomputed": actual})
        save(output / "parity.json", {"states": len(parity), "rows": parity,
             "mismatches": sum(v["saved"] != v["recomputed"] for v in parity)})
        if any(v["saved"] != v["recomputed"] for v in parity):
            raise ValueError("Saved-query rank parity failed before inference")
        for case in cases:
            rnd, value, slot = case["question_round"], case["value"], case["slot"]
            state, previous = value["states"][rnd], value["states"][rnd - 1]
            image = resolve_target_image(root / "data/images", case["target"], download=False)
            if digest(image) != value["identity"]["image_sha256"]:
                raise ValueError("Target image differs from original control")
            for index, question in enumerate(case["questions"]):
                key = case["case_id"] + ":" + str(index)
                if key in records:
                    continue
                branch_started = time.perf_counter()
                questioner.park()
                answer = answerer.answer_original(original_answer, image, previous["query"] + ". " + question)
                answerer.park()
                questioner.seed = value["identity"]["settings"]["seed"]
                namespace["SEED"] = questioner.seed
                questioner.begin_round(slot["round"], slot["case"])
                questioner.ordinal = slot["ordinal"]
                history = case["prefix"] + [question + " " + answer]
                query = namespace["reconstruct_dialog"](history)
                fallback = query == previous["query"]
                if fallback:
                    query = namespace["paraphrase"](query)
                questioner.park()
                after = rank(query, case["target"])
                record = {"key": key, "manifest_sha256": identity(manifest), "case_id": case["case_id"],
                    "target": case["target"], "question_round": rnd, "branch_index": index,
                    "kind": "selected_control" if index == 0 else "counterfactual_oracle",
                    "question": question, "answer": answer, "query": query, "paraphrase_fallback": fallback,
                    "rank_before": previous["target_rank"], "rank_after": after,
                    "saved_selected_answer": state["answer"] if index == 0 else None,
                    "saved_selected_query": state["query"] if index == 0 else None,
                    "saved_selected_rank": state["target_rank"] if index == 0 else None,
                    "seconds": time.perf_counter() - branch_started,
                    "completed": utc()}
                if index == 0:
                    record["control_parity"] = {"answer": answer == state["answer"],
                                               "query": query == state["query"],
                                               "rank": after == state["target_rank"]}
                save(output / "branches" / (key.replace(":", "_") + ".json"), record)
                records[key] = record
                if index == 0 and not all(record["control_parity"].values()):
                    raise ValueError("Selected answer/rewrite replay differs from historical control; alternatives halted")
                save(output / "report.json", {"status": "running", "started": started,
                    "interpretation": "Development offline-oracle one-step diagnostic, not a deployable selector or live turn reduction.",
                    **summarize(public_cases, records)})
                print(json.dumps({"case": case["case_id"], "branch": index, "rank": after,
                                  "control": index == 0}), flush=True)
        status = "complete"
    except BaseException as exc:
        status, error = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", repr(exc)
        raise
    finally:
        questioner.park()
        answerer.park()
        save(output / "report.json", {"status": status, "error": error, "started": started, "finished": utc(),
            "interpretation": "Development offline-oracle one-step diagnostic. Ground truth is evaluator-only except simulated-user counterfactual answers. Not a live turn-reduction result.",
            **summarize(public_cases, records)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
