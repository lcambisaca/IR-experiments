#!/usr/bin/env python3
"""Matched live proposer ablation on a prepared Leo-source snapshot.

This is not an ES-EIG reproduction. Only proposer roles/evidence allocation
change. Every arm uses Leo's common filter, minimum KL, audited neutral rewrite,
the pinned BLIP-2 answerer, and the same caption-mixed displayed ranking.
Candidate extraction is rewrite-based in every arm. Split views inspect no
additional unique images; their caption bank is the same ten representatives.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import time

ARMS = ("generalist_shared", "specialist_shared", "specialist_split")
ROLES = ("full", "attributes", "relations")
VERSION = "matched_proposer_v1"
ORIGINAL_SHARED_EVIDENCE_SENTENCE = "All agents receive the SAME neutral query and SAME candidate captions."
ADAPTED_SHARED_EVIDENCE_SENTENCE = (
    "All agents share the same neutral query and confirmed record. "
    "Use only the candidate captions supplied in this request.")


def adapt_shared_prompt(text):
    """One common adaptation fixes the factual description of allocated views."""
    if text.count(ORIGINAL_SHARED_EVIDENCE_SENTENCE) != 1:
        raise ValueError("Expected exactly one pinned shared-evidence prompt sentence")
    return text.replace(ORIGINAL_SHARED_EVIDENCE_SENTENCE, ADAPTED_SHARED_EVIDENCE_SENTENCE)


def utc():
    return datetime.now(timezone.utc).isoformat()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".writing")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def load_target(path, index):
    value = json.loads(Path(path).read_text())
    rows = value["targets"] if isinstance(value, dict) else value
    if not isinstance(rows, list) or not 0 <= index < len(rows):
        raise ValueError("Target index outside target manifest")
    row = rows[index]
    if (not isinstance(row, dict) or not re.fullmatch(r"unlabeled2017/\d{12}\.jpg", row.get("target", ""))
            or not isinstance(row.get("caption"), str) or not row["caption"].strip()):
        raise ValueError("Expected safe target filename and nonempty original caption")
    if len({r["target"] for r in rows}) != len(rows):
        raise ValueError("Duplicate target in manifest")
    return row


def target_rows(path):
    value = json.loads(Path(path).read_text())
    return value["targets"] if isinstance(value, dict) else value


def payload_image_hashes(root):
    """Optional installation receipt binds restored photos to payload bytes."""
    path = Path(root).parent / "payload_manifest.json"
    if not path.is_file():
        return {}
    files = json.loads(path.read_text()).get("files", {})
    result = {}
    for name, expected in files.items():
        if name.startswith("photos/"):
            result[name[len("photos/"):]] = expected["sha256"] if isinstance(expected, dict) else expected
    return result


def check_image(path, name, expected):
    actual = sha(path)
    if name in expected and actual != expected[name]:
        raise ValueError("Target image differs from installed payload: " + name)
    return actual


def arm_order(index):
    """Rotate arm ordering across target blocks, never based on target rank."""
    offset = index % len(ARMS)
    return ARMS[offset:] + ARMS[:offset]


def evidence_views(bank, ranked_ids, similarities, arm):
    """Return three views with identical unique evidence union and no target input.

    Similarity keys are (image ID, image ID), values are image-vector cosines.
    Stable ID ordering resolves all ties. All bank captions remain available to
    the full-role slot and to the common author-blind gate.
    """
    if arm not in ARMS:
        raise ValueError("Unknown proposer arm")
    if not bank or len({c["id"] for c in bank}) != len(bank):
        raise ValueError("Empty or duplicate representative bank")
    full = [dict(c) for c in bank]
    if arm != "specialist_split":
        return [full, [dict(c) for c in full], [dict(c) for c in full]]
    by_id = {c["id"]: c for c in bank}
    order = [i for i in ranked_ids if i in by_id]
    order += sorted(set(by_id) - set(order))
    likely = [dict(by_id[i]) for i in order[:6]]
    pairs = sorted(((float(similarities.get((a, b), similarities.get((b, a), 0.))), a, b)
                    for a in sorted(by_id) for b in sorted(by_id) if a < b),
                   key=lambda row: (-row[0], row[1], row[2]))
    chosen, used = [], set()
    for _, left, right in pairs:
        if left in used or right in used:
            continue
        chosen.extend([left, right])
        used.update((left, right))
        if len(chosen) >= 6:
            break
    if not chosen:
        chosen = order[:1]
    return [full, likely, [dict(by_id[i]) for i in chosen]]


def proposal_requests(arm, record, query, bank, views, prior_attempts):
    """Messages contain observable evidence only; slots prevent sample collapse."""
    if arm not in ARMS or len(views) != 3:
        raise ValueError("Need one supported arm and three views")
    if set(c["id"] for view in views for c in view) != {c["id"] for c in bank}:
        raise ValueError("Proposal views changed unique evidence support")
    return [("full" if arm == ARMS[0] else role,
             {"record": record, "query": query, "slot": slot,
              "candidates": views[slot], "question_count": 2,
              "attempted_proposals": list(prior_attempts)})
            for slot, role in enumerate(ROLES)]


def answer_on_model_device(answerer, context, image, query):
    """Upstream generate_answer uses its global device after processor wrapping.

    Retrieval remains CPU-only. Temporarily route the answer helper's final
    batch.to(device) to the pinned answer model, then restore the retrieval
    namespace even if inference fails.
    """
    namespace = context.original_answer.__globals__
    previous = namespace["device"]
    namespace["device"] = answerer.device
    try:
        return answerer.answer_original(context.original_answer, image, query)
    finally:
        namespace["device"] = previous


def question_round(base, chat, context, record, neutral, interaction, arm, prior_attempts=()):
    shared = context.candidates(neutral, interaction, "shared", record)
    # Catalogue captions can be identical, causing the upstream representative
    # strings to map to the same ID. Collapse IDs once, identically in all arms.
    bank = list({c["id"]: c for c in shared["captions"]}.values())
    ids = [c["id"] for c in bank]
    similarity = context.retriever.images[ids] @ context.retriever.images[ids].T
    pairs = {(a, b): float(similarity[i, j]) for i, a in enumerate(ids) for j, b in enumerate(ids)}
    views = evidence_views(bank, shared["pool_ids"], pairs, arm)
    requests = proposal_requests(arm, record, neutral, bank, views, prior_attempts)
    batches = [chat.complete("propose_batch", role, payload) for role, payload in requests]
    blocked = {base.question_key(p["question"]): p for p in prior_attempts}
    attempts, pending, seen = [], [], {}
    for slot, batch in enumerate(batches):
        for local_slot, raw in enumerate(batch["proposals"]):
            proposal = {**raw, "owner": ROLES[slot], "slot": local_slot}
            key = base.question_key(proposal["question"])
            verdict = base.precheck_proposal(record, proposal, views[slot])
            if verdict is None and key in blocked:
                verdict = {"status": "previously_rejected", "reason": blocked[key]["reason"]}
            duplicate = seen.get(key) if verdict is None else None
            if duplicate is not None:
                verdict = {"status": "duplicate", "reason": "Already proposed in this round"}
            item = {"slot": slot, "proposal": proposal, "filter": verdict}
            if duplicate is not None:
                item["duplicate_of"] = duplicate
            attempts.append(item)
            if verdict is None:
                seen[key] = len(attempts) - 1
                pending.append(item)
    eligible = []
    if pending:
        response = chat.complete("filter_batch", "full", {"record": record, "candidates": bank,
            "proposals": [{"slot": i, "question": item["proposal"]["question"],
                           "evidence_ids": item["proposal"]["evidence_ids"]}
                          for i, item in enumerate(pending)]})
        by_slot = {v["slot"]: v for v in response["decisions"]}
        for i, item in enumerate(pending):
            item["filter"] = {k: by_slot[i][k] for k in ("status", "reason")}
            if item["filter"]["status"] == "unknown":
                eligible.append(item["proposal"])
    final = base.unique_proposals(eligible)
    selected, kl = context.select(neutral, final, interaction)
    selected_key = base.question_key(selected) if selected else None
    final_keys = {base.question_key(p["question"]) for p in final}
    memory = []
    for item in attempts:
        question = item["proposal"]["question"]
        key = base.question_key(question)
        verdict = attempts[item["duplicate_of"]]["filter"] if "duplicate_of" in item else item["filter"]
        memory.append({"question": question, "status": item["filter"]["status"],
            "reason": "Already asked; see actual dialogue" if key == selected_key else verdict["reason"],
            "blocked": key == selected_key or (key not in final_keys and verdict["status"] != "unknown")})
    return {"shared_retrieval": shared, "common_bank": bank, "views": views,
            "proposer_prompt_roles": [r for r, _ in requests], "attempts": attempts,
            "final_proposals": final, "selected_question": selected, "kl": kl,
            "question_memory": memory}


def summarize(states, n_states):
    """Intention-to-test summary: failed arms remain present, never excluded."""
    result = {}
    for arm in ARMS:
        value = states.get(arm, {})
        rows = value.get("states", [])
        hit = next((s for s in rows if s["target_rank"] <= 10), None)
        complete = value.get("status") == "complete" and len(rows) == n_states
        result[arm] = {"status": value.get("status", "not_started"), "complete": complete,
            "completed_states": len(rows), "failure": value.get("last_error"),
            "observed_first_hit_questions": hit.get("answered_questions", hit["round"]) if hit else None,
            "capped_first_hit_questions": hit.get("answered_questions", hit["round"]) if hit else n_states,
            "final_recall10": int(rows[-1]["target_rank"] <= 10) if complete else 0,
            "ever_top10_observed": bool(hit), "final_rank": rows[-1]["target_rank"] if complete else None,
            "answered_questions": len(value.get("dialogue", [])),
            "seconds": value.get("seconds"), "runtime": value.get("runtime", {})}
    return {"planned_arms": list(ARMS), "n_complete": sum(v["complete"] for v in result.values()),
            "all_complete": all(v["complete"] for v in result.values()), "arms": result,
            "note": "Failures and not-started arms are retained. Final recall failures count zero; observed earlier first hits remain first hits. Report complete-block estimates separately."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--states", type=int, default=11)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    if not 2 <= args.states <= 11:
        parser.error("Use 2..11 states")
    root, output = args.root.resolve(), args.output.resolve()
    target = load_target(args.targets, args.index)
    manifest_rows = target_rows(args.targets)
    sys.path.insert(0, str(root / "src"))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TF="0")
    import torch
    from torch.nn.functional import normalize
    from huggingface_hub import snapshot_download
    from agentir import multi_agent as base
    from agentir import agent_prompts
    from agentir.cache import load_cache, read_json
    from agentir.live import load_candidate_captions, resolve_target_image
    from agentir.live_models import Qwen3, Blip2Answerer, QWEN_ID, QWEN_REVISION, BLIP2_ID, BLIP2_REVISION
    from agentir.retrieval import BlipRetriever, ranks_for_targets
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if torch.__version__.split("+")[0] != "2.11.0" or importlib.metadata.version("transformers") != "4.51.3":
        raise RuntimeError("Keep pinned torch 2.11.0 and transformers 4.51.3")
    # Applies identically to every arm. Preserve pinned source bytes and record
    # the actual runtime prompt pack, including this predeclared adaptation.
    agent_prompts.SHARED = adapt_shared_prompt(agent_prompts.SHARED)
    prompt_pack = {"base_version": agent_prompts.PROMPT_VERSION, "adaptation_version": VERSION,
                   "shared": agent_prompts.SHARED, "roles": agent_prompts.ROLES,
                   "tasks": agent_prompts.TASKS, "examples": agent_prompts.EXAMPLES,
                   "neutral_example": agent_prompts.NEUTRAL_EXAMPLE}
    config = read_json(root / "experiment.json")
    cache = load_cache(root / config["cache"], root / config["manifest"])
    catalogue_path = root / "assets/protocol/visdial_captions.json"
    captions = load_candidate_captions(catalogue_path, cache.paths)
    if target["target"] not in cache.paths:
        raise ValueError("Target not in verified cache")
    expected_images = payload_image_hashes(root)
    photo_checks = []
    if args.preflight_only:
        cache_names = set(cache.paths)
        protocol_rows = read_json(root / config["baseline_queries"])
        protocol_captions = {r["img"]: r["dialog"][0] for r in protocol_rows}
        for index in range(len(manifest_rows)):
            row = load_target(args.targets, index)
            check = {"index": index, "target": row["target"]}
            try:
                if row["target"] not in cache_names:
                    raise ValueError("Target missing from verified cache")
                if protocol_captions.get(row["target"]) != row["caption"]:
                    raise ValueError("Original caption differs from baseline protocol")
                photo = resolve_target_image(root / "data/images", row["target"], download=False)
                check["image_sha256"] = check_image(photo, row["target"], expected_images)
                check["status"] = "ready"
            except (OSError, ValueError) as error:
                check.update(status="unavailable", error=str(error))
            photo_checks.append(check)
        if any(c["status"] != "ready" for c in photo_checks):
            output.mkdir(parents=True, exist_ok=True)
            save(output / "preflight.json", {"status": "photos_unavailable", "photos": photo_checks})
            print(json.dumps({"status": "photos_unavailable", "ready": sum(c["status"] == "ready" for c in photo_checks),
                              "planned": len(photo_checks), "unavailable": [c for c in photo_checks if c["status"] != "ready"]}), flush=True)
            return 1
    image = resolve_target_image(root / "data/images", target["target"], download=False)
    image_hash = check_image(image, target["target"], expected_images)
    models = []
    for model, revision in ((cache.report["model"], cache.revision),
                            (QWEN_ID, QWEN_REVISION), (BLIP2_ID, BLIP2_REVISION)):
        path = Path(snapshot_download(model, revision=revision, local_files_only=True))
        if not (path / "config.json").is_file():
            raise ValueError("Missing model config: " + model)
        indexes = list(path.glob("*model*.index.json"))
        if indexes:
            shards = {s for idx in indexes for s in json.loads(idx.read_text())["weight_map"].values()}
            if any(not (path / s).is_file() for s in shards):
                raise ValueError("Missing cached shard: " + model)
        elif not list(path.glob("*.safetensors")) and not list(path.glob("pytorch_model*.bin")):
            raise ValueError("Missing cached weights: " + model)
        models.append({"model": model, "revision": revision, "path": str(path)})
    sources = ("src/agentir/multi_agent.py", "src/agentir/agent_prompts.py", "src/agentir/live.py",
               "src/agentir/live_models.py", "src/agentir/plugir_upstream.py", "src/agentir/retrieval.py",
               "third_party/PlugIR/generate_dialog.py", "experiment.json")
    identity = {"version": VERSION, "worker_sha256": sha(__file__), "target": target,
        "target_manifest_sha256": sha(args.targets), "target_index": args.index,
        "image_sha256": image_hash, "states": args.states, "models": models, "cache": cache.report,
        "catalogue_sha256": sha(catalogue_path), "source_sha256": {s: sha(root / s) for s in sources},
        "arms": list(ARMS), "order": list(arm_order(args.index)), "seed": 1021,
        "caption_share": .3, "candidate_search": "neutral rewrite; common original ten representatives",
        "max_proposal_calls": 3, "max_questions": 6, "max_qwen_calls_per_round": 6,
        "prompt_roles": "generalist full/full/full; other arms full/attributes/relations",
        "prompt_pack_sha256": fingerprint(prompt_pack),
        "common_prompt_adaptation": ADAPTED_SHARED_EVIDENCE_SENTENCE,
        "torch": str(torch.__version__), "transformers": importlib.metadata.version("transformers")}
    output.mkdir(parents=True, exist_ok=True)
    save(output / "prompt_pack.json", prompt_pack)
    if args.preflight_only:
        save(output / "preflight.json", {"status": "preflight_passed", "identity": identity, "photos": photo_checks})
        print(json.dumps({"status": "preflight_passed", "index": args.index, "target": target["target"],
                          "ready_photos": len(photo_checks)}), flush=True)
        return 0
    identity_path = output / "identity.json"
    if identity_path.exists() and read_json(identity_path) != identity:
        raise ValueError("Resume identity mismatch")
    save(identity_path, identity)
    settings = base.AgentSettings(seed=1021, questions_per_agent=2, max_calls_per_round=6,
                                  replacement_attempts=0, max_targets=1000)
    settings.validate(len(cache.paths), args.states)
    retriever = BlipRetriever(cache, device="cpu", batch_size=8, threads=4, local_files_only=True)
    questioner = Qwen3(output / "qwen_calls", device="cuda", offline=True, max_input_tokens=8192, seed=1021)
    answerer = Blip2Answerer(output / "blip2_calls", device="cuda", offline=True)
    target_id = cache.paths.index(target["target"])
    caption = target["caption"]
    caption_vector = retriever.embed_texts([caption])

    def ranks(query):
        vector = retriever.embed_texts([query])
        mixed = normalize(.7 * vector + .3 * caption_vector, dim=-1)
        return (int(ranks_for_targets(retriever.score_vectors(mixed), [target_id])[0]),
                int(ranks_for_targets(retriever.score_vectors(vector), [target_id])[0]))

    states = {}
    for arm in ARMS:
        path = output / "arms" / (arm + ".json")
        if path.exists():
            value = read_json(path)
            if value["identity_sha256"] != fingerprint(identity):
                raise ValueError("Arm checkpoint identity mismatch")
            states[arm] = value
    status = "running"

    def report():
        save(output / "report.json", {"status": status, "updated": utc(), "identity_sha256": fingerprint(identity),
              "target": target["target"], "target_index": args.index, "states_requested": args.states,
              "arm_order": list(arm_order(args.index)), **summarize(states, args.states)})

    try:
        for arm in arm_order(args.index):
            path = output / "arms" / (arm + ".json")
            value = states.get(arm)
            if value is not None and value.get("status") in ("complete", "failed"):
                continue
            context = base.RetrievalContext(retriever, captions, settings)
            chat = base.AgentChat(questioner, settings)
            if value is None:
                initial_rank, initial_rewrite_rank = ranks(caption)
                value = {"identity_sha256": fingerprint(identity), "arm": arm, "status": "partial",
                    "started": utc(), "dialogue": [], "states": [{"round": 0, "query": caption,
                    "target_rank": initial_rank, "rewrite_rank": initial_rewrite_rank, "answered_questions": 0}],
                    "source_audit": context.source_audit, "seconds": 0.}
                states[arm] = value
                save(path, value)
            started = time.perf_counter()
            qwen_start = len(questioner.records)
            blip_start = len(answerer.records)
            try:
                for interaction in range(len(value["states"]) - 1, args.states - 1):
                    record = {"initial_caption": caption, "dialogue": value["dialogue"]}
                    neutral = value["states"][-1]["query"]
                    chat.begin(record, interaction)
                    prior = list({base.question_key(m["question"]): {"question": m["question"], "reason": m["reason"]}
                        for s in value["states"][1:] for m in s["audit"]["question_memory"] if m["blocked"]}.values())
                    audit = question_round(base, chat, context, record, neutral, interaction, arm, prior)
                    question, answer = audit["selected_question"], None
                    next_dialogue = list(value["dialogue"])
                    if question is not None:
                        questioner.park()
                        try:
                            answer = answer_on_model_device(answerer, context, image, neutral + ". " + question)
                        finally:
                            answerer.park()
                        if not isinstance(answer, str) or not answer.strip():
                            raise ValueError("Empty answer; no confirmed state update")
                        next_dialogue.append({"question": question, "answer": answer.strip()})
                        neutral = base.checked_query(chat, {"initial_caption": caption, "dialogue": next_dialogue}, "full")
                    mixed_rank, rewrite_rank = ranks(neutral)
                    value["dialogue"] = next_dialogue
                    value["states"].append({"round": interaction + 1, "query": neutral,
                        "question": question, "answer": answer, "answered_questions": len(next_dialogue),
                        "target_rank": mixed_rank, "rewrite_rank": rewrite_rank, "audit": audit,
                        "llm_calls": chat.calls, "llm_audit": chat.audit})
                    value["status"] = "partial"
                    value.pop("last_error", None)
                    save(path, value)
                    report()
                    print(json.dumps({"arm": arm, "round": interaction + 1, "rank": mixed_rank,
                                      "calls": chat.calls, "retained": len(audit["final_proposals"])}), flush=True)
                value["status"] = "complete"
            except ValueError as error:
                # Explicit protocol/output failure. Keep the arm in the analysis
                # and allow other planned arms to expose whether this is systemic.
                value.update(status="failed", last_error=str(error), partial_round_audit=chat.audit)
                print(json.dumps({"arm": arm, "status": "failed", "error": str(error)}), flush=True)
            except BaseException as error:
                value.update(status="interrupted", last_error=repr(error), partial_round_audit=chat.audit)
                raise
            finally:
                records = questioner.records[qwen_start:]
                blip_records = answerer.records[blip_start:]
                previous = value.get("runtime", {})
                value["runtime"] = {k: previous.get(k, 0) + total for k, total in {
                    "calls": len(records), "new_calls": sum(not r.get("reused", False) for r in records),
                    "input_tokens": sum(r.get("input_tokens", 0) for r in records),
                    "output_tokens": sum(r.get("output_tokens", 0) for r in records),
                    "new_input_tokens": sum(r.get("input_tokens", 0) for r in records if not r.get("reused", False)),
                    "new_output_tokens": sum(r.get("output_tokens", 0) for r in records if not r.get("reused", False)),
                    "blip2_calls": len(blip_records),
                    "blip2_new_calls": sum(not r.get("reused", False) for r in blip_records),
                    "blip2_reused_calls": sum(bool(r.get("reused", False)) for r in blip_records),
                    "new_generation_seconds": sum(r.get("seconds", 0.) for r in records if not r.get("reused", False))}.items()}
                value["seconds"] += time.perf_counter() - started
                value["finished"] = utc()
                save(path, value)
                questioner.park()
                answerer.park()
                report()
        status = "complete" if all(s.get("status") == "complete" for s in states.values()) else "complete_with_failures"
    except BaseException:
        status = "interrupted"
        raise
    finally:
        questioner.park()
        answerer.park()
        report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
