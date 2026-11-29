#!/usr/bin/env python3
"""Bounded development replay: verify past user evidence against candidate pixels.

No new user questions, target-informed candidate selection, downloads, training,
or changes to historical outputs. The input is a completed overnight live run.
The observer's generated YES/NO/UNKNOWN responses are uncalibrated judgments;
the fixed soft-score weight is a screening choice, not a learned confidence.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import time


EXTRACT_PROMPT = """Extract at most four atomic visual constraints supported by the user's answers in this photo dialogue. Do not infer missing details or use candidate images. Return a JSON array only. Each object has verification_question (a simple positive yes/no visual question), expected (yes, no, or unknown), source_round (integer), evidence (an exact nonempty quote from that round's answer). Preserve negative answers by asking a positive question and expecting no. Example: Q: Are there people? A: No -> {\"verification_question\":\"Is a person visible?\",\"expected\":\"no\",\"source_round\":1,\"evidence\":\"No\"}. For uncertain, absent visibility, off-topic or non-answers, use unknown. Extract no fact from a question alone. Each question should test one explicitly supported detail. These are reported user constraints, not guaranteed visual truth."""
OBSERVER_PROMPT = "{question}\nInspect only this candidate photo. Reply exactly YES, NO, or UNKNOWN. Use UNKNOWN when the answer cannot be determined."
WEIGHT = 0.01
ROUNDS = (1, 3, 5)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def load_cases(input_run, max_cases):
    """Choose distinct targets before looking at ranks or candidate contents."""
    base = Path(input_run)
    if (base / "workspace/runs/live_upstream").is_dir():
        base = base / "workspace/runs/live_upstream"
    elif (base / "runs/live_upstream").is_dir():
        base = base / "runs/live_upstream"
    found = {}
    for path in sorted(base.glob("*/dialogues/*.json")):
        value = json.loads(path.read_text())
        identity = value.get("identity", {})
        states = value.get("states", [])
        if (value.get("status") != "complete" or len(states) != 11
                or identity.get("selection", "plugir_kl") != "plugir_kl"):
            continue
        if [s["round"] for s in states] != list(range(11)):
            raise ValueError("Malformed state sequence: " + str(path))
        target = identity["target"]
        if target in found:
            raise ValueError("Duplicate complete KL trajectory: " + target)
        found[target] = (path, value)
    cases = []
    for index, target in enumerate(sorted(found)[:max_cases]):
        path, value = found[target]
        rnd = ROUNDS[index % len(ROUNDS)]
        prefix = value["states"][:rnd + 1]
        cases.append({"case_id": fingerprint({"target": target, "question_round": rnd})[:20],
                      "target": target, "round": rnd, "input_path": str(path.resolve()),
                      "input_sha256": sha(path), "caption": prefix[0]["query"],
                      "query": prefix[-1]["query"], "saved_rank": prefix[-1]["target_rank"],
                      "prefix": prefix})
    if not cases:
        raise ValueError("No completed eleven-state KL conversations found under " + str(base))
    return cases


def prefix_evidence(case):
    """Only dialogue available through the chosen state enters extraction."""
    return {"caption": case["caption"], "dialogue": [
        {"round": s["round"], "question": s["question"], "answer": s.get("answer", "")}
        for s in case["prefix"][1:]]}


def parse_constraints(text, case):
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]).strip()
    value = json.loads(text)
    if not isinstance(value, list) or len(value) > 4:
        raise ValueError("Expected JSON array with at most four constraints")
    source = {s["round"]: str(s.get("answer", "")) for s in case["prefix"][1:]}
    result, seen = [], set()
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("Constraint is not an object")
        question = item.get("verification_question", "")
        expected = item.get("expected", "")
        if not isinstance(question, str) or not isinstance(expected, str):
            raise ValueError("Question and expected answer must be strings")
        question, expected = question.strip(), expected.strip().lower()
        rnd, evidence = item.get("source_round"), item.get("evidence", "")
        if (not isinstance(question, str) or not 3 <= len(question) <= 240
                or expected not in ("yes", "no", "unknown") or type(rnd) is not int
                or rnd not in source or not isinstance(evidence, str) or not evidence.strip()
                or evidence not in source[rnd]):
            raise ValueError("Invalid constraint or non-verbatim answer provenance")
        key = (question.casefold(), expected)
        if key not in seen:
            result.append({"verification_question": question, "expected": expected,
                           "source_round": rnd, "evidence": evidence})
            seen.add(key)
    return result


def parse_observer(text):
    token = text.strip().upper().rstrip(".! ")
    return token.lower() if token in ("YES", "NO", "UNKNOWN") else "unknown"


def choose_observed(pool, observe):
    """Keep the displayed ten plus evenly spaced deeper candidates, no labels."""
    first = min(10, observe, len(pool))
    positions = list(range(first))
    count = min(observe, len(pool)) - first
    tail = len(pool) - first
    if count:
        positions.extend(first + (j * (tail - 1) // max(count - 1, 1)) for j in range(count))
    return [pool[i] for i in dict.fromkeys(positions)]


def rerank_pool(order, scores, observations, weight=WEIGHT):
    """Reorder just the declared prefix; unknown/unobserved scores stay unchanged.

    observations maps candidate manifest IDs to lists of +1/-1/0 judgments.
    It contains no known-target argument. Tail ordering is preserved exactly.
    """
    pool = list(observations["pool"])
    evidence = observations["judgments"]
    if list(order[:len(pool)]) != pool or len(set(pool)) != len(pool):
        raise ValueError("Pool must be the original ranking prefix")
    adjusted = {}
    for image in pool:
        values = evidence.get(image, [])
        if any(v not in (-1, 0, 1) for v in values):
            raise ValueError("Judgments must be -1, 0, or 1")
        adjusted[image] = float(scores[image]) + weight * (sum(values) / len(values) if values else 0.)
    ranked = sorted(pool, key=lambda image: (-adjusted[image], image))
    return ranked + list(order[len(pool):])


def resolve_local_snapshot(model, revision=None):
    from huggingface_hub import snapshot_download
    path = Path(snapshot_download(model, revision=revision, local_files_only=True)).resolve()
    if not re.fullmatch(r"[a-fA-F0-9]{40}", path.name):
        raise ValueError("Expected a resolved immutable HF snapshot: " + str(path))
    if not (path / "config.json").is_file():
        raise FileNotFoundError("Missing model config: " + str(path))
    indexes = list(path.glob("*model*.index.json"))
    if indexes:
        for index in indexes:
            for shard in set(json.loads(index.read_text())["weight_map"].values()):
                if not (path / shard).is_file():
                    raise FileNotFoundError("Missing model shard: " + shard)
    elif not (list(path.glob("*.safetensors")) or list(path.glob("pytorch_model*.bin"))):
        raise FileNotFoundError("Missing weights: " + str(path))
    return path


class PinnedObserver:
    """Independent exact-identity cache; does not reuse historical VisionAnswerer keys."""
    def __init__(self, local, folder, identity, max_pixels):
        self.local, self.folder, self.identity = Path(local), Path(folder), identity
        self.max_pixels, self.model, self.processor = max_pixels, None, None
        self.calls, self.images, self.seconds = 0, 0, 0.

    def activate(self):
        if self.model is None:
            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
            self.processor = AutoProcessor.from_pretrained(self.local, max_pixels=self.max_pixels,
                                                           local_files_only=True)
            self.processor.tokenizer.padding_side = "left"
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.local, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                local_files_only=True).to("cuda").eval()

    def answers(self, candidates, question, batch=2):
        import torch
        from PIL import Image
        result, missing = {}, []
        prompt = OBSERVER_PROMPT.format(question=question)
        for item in candidates:
            key = {**self.identity, "image_sha256": item["image_sha256"], "prompt": prompt}
            path = self.folder / (fingerprint(key) + ".json")
            if path.is_file():
                record = json.loads(path.read_text())
                if record["identity"] != key:
                    raise ValueError("Observer cache identity mismatch")
                result[item["id"]] = record["answer"]
            else:
                missing.append((item, path, key))
        if missing:
            self.activate()
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            for start in range(0, len(missing), batch):
                chunk = missing[start:start + batch]
                images = []
                for item, _, _ in chunk:
                    with Image.open(item["path"]) as photo:
                        images.append(photo.convert("RGB"))
                inputs = self.processor(text=[text] * len(images), images=images, padding=True,
                                        return_tensors="pt").to("cuda")
                began = time.monotonic()
                with torch.inference_mode():
                    output = self.model.generate(**inputs, max_new_tokens=4, do_sample=False)
                torch.cuda.synchronize()
                elapsed = time.monotonic() - began
                replies = self.processor.batch_decode(output[:, inputs["input_ids"].shape[1]:],
                                                      skip_special_tokens=True)
                self.calls += 1
                self.images += len(chunk)
                self.seconds += elapsed
                for (item, path, key), reply in zip(chunk, replies):
                    answer = parse_observer(reply)
                    write_json(path, {"identity": key, "raw": reply, "answer": answer,
                                      "batch_seconds": elapsed, "batch_size": len(chunk)})
                    result[item["id"]] = answer
                del inputs, output, images
        return result


def make_report(manifest, output):
    rows = []
    for case in manifest["cases"]:
        path = output / "cases" / (case["case_id"] + ".json")
        if path.is_file():
            value = json.loads(path.read_text())
            if value.get("status") == "complete":
                rows.append(value)
    names = ("rewrite", "fusion_mix", "pool_rewrite", "fusion_verification")
    summary = {}
    for name in names:
        summary[name] = {"n_cases": len(rows), "recall10_pp":
                         100 * sum(r["ranks"][name] <= 10 for r in rows) / len(rows) if rows else None}
        covered = [r for r in rows if r["target_in_pool"]]
        summary[name]["recall10_given_pool_pp"] = (
            100 * sum(r["ranks"][name] <= 10 for r in covered) / len(covered) if covered else None)
    report = {"status": manifest["status"], "n_cases": len(rows),
              "n_targets": len({c["target"] for c in rows}), "n_complete": len(rows),
              "completed_cases": len(rows),
              "planned_cases": len(manifest["cases"]), "summary": summary,
              "target_in_pool_cases": sum(r["target_in_pool"] for r in rows),
              "target_in_observed_cases": sum(r["target_in_observed"] for r in rows),
              "no_active_constraints_cases": sum(not r["active_constraints"] for r in rows),
              "skipped": manifest.get("skipped", []), "identity": manifest["identity"],
              "note": "Development pointwise replay, no new user questions. No first-hit or causal policy claim. Each case uses a distinct target. No confidence calibration or tuning; lambda=.01 fixed.",
              "interpretation": "All methods display ten images. Verifier only reorders the fixed fusion top-depth pool; unobserved candidates retain their scores and may change rank when other candidates move. Coverage is evaluator-only."}
    write_json(output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--input-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-cases", type=int, default=20)
    parser.add_argument("--depth", type=int, default=50)
    parser.add_argument("--observe", type=int, default=20)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if not (1 <= args.max_cases <= 20 and 10 <= args.depth <= 50 and 1 <= args.observe <= 20
            and args.observe <= args.depth):
        parser.error("Limits: cases1..20, depth10..50, observe1..20<=depth")
    root, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / "src"))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TF="0")
    import torch
    from PIL import Image
    from torch.nn.functional import normalize
    from agentir.cache import load_cache, read_json
    from agentir.retrieval import BlipRetriever, ranks_for_targets
    from agentir.live_models import QWEN_ID, QWEN_REVISION, VLM_ID, VLM_MAX_PIXELS, Qwen3
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the fixed observer")
    cases = load_cases(args.input_run, args.max_cases)
    config = read_json(root / "experiment.json")
    cache = load_cache(root / config["cache"], root / config["manifest"])
    qwen_path = resolve_local_snapshot(QWEN_ID, QWEN_REVISION)
    observer_path = resolve_local_snapshot(VLM_ID)
    packages = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "pillow")}
    identity = {"worker_sha256": sha(__file__), "input_cases": [
        {k: c[k] for k in ("case_id", "target", "round", "input_sha256")} for c in cases],
        "cache": cache.report, "depth": args.depth, "observe": args.observe,
        "qwen": [QWEN_ID, QWEN_REVISION], "observer": [VLM_ID, observer_path.name],
        "max_pixels": VLM_MAX_PIXELS, "packages": packages, "weight": WEIGHT,
        "extract_prompt": EXTRACT_PROMPT, "observer_prompt": OBSERVER_PROMPT,
        "observer_generation": {"max_new_tokens": 4, "do_sample": False, "batch": 2},
        "source_sha256": {name: sha(root / "src/agentir" / name)
                          for name in ("live_models.py", "retrieval.py", "cache.py")}}
    manifest_path = output / "status.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest["identity"] != identity:
            raise ValueError("Output resume identity mismatch; use a fresh output directory")
    else:
        manifest = {"identity": identity, "started": stamp(), "status": "preflight", "cases": [], "skipped": []}
    retriever = BlipRetriever(cache, device="cuda", local_files_only=True, batch_size=8, threads=4)
    ids = {name: i for i, name in enumerate(cache.paths)}
    prepared = []
    image_root = root / "data/images"
    image_hashes = {}
    for case in cases:
        vectors = retriever.embed_texts([case["query"], case["caption"]])
        scores = retriever.score_vectors(vectors)
        rank = int(ranks_for_targets(scores[:1], [ids[case["target"]]])[0])
        if rank != case["saved_rank"]:
            raise ValueError(f"Saved rewrite rank mismatch for {case['case_id']}: {rank}!={case['saved_rank']}")
        mixed = normalize(.7 * vectors[:1] + .3 * vectors[1:2], dim=-1)
        fusion_scores = retriever.score_vectors(mixed)[0]
        rewrite_scores = scores[0]
        order = torch.argsort(fusion_scores, descending=True, stable=True).tolist()
        pool = order[:args.depth]
        selected = choose_observed(pool, args.observe)
        candidates, missing = [], []
        for image in selected:
            name = cache.paths[image]
            path = image_root / name
            if not path.is_file():
                missing.append(name)
                continue
            with Image.open(path) as photo:
                photo.verify()
            image_hashes[name] = image_hashes.get(name) or sha(path)
            candidates.append({"id": image, "image": name, "path": str(path),
                               "image_sha256": image_hashes[name]})
        record = {**case, "candidate_names": [cache.paths[i] for i in pool],
                  "observed_names": [cache.paths[i] for i in selected], "missing_photos": missing}
        manifest["cases"].append(record) if not any(c["case_id"] == case["case_id"] for c in manifest["cases"]) else None
        if missing:
            skip = {"case_id": case["case_id"], "reason": "missing_candidate_photos", "images": missing}
            if skip not in manifest["skipped"]:
                manifest["skipped"].append(skip)
            continue
        prepared.append((case, candidates, pool, order, rewrite_scores, fusion_scores))
    if manifest.get("image_sha256") is not None and manifest["image_sha256"] != image_hashes:
        raise ValueError("Candidate photo content changed since preflight; use a fresh output directory")
    manifest["image_sha256"] = image_hashes
    manifest["eligible_cases"] = len(prepared)
    manifest["status"] = "preflight_passed" if prepared else "no_eligible_cases"
    write_json(manifest_path, manifest)
    print(json.dumps({"status": manifest["status"], "eligible_cases": len(prepared),
                      "skipped_cases": len(manifest["skipped"]), "observer_revision": observer_path.name}), flush=True)
    if not prepared:
        make_report(manifest, output)
        raise RuntimeError("No case has every selected candidate photo; no images downloaded")
    if args.preflight_only:
        return 0
    try:
        manifest["status"] = "extracting_constraints"
        write_json(manifest_path, manifest)
        qwen = Qwen3(output / "qwen_calls", device="cuda", offline=True, seed=2026111403)
        usable = []
        for case, candidates, pool, order, rewrite_scores, fusion_scores in prepared:
            path = output / "cases" / (case["case_id"] + ".json")
            if path.is_file():
                record = read_json(path)
                if record["case_sha256"] != fingerprint(case):
                    raise ValueError("Case resume identity mismatch")
            else:
                qwen.begin_round(case["round"], case["case_id"])
                response = qwen.create(model=QWEN_ID, temperature=0, max_tokens=512,
                    messages=[{"role": "system", "content": EXTRACT_PROMPT},
                              {"role": "user", "content": canonical(prefix_evidence(case))}])
                raw = response["choices"][0]["message"]["content"]
                try:
                    constraints = parse_constraints(raw, case)
                    status, error = "constraints_ready", None
                except (ValueError, TypeError, AttributeError) as exc:
                    constraints, status, error = [], "extraction_failed", str(exc)
                record = {"case_id": case["case_id"], "case_sha256": fingerprint(case),
                          "target": case["target"], "round": case["round"],
                          "status": status, "raw_extraction": raw, "constraints": constraints,
                          "extraction_error": error}
                write_json(path, record)
            if record["status"] != "extraction_failed":
                usable.append((case, candidates, pool, order, rewrite_scores, fusion_scores, record, path))
            else:
                skip = {"case_id": case["case_id"], "reason": "extraction_failed"}
                if skip not in manifest["skipped"]:
                    manifest["skipped"].append(skip)
            manifest["constraint_cases_done"] = len(usable)
            write_json(manifest_path, manifest)
        manifest["qwen_runtime"] = {"calls": len(qwen.records),
            "new_calls": sum(not r.get("reused", False) for r in qwen.records),
            "input_tokens": sum(r.get("input_tokens", 0) for r in qwen.records),
            "output_tokens": sum(r.get("output_tokens", 0) for r in qwen.records),
            "new_seconds": sum(r.get("seconds", 0.) for r in qwen.records if not r.get("reused", False))}
        qwen.park()
        del qwen
        gc.collect()
        torch.cuda.empty_cache()
        observer_identity = {"model": VLM_ID, "revision": observer_path.name, "packages": packages,
                             "max_pixels": VLM_MAX_PIXELS, "dtype": "torch.bfloat16",
                             "generation": identity["observer_generation"]}
        observer = PinnedObserver(observer_path, output / "observer_cache", observer_identity, VLM_MAX_PIXELS)
        manifest["status"] = "verifying_candidates"
        write_json(manifest_path, manifest)
        for case, candidates, pool, order, rewrite_scores, fusion_scores, record, path in usable:
            if record["status"] == "complete":
                continue
            active = [c for c in record["constraints"] if c["expected"] in ("yes", "no")]
            judgments = {c["id"]: [] for c in candidates}
            observations = []
            for constraint in active:
                answers = observer.answers(candidates, constraint["verification_question"])
                observations.append({"constraint": constraint, "answers": answers})
                for image, answer in answers.items():
                    judgments[image].append(0 if answer == "unknown" else 1 if answer == constraint["expected"] else -1)
            verified = rerank_pool(order, fusion_scores.tolist(), {"pool": pool, "judgments": judgments})
            pool_rewrite = sorted(pool, key=lambda image: (-float(rewrite_scores[image]), image)) + order[args.depth:]
            rewrite_order = torch.argsort(rewrite_scores, descending=True, stable=True).tolist()
            target = ids[case["target"]]  # Evaluator starts only after label-free decisions are complete.
            ranks = {"rewrite": rewrite_order.index(target) + 1, "fusion_mix": order.index(target) + 1,
                     "pool_rewrite": pool_rewrite.index(target) + 1, "fusion_verification": verified.index(target) + 1}
            record.update(status="complete", finished=stamp(), active_constraints=len(active),
                          ranks=ranks, target_in_pool=target in pool,
                          target_in_observed=target in judgments, observations=observations,
                          pool=[cache.paths[i] for i in pool],
                          observed=[c["image"] for c in candidates],
                          top10={"fusion_mix": [cache.paths[i] for i in order[:10]],
                                 "fusion_verification": [cache.paths[i] for i in verified[:10]]})
            write_json(path, record)
            manifest["observer_runtime"] = {"new_batches": observer.calls, "new_image_passes": observer.images,
                                            "seconds": observer.seconds}
            write_json(manifest_path, manifest)
            make_report(manifest, output)
            print(f"Completed {case['case_id']} round {case['round']}: {ranks}", flush=True)
        manifest["status"] = "complete" if usable else "no_valid_constraint_extractions"
        return 0 if usable else 1
    except BaseException as exc:
        manifest["status"], manifest["error"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", repr(exc)
        raise
    finally:
        manifest["finished"] = stamp()
        write_json(manifest_path, manifest)
        make_report(manifest, output)


if __name__ == "__main__":
    sys.exit(main())
