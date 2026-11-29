import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location("matched_proposer", Path(__file__).parents[1] / "scripts/gcp/matched_proposer.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


def bank():
    return [{"id": i, "caption": f"candidate {i}"} for i in range(10)]


def test_split_cannot_add_unique_evidence_and_preserves_overview():
    original = bank()
    views = worker.evidence_views(original, list(reversed(range(10))), {}, "specialist_split")
    assert views[0] == original
    assert [c["id"] for c in views[1]] == [9, 8, 7, 6, 5, 4]
    assert len(views[2]) == 6
    assert len({c["id"] for c in views[2]}) == 6
    assert {c["id"] for view in views for c in view} == set(range(10))


def test_contrast_pairs_use_nearest_nonoverlapping_candidates():
    similarities = {(1, 2): .99, (1, 3): .98, (3, 4): .97, (5, 6): .96}
    views = worker.evidence_views(bank(), list(range(10)), similarities, "specialist_split")
    assert [c["id"] for c in views[2]] == [1, 2, 3, 4, 5, 6]
    # Equal-score fallback is deterministic, not dependent on mapping insertion order.
    a = worker.evidence_views(bank(), [], {}, "specialist_split")
    b = worker.evidence_views(list(reversed(bank())), [], {}, "specialist_split")
    assert a[2] == b[2]


def test_shared_arms_receive_identical_captions_without_mutation_aliases():
    for arm in worker.ARMS[:2]:
        original = bank()
        views = worker.evidence_views(original, [], {}, arm)
        assert views == [original, original, original]
        views[1][0]["caption"] = "mutated"
        assert views[0][0]["caption"] == "candidate 0"
        assert original[0]["caption"] == "candidate 0"
    with pytest.raises(ValueError, match="duplicate"):
        worker.evidence_views([bank()[0], bank()[0]], [], {}, "specialist_split")


def test_generalist_samples_have_distinct_slots_and_no_hidden_labels():
    record = {"initial_caption": "two people", "dialogue": [{"question": "Where?", "answer": "outside"}]}
    views = worker.evidence_views(bank(), [], {}, "generalist_shared")
    requests = worker.proposal_requests("generalist_shared", record, "two people outside", bank(), views, [])
    assert [role for role, _ in requests] == ["full", "full", "full"]
    assert [p["slot"] for _, p in requests] == [0, 1, 2]
    assert len({worker.fingerprint(p) for _, p in requests}) == 3
    for _, payload in requests:
        assert payload["question_count"] == 2
        assert set(payload) == {"record", "query", "slot", "candidates", "question_count", "attempted_proposals"}
        assert "target" not in payload and "rank" not in payload


def test_specialist_prompt_roles_unchanged_when_only_view_allocation_changes():
    for arm in worker.ARMS[1:]:
        views = worker.evidence_views(bank(), [], {}, arm)
        requests = worker.proposal_requests(arm, {"initial_caption": "c", "dialogue": []}, "c", bank(), views, [])
        assert [role for role, _ in requests] == list(worker.ROLES)
    bad_views = [bank()[:2]] * 3
    with pytest.raises(ValueError, match="support"):
        worker.proposal_requests("specialist_split", {}, "q", bank(), bad_views, [])


def test_common_prompt_adaptation_is_explicit_and_requires_pinned_source_sentence():
    original = "prefix\n" + worker.ORIGINAL_SHARED_EVIDENCE_SENTENCE + "\nsuffix"
    adapted = worker.adapt_shared_prompt(original)
    assert worker.ORIGINAL_SHARED_EVIDENCE_SENTENCE not in adapted
    assert adapted.count(worker.ADAPTED_SHARED_EVIDENCE_SENTENCE) == 1
    assert adapted.startswith("prefix\n") and adapted.endswith("\nsuffix")
    # There is one common adapted prompt, without arm-specific instructions.
    assert not any(arm in adapted for arm in worker.ARMS)
    with pytest.raises(ValueError, match="exactly one"):
        worker.adapt_shared_prompt(original + original)
    with pytest.raises(ValueError, match="exactly one"):
        worker.adapt_shared_prompt(adapted)


def test_arm_rotation_is_balanced_without_rank_conditioning():
    orders = [worker.arm_order(i) for i in range(3)]
    for position in range(3):
        assert {order[position] for order in orders} == set(worker.ARMS)
    assert worker.arm_order(3) == worker.arm_order(0)


def test_target_manifest_rejects_path_escape_and_duplicate_ids(tmp_path):
    path = tmp_path / "targets.json"
    row = {"target": "unlabeled2017/000000041485.jpg", "caption": "a sink"}
    path.write_text(json.dumps([row]))
    assert worker.load_target(path, 0) == row
    path.write_text(json.dumps([{**row, "target": "../private.jpg"}]))
    with pytest.raises(ValueError, match="safe"):
        worker.load_target(path, 0)
    path.write_text(json.dumps([row, row]))
    with pytest.raises(ValueError, match="Duplicate"):
        worker.load_target(path, 0)


def test_install_receipt_photo_hash_is_enforced_without_exposing_it_to_policy(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    image = tmp_path / "image.jpg"
    image.write_bytes(b"fixed test image bytes")
    target = "unlabeled2017/000000041485.jpg"
    assert worker.payload_image_hashes(root) == {}
    (tmp_path / "payload_manifest.json").write_text(json.dumps({"files": {"photos/" + target: worker.sha(image)}}))
    expected = worker.payload_image_hashes(root)
    assert worker.check_image(image, target, expected) == worker.sha(image)
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="installed payload"):
        worker.check_image(image, target, expected)


def test_failures_remain_in_summary_and_preserve_observed_success():
    rows = {
        "generalist_shared": {"status": "failed", "last_error": "bad rewrite", "states": [
            {"round": 0, "target_rank": 4, "answered_questions": 0}]},
        "specialist_shared": {"status": "failed", "states": [
            {"round": 0, "target_rank": 40, "answered_questions": 0},
            {"round": 1, "target_rank": 7, "answered_questions": 1}]},
        "specialist_split": {"status": "failed", "states": [
            {"round": 0, "target_rank": 40, "answered_questions": 0}]}}
    report = worker.summarize(rows, 11)
    assert set(report["arms"]) == set(worker.ARMS)
    assert [report["arms"][a]["capped_first_hit_questions"] for a in worker.ARMS] == [0, 1, 11]
    assert all(v["final_recall10"] == 0 for v in report["arms"].values())
    assert report["n_complete"] == 0 and not report["all_complete"]


def test_interruption_and_not_started_are_distinct_from_algorithm_failure():
    report = worker.summarize({"generalist_shared": {"status": "interrupted", "states": [
        {"round": 0, "target_rank": 40, "answered_questions": 0}]}}, 11)
    assert report["arms"]["generalist_shared"]["status"] == "interrupted"
    assert report["arms"]["specialist_shared"]["status"] == "not_started"
    assert not report["all_complete"]


class Matrix:
    def __init__(self, rows):
        self.rows = rows

    @property
    def T(self):
        return Matrix(list(zip(*self.rows)))

    def __matmul__(self, other):
        return Matrix([[sum(a * b for a, b in zip(left, right)) for right in zip(*other.rows)] for left in self.rows])

    def __getitem__(self, key):
        if isinstance(key, tuple):
            return self.rows[key[0]][key[1]]
        return Matrix([self.rows[i] for i in key])


def test_independent_proposals_precede_author_blind_gate_and_citations_stay_scoped():
    events = []
    class Chat:
        def complete(self, stage, role, payload):
            events.append((stage, role, payload))
            if stage == "propose_batch":
                slot = payload["slot"]
                # The third proposer invents an out-of-scope ID; precheck rejects it.
                return {"proposals": [{"question": f"Question {slot}?", "evidence_ids": [999 if slot == 2 else payload["candidates"][0]["id"]]}]}
            assert "owner" not in json.dumps(payload)
            return {"decisions": [{"slot": p["slot"], "status": "unknown", "reason": "unresolved"} for p in payload["proposals"]]}
    def precheck(record, proposal, candidates):
        if not set(proposal["evidence_ids"]) <= {c["id"] for c in candidates}:
            return {"status": "unsupported", "reason": "outside view"}
    base = SimpleNamespace(question_key=lambda q: q.lower(), precheck_proposal=precheck,
                           unique_proposals=lambda p: p)
    context = SimpleNamespace(retriever=SimpleNamespace(images=Matrix([[i, 1] for i in range(10)])),
        candidates=lambda *a: {"captions": bank(), "pool_ids": list(range(10))},
        select=lambda query, proposals, interaction: (proposals[0]["question"], []))
    result = worker.question_round(base, Chat(), context, {"initial_caption": "c", "dialogue": []}, "c", 0, "generalist_shared")
    assert [event[0] for event in events] == ["propose_batch"] * 3 + ["filter_batch"]
    assert [p["slot"] for p in events[-1][2]["proposals"]] == [0, 1]
    assert len(result["final_proposals"]) == 2
    assert result["attempts"][-1]["filter"]["status"] == "unsupported"
    assert result["question_memory"][0]["blocked"]
    assert not result["question_memory"][1]["blocked"]  # useful, unasked proposal survives


def test_resume_identity_fingerprint_changes_with_image_or_source_bytes():
    identity = {"image_sha256": "old", "source_sha256": {"worker": "same"}}
    old = worker.fingerprint(identity)
    assert worker.fingerprint({**identity, "image_sha256": "new"}) != old
    assert worker.fingerprint({**identity, "source_sha256": {"worker": "new"}}) != old


def test_answer_helper_routes_final_batch_to_cuda_and_restores_cpu_retrieval():
    namespace = {"device": "cpu"}
    exec("def original_answer():\n    return device\n", namespace)
    context = SimpleNamespace(original_answer=namespace["original_answer"], retriever=SimpleNamespace(device="cpu"))
    def answer(original, image, query):
        assert original() == "cuda"
        assert context.retriever.device == "cpu"
        return "a bicycle"
    answerer = SimpleNamespace(device="cuda", answer_original=answer)
    assert worker.answer_on_model_device(answerer, context, "image", "question") == "a bicycle"
    assert namespace["device"] == "cpu"
    def broken(original, image, query):
        assert original() == "cuda"
        raise RuntimeError("model failed")
    answerer.answer_original = broken
    with pytest.raises(RuntimeError, match="failed"):
        worker.answer_on_model_device(answerer, context, "image", "question")
    assert namespace["device"] == "cpu"
