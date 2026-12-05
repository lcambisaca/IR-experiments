"""Evaluation-only selectors (retrieval_selector.py): scoring, sampling, isolation and fallback (CPU, fake models)."""
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from PIL import Image
import pytest
import torch
from torch.nn.functional import normalize

import agentir.retrieval_selector as lab
from agentir.live import generate_live_dialogue
from agentir.plugir_upstream import UpstreamExecutionStop, load_generator
from agentir.probe_agent import make_selector as entropy_selector
from test_live import RoundRobinKMeans, ScriptedAnswerer, ScriptedQuestioner, TinyBlip, case  # noqa: F401


class LabQuestioner(ScriptedQuestioner):
    """Scripted PlugIR stages plus fact extraction whose fact depends on the answer ("unsure" gives NONE)."""

    def create(self, **kwargs):
        stage = inspect.currentframe().f_back.f_code.co_name
        if stage != "extract_fact":
            namespace = {"ScriptedQuestioner": ScriptedQuestioner}
            exec(f"def {stage}(q, kw):\n    return ScriptedQuestioner.create(q, **kw)", namespace)
            return namespace[stage](self, kwargs)  # The parent sees the real stage name.
        assert ".jpg" not in json.dumps(kwargs) and kwargs["temperature"] == 0
        answer = kwargs["messages"][1]["content"].split("Answer: ")[1].strip()
        content = "NONE" if answer in ("unsure", "") else f"a {answer} lamp"
        result = {"choices": [{"message": {"content": content}}]}
        self.records.append({"stage": stage, "request": kwargs, "response": result})
        return result


class FakeVision:
    """The agent's vision model double: answers depend on the photo and the question, never on the target."""

    def __init__(self):
        self.calls = []

    def answer(self, paths, question):
        self.calls.append(([Path(p).name for p in paths], question))
        salt = sum(map(ord, question)) % 3
        return [["red", "blue", "green", "unsure"][(int(str(p)[-6:-4]) + salt) % 4] for p in paths]

    def park(self):
        pass


def run(case, folder, *, selection="probe_retrieval", search="facts", target_id=0, questioner=None, n_states=11):
    root = folder / "images"
    for name in case["retriever"].cache.paths:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (4, 4)).save(root / name)
    qwen, vision = questioner or LabQuestioner(), FakeVision()
    state = generate_live_dialogue(**case, initial_caption="a room", target_id=target_id, questioner=qwen,
        answerer=ScriptedAnswerer(qwen), n_states=n_states, checkpoint_path=folder / "case.json",
        run_identity="test", _kmeans=RoundRobinKMeans(), search=search, selection=selection,
        vlm=vision, image_root=root)
    return state, qwen, vision


def decisions(state):
    """Selection records without wall-clock timings."""
    return [{k: v for k, v in s["selection"].items() if k != "cost"} for s in state["states"][1:]]


# ---- rank scoring -------------------------------------------------------------------------------

def test_retrieval_gain_is_reciprocal_rank_change():
    scores = torch.tensor([0.9, 0.1, 0.5, 0.7, 0.3])  # Ranks: image 0 -> 1, 3 -> 2, 2 -> 3, 4 -> 4, 1 -> 5.
    gains, after = lab.retrieval_gain(scores, [2, 1, 0], [6, 5, 1])
    assert after == [3, 5, 1]
    assert gains == pytest.approx([1 / 3 - 1 / 6, 0.0, 0.0])
    gains, after = lab.retrieval_gain(scores, [4], [2])  # Moving down is a negative gain.
    assert after == [4] and gains == pytest.approx([1 / 4 - 1 / 2])


def test_selector_scores_mean_gain_over_sampled_photos():
    names = [f"unlabeled2017/{i:012d}.jpg" for i in range(30)]
    cossim = torch.linspace(1, 0, 30)  # Image i has rank i + 1.

    class Vision:
        def answer(self, paths, question):
            return ["yes" if i % 2 else "no" for i in range(len(paths))]
        def park(self):
            pass

    def simulate(question, answer):
        scores = cossim.clone()
        if question == "Q up?" and answer == "yes":
            scores[19] = 2.0  # The last sampled photo jumps from rank 20 to rank 1.
        return scores, {"llm_calls": 1, "llm_new": 1}

    logs = []
    select = lab.make_selector("probe_retrieval", plugir_select=lambda **kw: "PLUGIR", search_space=names,
        questioner=SimpleNamespace(park=lambda: None), vlm=Vision(), resolve_image=lambda n: n,
        simulate=simulate, log=logs.append)
    assert select(questions=["Q flat?", "Q up?"], cossim_prev=cossim, round=1) == "Q up?"
    rows = {r["question"]: r for r in logs[0]["candidates"]}
    # Odd photos predict "yes": photo 19 rises from rank 20 to 1, the other odd photos drop one place.
    # Even photos predict "no", whose search is unchanged (gain 0). Each photo uses its own answer's search.
    expected = (1 - 1 / 20 + sum(1 / (i + 2) - 1 / (i + 1) for i in range(1, 19, 2))) / 20
    assert rows["Q up?"]["retrieval"] == pytest.approx(expected) and rows["Q flat?"]["retrieval"] == 0
    assert logs[0]["cost"]["simulations"] == 4 and logs[0]["cost"]["vlm_answers"] == 40


# ---- fallback -----------------------------------------------------------------------------------

def make(simulate, logs, questions_seen=None):
    names = [f"unlabeled2017/{i:012d}.jpg" for i in range(30)]
    vision = SimpleNamespace(answer=lambda paths, q: ["a"] * len(paths), park=lambda: None)
    return lab.make_selector("probe_retrieval", plugir_select=lambda **kw: "PLUGIR", search_space=names,
        questioner=SimpleNamespace(park=lambda: None), vlm=vision, resolve_image=lambda n: n,
        simulate=simulate, log=logs.append)


def test_falls_back_to_plugir_when_no_question_helps():
    cossim, logs = torch.linspace(1, 0, 30), []
    select = make(lambda q, a: (cossim.clone(), {}), logs)  # Nothing moves: every score is 0.
    assert select(questions=["What color?", "What shape?"], cossim_prev=cossim) == "PLUGIR"
    assert logs[-1]["fallback_to_plugir"] and logs[-1]["fallback_reason"] == "no positive score"
    worse = cossim.clone()
    worse[0] = -1  # Every answer pushes the top photo to the bottom: negative scores.
    assert make(lambda q, a: (worse, {}), logs)(questions=["What color?"], cossim_prev=cossim) == "PLUGIR"


def test_falls_back_when_only_opinion_questions():
    logs = []
    select = make(lambda q, a: pytest.fail("no simulation expected"), logs)
    assert select(questions=["What might it symbolize?"], cossim_prev=torch.linspace(1, 0, 30)) == "PLUGIR"
    assert logs[-1]["fallback_reason"] == "no factual question"


def test_ties_break_by_question_order():
    cossim, logs = torch.linspace(1, 0, 30), []
    up = cossim.clone()
    up[19] = 2.0
    select = make(lambda q, a: (up, {}), logs)  # Both questions get the same positive score.
    assert select(questions=["What color?", "What shape?"], cossim_prev=cossim) == "What color?"


# ---- sampling -----------------------------------------------------------------------------------

def test_top_sampler_matches_the_entropy_agent():
    names = [f"unlabeled2017/{i:012d}.jpg" for i in range(100)]
    cossim = torch.rand(100, generator=torch.Generator().manual_seed(3))
    questions = ["What color is the wall?", "What is on the table?", "What might it mean?"]
    old_vision, new_vision, new_logs = FakeVision(), FakeVision(), []
    namespace = {"select_question": lambda **kw: "PLUGIR", "search_space": names}
    old = entropy_selector("probe_vlm", namespace, SimpleNamespace(park=lambda: None), old_vision, lambda n: n)
    lab.ARMS["test_top_entropy"] = ("top", "entropy")
    try:
        new = lab.make_selector("test_top_entropy", plugir_select=lambda **kw: "PLUGIR", search_space=names,
            questioner=SimpleNamespace(park=lambda: None), vlm=new_vision, resolve_image=lambda n: n,
            simulate=lambda q, a: pytest.fail("entropy needs no simulation"), log=new_logs.append)
        assert old(questions=questions, cossim_prev=cossim) == new(questions=questions, cossim_prev=cossim)
    finally:
        del lab.ARMS["test_top_entropy"]
    assert old_vision.calls == new_vision.calls
    assert [r["score"] for r in namespace["selection_log"]["candidates"]] == [r["score"] for r in new_logs[0]["candidates"]]


def test_cluster_sample_takes_two_per_cluster_in_plugir_order_and_fills_to_twenty():
    pool = list(range(100, 160))  # 60 pool photos; positions 0..59.
    order = list(range(59, -1, -1))  # PlugIR's caption-entropy order: position 59 first.
    labels = [p % 7 for p in range(60)]  # Only 7 of 10 clusters are used.
    sample = lab.sample_clusters({"pool": pool, "labels": labels, "order": order})
    firsts = [pool[next(p for p in order if labels[p] == c)] for c in range(7)]
    assert len(sample) == len(set(sample)) == 20 and set(firsts) <= set(sample)
    assert sample[:2] == [pool[p] for p in order if labels[p] == 0][:2]
    assert sample[14:] == [pool[p] for p in order if pool[p] not in sample[:14]][:6]  # Filled in PlugIR's order.


class UnevenKMeans:
    """Uses random numbers like real KMeans; leaves some clusters empty."""
    def fit_predict(self, vectors):
        return torch.randint(0, 7, (len(vectors),))


def test_recording_copy_matches_upstream_get_related_captions(case):
    retriever = case["retriever"]

    def features(text):
        inputs = retriever.processor(text=text, padding=True, return_tensors="pt")
        return retriever.model.text_encoder(**inputs).last_hidden_state[:, 0, :]

    namespace = {"torch": torch, "Optional": Optional, "normalize": normalize, "BlipForImageTextRetrieval": TinyBlip,
                 "img_embs": retriever.images, "threshold_low": 100, "kmeans": UnevenKMeans(),
                 "captions": [{"caption": [f"a public image number {i}"]} for i in range(100)]}
    load_generator(namespace)
    namespace["get_text_features"] = features
    record = {}
    for rnd in (1, 4, 10):
        torch.manual_seed(rnd)
        expected, state = namespace["get_related_captions"]("a room", rnd), torch.get_rng_state()
        torch.manual_seed(rnd)
        got = lab.recording_related_captions(namespace, record)("a room", rnd)
        assert got == expected and torch.equal(torch.get_rng_state(), state)
        assert record["round"] == rnd and len(record["pool"]) == 100 - (rnd - 1) * 10
        sample = lab.sample_clusters(record)
        reps = [namespace["captions"][i]["caption"][0] for i in sample]
        # Every PlugIR representative is sampled; 20 photos, or the whole pool once it is smaller (tests only:
        # with PlugIR's real threshold the final pool still has 50 photos).
        assert set(expected) <= set(reps) and len(sample) == min(20, len(record["pool"]))


# ---- inside the real loop -----------------------------------------------------------------------

def test_simulations_leave_the_real_conversation_unchanged(case, tmp_path):
    state, qwen, vision = run(case, tmp_path)
    rounds = state["states"][1:]
    assert state["status"] == "complete" and len(rounds) == 10
    for r in rounds:
        stages = [c["stage"] for c in r["llm_calls"]]
        assert stages.count("extract_fact") == 1  # Only the real answer's fact; simulated ones are not logged.
        assert r["selection"]["scorer"] == "retrieval" and r["selection"]["chosen"] == r["question"]
        assert all("retrieval" in c and "entropy" in c for c in r["selection"]["candidates"])
        assert r["selection"]["cost"]["simulations"] > 0 and r["seconds"] >= 0
    # Confirmed facts come only from the real answers (the scripted user always answers "blue").
    assert state["facts"] == [r["fact"] for r in rounds if r["fact"]] and set(state["facts"]) == {"a blue lamp"}
    simulated = {d["fact"] for r in rounds for c in r["selection"]["candidates"] for d in c["simulations"].values()}
    assert {"a red lamp", "a green lamp", None} <= simulated  # Simulated facts existed but never entered.


def test_rewrite_simulations_do_not_shift_the_real_rewrites(case, tmp_path):
    state, _, _ = run(case, tmp_path, selection="probe_retrieval_clusters", search="rewrite")
    # The scripted rewriter numbers its outputs by call slot; any leaked simulated call would shift them.
    assert state["reformulated"][1] == "a room clarified"
    assert state["reformulated"][2:] == [f"a room with detail {r}" for r in range(1, 10)]
    for r in state["states"][1:]:
        assert r["selection"]["sampler"] == "clusters"
        assert len(r["selection"]["photos"]) == min(20, 100 - (r["round"] - 1) * 10)  # Pool shrinks by round.


def test_never_depends_on_the_target(case, tmp_path):
    first, _, v1 = run(case, tmp_path / "a", target_id=0)
    second, _, v2 = run(case, tmp_path / "b", target_id=90)
    assert first["dialog"] == second["dialog"] and decisions(first) == decisions(second) and v1.calls == v2.calls


def test_resumes_identically(case, tmp_path):
    full, _, _ = run(case, tmp_path / "full")
    with pytest.raises(UpstreamExecutionStop, match="deliberate"):
        run(case, tmp_path / "cut", questioner=LabQuestioner(fail_at=(4, 1)))
    resumed, _, _ = run(case, tmp_path / "cut")
    keep = lambda s: [(r.get("question"), r.get("fact"), r["target_rank"]) for r in s["states"]]
    assert keep(resumed) == keep(full) and decisions(resumed) == decisions(full)


def test_compare_selectors_reads_two_runs(case, tmp_path):
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    for arm, selection in (("a", "probe_vlm_clusters"), ("b", "probe_retrieval_clusters")):
        for target in (0, 5, 9):
            run(case, tmp_path / arm / str(target), selection=selection, target_id=target)
            folder = tmp_path / f"run_{arm}"
            (folder / "dialogues").mkdir(parents=True, exist_ok=True)
            (tmp_path / arm / str(target) / "case.json").rename(folder / "dialogues" / f"{target}.json")
        (folder / "identity.json").write_text(json.dumps({"selection": selection, "search": "facts"}))
    out = subprocess.run([sys.executable, str(root / "scripts/compare_selectors.py"), str(tmp_path / "run_a"),
                          str(tmp_path / "run_b")], capture_output=True, text=True, check=True).stdout
    report = json.loads(out)
    assert report["targets"] == 3 and report["b"]["label"] == "probe_retrieval_clusters+facts"
    assert len(report["method_b"]["recall@10_by_round"]) == 11
    assert report["method_b"]["selection"]["per_target"]["simulations"] > 0
    assert "entropy_and_retrieval_agree" in report["method_b"]["selection"]
