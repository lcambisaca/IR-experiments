"""Comparison re-ranking agent: trials, parsing, requests, resume and scoring, with a fake model."""
import base64
import io
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import agent_rerank as a  # noqa: E402


def write_sanity(tmp_path):
    rows, conversations = [], []
    for t in range(2):
        target = f"img/t{t}.jpg"
        states = [{"question": None, "answer": None}] + [{"question": f"q{i}", "answer": f"a{i}"} for i in range(1, 11)]
        conversations.append({"target": target, "caption": f"caption {t}", "states": states})
        for rnd in (0, 5):
            rows.append({"target": target, "round": rnd, "image": target, "kind": "target", "blip_rank": 3,
                         "p_accept": 0.9, "label": "accept"})
            for k in range(5):
                rows.append({"target": target, "round": rnd, "image": f"img/n{t}{k}.jpg", "kind": "near_miss",
                             "blip_rank": [1, 2, 4, 5, 6][k], "p_accept": 0.95 if k == 0 else 0.1,
                             "label": "accept" if k == 0 else "reject"})
            rows.append({"target": target, "round": rnd, "image": "img/random.jpg", "kind": "random",
                         "blip_rank": 9000, "p_accept": 0.0, "label": "reject"})
    sanity = tmp_path / "sanity.jsonl"
    sanity.write_text("\n".join(json.dumps(r) for r in rows))
    conv = tmp_path / "conversations.json"
    conv.write_text(json.dumps({"conversations": conversations}))
    return sanity, conv


def test_trials_shuffle_target_and_lookalikes_and_keep_baselines_aligned(tmp_path):
    trials = a.build_trials(*write_sanity(tmp_path))
    assert len(trials) == 4
    t = trials[0]
    assert len(t["images"]) == 6 and "img/random.jpg" not in t["images"]
    assert t["images"][t["target_slot"] - 1] == t["target"]
    assert t["judge_p_accept"][t["target_slot"] - 1] == 0.9 and t["blip_rank"][t["target_slot"] - 1] == 3
    assert t["dialogue"].startswith("Caption: caption 0")
    assert a.build_trials(*write_sanity(tmp_path))[0]["images"] == t["images"]  # Seeded: same order every time.


def test_baselines_rank_by_blip_and_by_judge():
    trial = {"images": list("abcdef"), "target_slot": 2, "blip_rank": [2, 3, 1, 4, 5, 6],
             "judge_p_accept": [0.1, 0.9, 0.95, 0.1, 0.1, 0.1], "judge_label": ["reject", "accept", "accept"] + ["reject"] * 3}
    b = a.baseline_rankings(trial)
    assert b["BLIP order"][0] == 3 and b["per-photo judge (3B), P(accept)"][:2] == [3, 2]
    assert b["per-photo judge (3B), accept first"][:2] == [3, 2]


@pytest.mark.parametrize("content, ok", [
    ("Details: red car.\n1: no car\n2: fits\nRANKING: 2, 1, 3, 4, 5, 6", True),
    ("ranking: 2,1,3,4,5,6", True),
    ("RANKING: 1, 2, 3, 4, 5, 6\n...on reflection...\nRANKING: 6, 5, 4, 3, 2, 1", True),  # Last line wins.
    ("RANKING: 2, 2, 3, 4, 5, 6", False), ("RANKING: 1, 2, 3, 4, 5, 7", False),
    ("RANKING: 1, 2, 3", False), ("Photo 2 fits best.", False), ("", False),
])
def test_ranking_must_be_a_permutation_on_the_last_ranking_line(content, ok):
    answer = a.parse_ranking(content, 6)
    assert (answer is not None) == ok
    if ok and "reflection" in content:
        assert answer["ranking"][0] == 6


def test_slot_probabilities_sum_token_variants_and_rank_slots():
    entries = [{"token": "3", "logprob": math.log(0.5)}, {"token": " 3", "logprob": math.log(0.1)},
               {"token": "1", "logprob": math.log(0.3)}, {"token": "The", "logprob": math.log(0.1)}]
    answer = a.parse_slot_probs({"logprobs": [{"top_logprobs": entries}]}, 6)
    assert answer["ranking"][:2] == [3, 1] and answer["p_slot"][3] == pytest.approx(0.6 / 0.9)
    with pytest.raises(a.v.SetupError):
        a.parse_slot_probs({"message": {"content": "3"}}, 6)


def test_requests_compare_with_schema_and_direct_with_one_token(monkeypatch):
    sent = []

    def fake_urlopen(request, timeout):
        body = json.loads(request.data)
        sent.append(body)
        if "logprobs" in body:
            return io.BytesIO(json.dumps({"done": True, "logprobs": [{"top_logprobs": [{"token": "4", "logprob": 0.0}]}]}).encode())
        return io.BytesIO(json.dumps({"done": True, "message": {"content": "1: wrong colour\nRANKING: 4, 1, 2, 3, 5, 6"}}).encode())
    monkeypatch.setattr(a.urllib.request, "urlopen", fake_urlopen)
    assert a.ask_grid("m", "compare", "Caption: x", "IMG", 6)["ranking"][0] == 4
    assert a.ask_grid("m", "compare_direct", "Caption: x", "IMG", 6)["ranking"][0] == 4
    compare, direct = sent
    # No JSON schema: Ollama's grammar crashed on these answers.
    assert "format" not in compare and "logprobs" not in compare and compare["messages"][1]["images"] == ["IMG"]
    assert "RANKING:" in compare["messages"][1]["content"]
    assert direct["options"]["num_predict"] == 1 and direct["logprobs"] is True and "format" not in direct
    assert "Caption: x" in compare["messages"][1]["content"]


def fake_server(monkeypatch, replies):
    """Answer each request with the next reply text; return the request bodies sent."""
    sent = []

    def fake_urlopen(request, timeout):
        if request.full_url.endswith("/api/generate"):  # Unloading the model after a failed answer.
            return io.BytesIO(b'{"done": true, "done_reason": "unload"}')
        sent.append(json.loads(request.data))
        return io.BytesIO(json.dumps({"done": True, "done_reason": "stop", "eval_count": 9,
                                      "message": {"content": replies[len(sent) - 1]}}).encode())
    monkeypatch.setattr(a.urllib.request, "urlopen", fake_urlopen)
    return sent


LOOPING = "Photo 1: woman, car, laptop on lap, laptop on lap\nPhoto 2: laptop on lap, " + "laptop on lap, " * 80


def test_a_looping_answer_is_rescued_by_a_follow_up_turn_with_its_own_photo_lines(monkeypatch):
    sent = fake_server(monkeypatch, [LOOPING, "RANKING: 2, 1, 3, 4, 5, 6"])
    answer = a.ask_grid("m", "compare", "Caption: x", "IMG", 6)
    assert answer["ranking"][0] == 2 and answer["rescued"] and answer["attempt"] == 1
    follow_up = sent[1]
    assert follow_up["options"]["num_predict"] == a.RESCUE_TOKENS and follow_up["options"]["temperature"] == 0
    notes = follow_up["messages"][2]
    assert notes["role"] == "assistant" and notes["content"].startswith("Photo 1:") and len(notes["content"]) < 300
    assert follow_up["messages"][3]["content"].startswith("Now write only the last line: RANKING:")
    assert follow_up["messages"][1]["images"] == ["IMG"]


def test_retries_sample_instead_of_repeating_the_greedy_answer(monkeypatch):
    echo = "Q: What is the woman doing?\nA: a woman is seated in a car"  # No photo lines: nothing to rescue.
    sent = fake_server(monkeypatch, [echo, echo, "Photo 1: no car\nRANKING: 3, 1, 2, 4, 5, 6"])
    answer = a.ask_grid("m", "compare", "Caption: x", "IMG", 6)
    assert answer["ranking"][0] == 3 and answer["attempt"] == 3 and "rescued" not in answer
    assert [b["options"]["temperature"] for b in sent] == [0, a.RETRY_TEMPERATURE, a.RETRY_TEMPERATURE]
    assert len({b["options"]["seed"] for b in sent}) == 3


def test_photo_notes_keep_each_photo_line_once():
    assert a.photo_notes("Details: car\nPhoto 1: red car\nphoto 2: no car\nPhoto 1: red car\nRANKING: 1", 6) == \
        "Photo 1: red car\nphoto 2: no car"
    assert a.photo_notes("Q: what?\nA: a car", 6) == ""


def test_empty_placeholder_replies_are_reported_and_a_failing_server_stops_the_run(tmp_path, monkeypatch, capsys):
    placeholder = {"model": "", "created_at": "0001-01-01T00:00:00Z", "message": {"role": "", "content": ""}, "done": False}
    monkeypatch.setattr(a.urllib.request, "urlopen", lambda request, timeout: io.BytesIO(json.dumps(placeholder).encode()))
    assert a.ask_grid("m", "compare", "Caption: x", "IMG", 6) is None
    assert "empty reply from the server" in capsys.readouterr().out
    trials = a.build_trials(*write_sanity(tmp_path))
    monkeypatch.setattr(a, "OUT", tmp_path / "out")
    monkeypatch.setattr(a.v, "fetch_image", lambda name: name)
    monkeypatch.setattr(a, "make_grid", lambda paths: "GRID")
    monkeypatch.setattr(a, "MAX_FAILURES_IN_A_ROW", 2)
    with pytest.raises(a.v.SetupError, match="in a row"):
        a.run(trials, "fake:1b", "compare")


def test_every_failed_answer_restarts_the_model_and_good_answers_do_not(monkeypatch):
    unloads = []
    monkeypatch.setattr(a, "unload", unloads.append)
    fake_server(monkeypatch, ["no ranking", "Photo 1: x\nRANKING: 3, 1, 2, 4, 5, 6"])
    assert a.ask_grid("m", "compare", "Caption: x", "IMG", 6)["attempt"] == 2 and unloads == ["m"]
    fake_server(monkeypatch, ["The", "3"])  # compare_direct: a first token that is no photo number.
    monkeypatch.setattr(a, "parse_slot_probs", lambda reply, n: None)
    assert a.ask_grid("m", "compare_direct", "Caption: x", "IMG", 6) is None and unloads == ["m"] * 4


def test_a_repeat_limit_abort_restarts_the_model_before_the_next_attempt(monkeypatch, capsys):
    sent = []

    def fake_urlopen(request, timeout):  # Kaggle: once Ollama aborted one answer, every later one failed.
        sent.append((request.full_url, json.loads(request.data)))
        if request.full_url.endswith("/api/generate"):
            return io.BytesIO(b'{"done": true, "done_reason": "unload"}')
        if len(sent) == 1:
            body = io.BytesIO(b'{"error":"prediction aborted, token repeat limit reached"}')
            raise a.urllib.error.HTTPError(a.v.OLLAMA_URL, 500, "Internal Server Error", {}, body)
        return io.BytesIO(json.dumps({"done": True, "message": {"content": "Photo 1: gull\nRANKING: 5, 1, 2, 3, 4, 6"}}).encode())
    monkeypatch.setattr(a.urllib.request, "urlopen", fake_urlopen)
    answer = a.ask_grid("m", "compare", "Caption: x", "IMG", 6)
    assert answer["ranking"][0] == 5 and answer["attempt"] == 2
    assert [url.rsplit("/", 1)[1] for url, _ in sent] == ["chat", "generate", "chat"]
    assert sent[1][1] == {"model": "m", "keep_alive": 0}
    assert "restarted the model" in capsys.readouterr().out


def test_run_reports_how_many_trials_got_no_answer(tmp_path, monkeypatch, capsys):
    trials = a.build_trials(*write_sanity(tmp_path))
    monkeypatch.setattr(a, "OUT", tmp_path / "out")
    monkeypatch.setattr(a.v, "fetch_image", lambda name: name)
    monkeypatch.setattr(a, "make_grid", lambda paths: "GRID")
    replies = iter([None, {"ranking": [1, 2, 3, 4, 5, 6]}, None, {"ranking": [1, 2, 3, 4, 5, 6]}])
    monkeypatch.setattr(a, "ask_grid", lambda *args: next(replies))
    a.run(trials, "fake:1b", "compare")
    assert "2 of 4 trials got no valid answer" in capsys.readouterr().out


def test_score_also_compares_on_answered_trials_only(tmp_path, monkeypatch, capsys):
    trials = a.build_trials(*write_sanity(tmp_path))
    out = tmp_path / "out"
    out.mkdir()
    answers = {t["id"]: {"ranking": [t["target_slot"]] + [s for s in range(1, 7) if s != t["target_slot"]]}
               for t in trials[:3]}
    (out / "answers_fake_1b_compare_abc.json").write_text(json.dumps(answers))
    a.score(trials, out)
    printed = capsys.readouterr().out
    assert "missing 1" in printed and "on the 3 answered trials only: 100.0% vs judge 0.0%" in printed


def test_grid_is_three_by_two_cells(tmp_path):
    from PIL import Image
    paths = []
    for i in range(6):
        path = tmp_path / f"p{i}.jpg"
        Image.new("RGB", (640, 480), (40 * i, 0, 0)).save(path)
        paths.append(path)
    grid = Image.open(io.BytesIO(base64.b64decode(a.make_grid(paths))))
    assert grid.size == (3 * a.TILE, 2 * a.TILE)


def test_run_resumes_and_score_compares_against_the_judge(tmp_path, monkeypatch, capsys):
    trials = a.build_trials(*write_sanity(tmp_path))
    monkeypatch.setattr(a, "OUT", tmp_path / "out")
    monkeypatch.setattr(a.v, "fetch_image", lambda name: name)
    monkeypatch.setattr(a, "make_grid", lambda paths: "GRID")
    picks = {t["id"]: t["target_slot"] for t in trials}
    calls = []

    def fake_ask(model, prompt, dialogue, grid, n):  # Always ranks the target first.
        trial = next(t for t in trials if t["dialogue"] == dialogue and t["id"] not in calls)
        calls.append(trial["id"])
        first = picks[trial["id"]]
        return {"ranking": [first] + [s for s in range(1, n + 1) if s != first]}
    monkeypatch.setattr(a, "ask_grid", fake_ask)
    a.run(trials, "fake:1b", "compare")
    assert len(calls) == 4
    monkeypatch.setattr(a, "ask_grid", lambda *args: pytest.fail("saved answers should be reused"))
    a.run(trials, "fake:1b", "compare")
    methods = a.score(trials, tmp_path / "out")
    assert sum(methods["fake_1b_compare"]) == 4
    # In the fake set the judge prefers a look-alike (p 0.95), so it never ranks the target first.
    assert sum(methods["per-photo judge (3B), P(accept)"]) == 0
    assert "vs judge P(accept): +100.0" in capsys.readouterr().out


def test_baselines_reproduce_on_the_committed_sanity_set():
    trials = a.build_trials()
    assert len(trials) == 300
    hits = lambda name: 100 * sum(a.top1(a.baseline_rankings(t)[name], t) for t in trials) / len(trials)
    assert hits("BLIP order") == pytest.approx(38.7, abs=0.05)
    assert hits("per-photo judge (3B), P(accept)") == pytest.approx(50.0)
    assert hits("per-photo judge (3B), accept first") == pytest.approx(44.3, abs=0.05)
