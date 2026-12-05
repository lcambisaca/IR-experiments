"""Vision-written candidate questions (question_writer.py, arm probe_vlm_written), with fake models (CPU)."""
from pathlib import Path

from PIL import Image

from agentir.live import generate_live_dialogue
from agentir.question_writer import grid_photos, make_grid, parse_questions
from test_live import RoundRobinKMeans, ScriptedAnswerer, case  # noqa: F401
from test_retrieval_selector import LabQuestioner


class FakeWriter:
    """Writes the same numbered list every round; repeats and banned questions must be dropped."""

    def __init__(self):
        self.calls, self.parked = [], 0

    def write(self, paths, prompt):
        self.calls.append(([Path(p).name for p in paths], prompt))
        return "1. What color is the sofa?\n2) How many lamps are there?\n- What is on the wall?\nWhat color is the sofa?", False

    def park(self):
        self.parked += 1


class SplitVision:
    """PlugIR's scripted questions get one answer on every photo; written questions vary by photo."""

    def answer(self, paths, question):
        if "detail" in question:
            return ["blue"] * len(paths)
        return [["red", "green", "white"][int(str(p)[-6:-4]) % 3] for p in paths]

    def park(self):
        pass


def run(case, folder, target_id=0):
    root = folder / "images"
    for name in case["retriever"].cache.paths:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (4, 4)).save(root / name)
    qwen, writer = LabQuestioner(), FakeWriter()
    state = generate_live_dialogue(**case, initial_caption="a room", target_id=target_id, questioner=qwen,
        answerer=ScriptedAnswerer(qwen), n_states=6, checkpoint_path=folder / "case.json", run_identity="test",
        _kmeans=RoundRobinKMeans(), search="facts", selection="probe_vlm_written", vlm=SplitVision(),
        image_root=root, writer_model=writer)
    return state, writer


def test_parse_questions_cleans_numbering_and_drops_repeats_and_banned():
    reply = '1. What color is the car?\n2) How many dogs?\n- "Where is the cat?"\nnot a question\nWhat color is the car?'
    assert parse_questions(reply) == ["What color is the car?", "How many dogs?", "Where is the cat?"]
    assert parse_questions(reply, banned=["what color is the car?"]) == ["How many dogs?", "Where is the cat?"]
    assert parse_questions(reply, k=1) == ["What color is the car?"]


def test_parse_questions_drops_photo_references_and_yes_no():
    reply = ("What kind of clothing is worn by the person in the third photo?\nIs the truck white?\n"
             "Are there clouds?\nWhat colour is the image border?\nWhat color is the truck?\nIsland or city?")
    assert parse_questions(reply) == ["What color is the truck?", "Island or city?"]


def test_parse_questions_drops_rephrasings_of_banned_questions():
    banned = ["What color is the rider's jacket or clothing?"]
    reply = "What is the color of the rider's jacket?\nWhat color is the horse?\nHow many dogs are there?"
    assert parse_questions(reply, banned=banned) == ["What color is the horse?", "How many dogs are there?"]


def test_grid_uses_plugir_representatives_and_fills_to_ten(tmp_path):
    record = {"pool": list(range(100, 130)), "order": list(range(29, -1, -1)), "labels": [p % 4 for p in range(30)]}
    photos = grid_photos(record)
    assert photos[:4] == [100 + next(p for p in record["order"] if p % 4 == c) for c in range(4)]
    assert len(photos) == len(set(photos)) == 10
    paths = []
    for i in range(10):
        paths.append(tmp_path / f"{i}.jpg")
        Image.new("RGB", (30, 20), (i * 20, 0, 0)).save(paths[-1])
    assert make_grid(paths).size == (1120, 448)


def test_written_questions_join_the_list_and_can_be_chosen(case, tmp_path):
    state, writer = run(case, tmp_path)
    rounds = state["states"][1:]
    asked = [r["question"] for r in rounds]
    for i, r in enumerate(rounds):
        log = r["selection"]
        assert len(log["written"]["photos"]) == 10 and len(writer.calls[i][0]) == 10
        assert not set(log["written"]["questions"]) & set(asked[:i])  # Already-asked questions are banned.
        assert all(q in writer.calls[i][1] for q in asked[:i])  # And named in the prompt.
        assert {c["source"] for c in log["candidates"]} == {"plugir", "vision"} or not log["written"]["questions"]
    assert rounds[0]["selection"]["chosen_source"] == "vision" and rounds[0]["question"] == "What color is the sofa?"
    assert "What color is the sofa?" not in rounds[1]["selection"]["written"]["questions"]
    # Once all three are used up, only PlugIR's questions remain and the choice falls back to PlugIR.
    assert rounds[3]["selection"]["written"]["questions"] == [] and rounds[3]["selection"]["fallback_to_plugir"]
    assert ".jpg" not in "".join(prompt for _, prompt in writer.calls) and writer.parked == len(writer.calls)


def test_writer_never_depends_on_the_target(case, tmp_path):
    first, w1 = run(case, tmp_path / "a", target_id=0)
    second, w2 = run(case, tmp_path / "b", target_id=90)
    assert first["dialog"] == second["dialog"] and w1.calls == w2.calls
