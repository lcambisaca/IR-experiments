"""Question and answer tagging rules for the descriptive question-type analysis."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import question_types as qt  # noqa: E402


def test_question_types_follow_the_rule_order():
    assert qt.question_type("What color is the man's shirt?") == "colour"          # colour before people
    assert qt.question_type("How many people are at the table?") == "count"
    assert qt.question_type("what is the other object in the image?") == "other objects"
    assert qt.question_type("Is the giraffe in a zoo or outdoors?") == "setting"
    assert qt.question_type("What type of train is it?") == "type / material"
    assert qt.question_type("Is the room clean?") == "other"


def test_answer_types_compare_against_what_is_already_known():
    known = qt.words("a clean living room with a fireplace") | qt.words("What color is the rug?")
    assert qt.answer_type("brown", known) == "new detail"
    assert qt.answer_type("a clean living room", known) == "nothing new"
    assert qt.answer_type("not visible", known) == "non-answer"
    assert qt.answer_type("Yes.", known) == "yes/no"


def test_repeats_ignore_formatting():
    assert qt.normalise("**Question:** What color is it?") == qt.normalise("what color is it")
