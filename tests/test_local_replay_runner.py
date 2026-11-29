"""Check trajectory endpoints and safe reuse of the offline text cache."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


SPEC = importlib.util.spec_from_file_location(
    "run_local_replay", Path(__file__).resolve().parents[1] / "scripts/run_local_replay.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_endpoints_respect_first_success_even_if_final_rank_is_lost():
    values = runner.example_endpoints(np.array([[1, 20, 30], [20, 9, 30], [20, 30, 40]]))
    assert values["questions_to_first_hit_capped11"].tolist() == [0, 1, 3]
    assert values["hits10_pp"].tolist() == [100, 100, 0]
    assert values["final_recall10_pp"].tolist() == [0, 0, 0]
    assert values["bri"][0] == 0


def test_text_cache_round_trip_uses_safe_types_and_rejects_wrong_vectors(tmp_path):
    class Retriever:
        def __init__(self):
            self.cache = SimpleNamespace(report={"model_revision": "frozen"})
            self.device, self.batch_size = torch.device("cpu"), 2
            self.images = torch.zeros(3, 2)
            self.calls = 0

        def embed_texts(self, texts):
            self.calls += 1
            return torch.tensor([[1., 0.]] * len(texts))

    retriever = Retriever()
    first, info = runner.encode_queries(retriever, ["a", "b", "a"], tmp_path)
    assert retriever.calls == 1 and len(first) == 2
    second, _ = runner.encode_queries(retriever, ["a", "b", "a"], tmp_path)
    assert retriever.calls == 1 and torch.equal(first["a"], second["a"])
    saved = torch.load(info["path"], weights_only=True)
    assert type(saved["identity"]["torch"]) is str
    saved["vectors"][0] = 0
    torch.save(saved, info["path"])
    import pytest
    with pytest.raises(ValueError, match="Non-normalized"):
        runner.encode_queries(retriever, ["a", "b", "a"], tmp_path)
