import pytest
import torch

from agentir.offline_replay import query_vectors


def unit(values):
    vectors = torch.tensor(values, dtype=torch.float32)
    return torch.nn.functional.normalize(vectors, dim=-1)


def test_every_method_shares_caption_state_and_unit_length():
    rewrites = unit([[1, 0, 0], [1, 2, 0], [0, 1, 2]])
    qa = unit([[0, 1, 0], [0, 0, 1]])
    original = rewrites.clone()
    results = query_vectors(rewrites, qa)
    assert set(results) == {"rewrite", "caption_mix", "history_mean", "history_mix", "ema_mix",
                            "caption_qa", "rewrite_qa"}
    for vectors in results.values():
        assert vectors.shape == rewrites.shape
        assert torch.equal(vectors[0], results["rewrite"][0])
        assert torch.allclose(vectors.norm(dim=-1), torch.ones(3))
    assert torch.equal(rewrites, original)


def test_future_rewrites_and_answers_do_not_change_any_past_query():
    rewrites = unit([[1, 0, 0], [1, 1, 0], [0, 1, 1], [0, 0, 1]])
    qa = unit([[1, 1, 0], [0, 1, 1], [1, 0, 1]])
    full = query_vectors(rewrites, qa)
    for states in range(1, len(rewrites)):
        prefix = query_vectors(rewrites[:states], qa[:states - 1])
        for method in full:
            assert torch.allclose(prefix[method], full[method][:states], atol=1e-7)
    changed, changed_qa = rewrites.clone(), qa.clone()
    changed[2:] = unit([[0, 2, 1], [1, 1, 1]])
    changed_qa[1:] = unit([[1, 1, 1], [2, 1, 0]])
    altered = query_vectors(changed, changed_qa)
    for method in full:
        assert torch.allclose(altered[method][:2], full[method][:2])


def test_qa_is_available_only_after_its_corresponding_question():
    rewrites = unit([[1, 0, 0], [1, 0, 0], [1, 0, 0]])
    qa = unit([[0, 1, 0], [0, 0, 1]])
    result = query_vectors(rewrites, qa)
    assert torch.allclose(result["caption_qa"][1], unit([[1, .5, 0]])[0])
    assert torch.allclose(result["caption_qa"][2], unit([[1, .25, .25]])[0])
    assert torch.allclose(result["rewrite_qa"][2], unit([[1, .125, .125]])[0])


def test_anchor_uses_normalized_history_instead_of_its_confidence_magnitude():
    result = query_vectors(unit([[1, 0], [0, 1]]))
    expected = torch.nn.functional.normalize(torch.tensor([.7 / 2 ** .5 + .3, .7 / 2 ** .5]), dim=0)
    assert torch.allclose(result["history_mix"][1], expected)
    assert "caption_qa" not in result and "rewrite_qa" not in result


def test_single_caption_accepts_empty_qa_without_nan():
    result = query_vectors(unit([[1, 0]]), torch.empty((0, 2)))
    assert all(torch.equal(v, unit([[1, 0]])) for v in result.values())


@pytest.mark.parametrize("bad", [
    torch.ones(2), torch.ones(2, 2, 2), torch.ones(2, 2), torch.zeros(2, 2),
    torch.tensor([[float("nan"), 0.]]), torch.tensor([[float("inf"), 0.]]),
    torch.empty(0, 2), torch.empty(1, 0), torch.tensor([[1, 0]]), [[1., 0.]],
])
def test_invalid_rewrite_vectors_fail_before_scoring(bad):
    with pytest.raises(ValueError):
        query_vectors(bad)


@pytest.mark.parametrize("qa", [
    torch.empty(0, 2), unit([[1, 0], [0, 1]]), unit([[1, 0, 0]]),
    torch.tensor([[float("nan"), 0.]]), torch.tensor([[2., 0.]]),
    torch.tensor([[1., 0.]], dtype=torch.float64),
])
def test_invalid_qa_vectors_fail_before_scoring(qa):
    with pytest.raises(ValueError):
        query_vectors(unit([[1, 0], [0, 1]]), qa)


def test_cancelling_history_is_rejected_instead_of_silently_returning_zero():
    with pytest.raises(ValueError, match="history_mean produced a zero"):
        query_vectors(unit([[1, 0], [-1, 0]]))
