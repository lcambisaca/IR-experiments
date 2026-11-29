"""Fixed, past-only vector baselines for rescoring completed live conversations.

These methods change scoring only; they do not generate a new conversation. The
QA inputs are embeddings of the actual question followed by its actual answer.
They are raw dialogue, not verified facts: no answer filtering or inference is
performed here. Every vector is normalized before ranking. History and EMA
prefix means are normalized before mixing with the original caption so that
their fixed 0.7/0.3 weights have the same interpretation as ``caption_mix``.
"""
import torch


CAPTION_SHARE = 0.3
EMA_DECAY = 0.5
QA_WEIGHT = 0.5
MIX_QA_WEIGHT = 0.25


def _validate(vectors, name, *, rows=None, width=None):
    if not isinstance(vectors, torch.Tensor) or not vectors.is_floating_point():
        raise ValueError(f"{name} must be a floating-point tensor.")
    if vectors.ndim != 2 or vectors.shape[1] < 1:
        raise ValueError(f"{name} must have shape [states, dimensions].")
    if rows is not None and vectors.shape[0] != rows:
        raise ValueError(f"{name} has the wrong number of states.")
    if width is not None and vectors.shape[1] != width:
        raise ValueError(f"{name} has the wrong embedding width.")
    if not torch.isfinite(vectors).all():
        raise ValueError(f"{name} contains nonfinite values.")
    lengths = vectors.norm(dim=-1)
    if not torch.allclose(lengths, torch.ones_like(lengths), atol=1e-4, rtol=1e-4):
        raise ValueError(f"{name} must contain unit-normalized vectors.")


def _unit(vectors, name):
    lengths = vectors.norm(dim=-1, keepdim=True)
    if not torch.isfinite(lengths).all() or (lengths <= 1e-8).any():
        raise ValueError(f"{name} produced a zero or nonfinite query vector.")
    return vectors / lengths


def query_vectors(rewrites, qa_vectors=None):
    """Return normalized ``[T, D]`` query vectors with fixed, untuned settings.

    ``rewrites[0]`` is the initial caption; later rows are the descriptions after
    each actual interaction. Optional ``qa_vectors[i]`` embeds interaction i+1,
    so its required shape is ``[T-1, D]``. All inputs must already be normalized
    floating-point vectors, on the same device and with the same dtype.

    At state t every output uses only rows <= t of rewrites and rows < t of QA.
    All methods share exactly the same state-0 vector. Supplying QA adds two
    methods: caption + 0.5 mean-QA, and 0.7 rewrite + 0.3 caption + 0.25 mean-QA.
    """
    _validate(rewrites, "rewrites")
    if rewrites.shape[0] < 1:
        raise ValueError("rewrites must include the initial caption.")
    if qa_vectors is not None:
        _validate(qa_vectors, "qa_vectors", rows=len(rewrites) - 1, width=rewrites.shape[1])
        if qa_vectors.device != rewrites.device or qa_vectors.dtype != rewrites.dtype:
            raise ValueError("qa_vectors must have the same device and dtype as rewrites.")

    current = _unit(rewrites, "rewrite")
    caption = current[:1].expand_as(current)
    counts = torch.arange(1, len(current) + 1, device=current.device, dtype=current.dtype)[:, None]
    history = _unit(current.cumsum(0) / counts, "history_mean")
    weighted, total, ema_rows = torch.zeros_like(current[0]), 0.0, []
    for row in current:
        weighted = EMA_DECAY * weighted + row
        total = EMA_DECAY * total + 1.0
        ema_rows.append(weighted / total)
    ema = _unit(torch.stack(ema_rows), "ema_mean")

    mix = lambda value: (1 - CAPTION_SHARE) * value + CAPTION_SHARE * caption
    values = {
        "rewrite": current,
        "caption_mix": mix(current),
        "history_mean": history,
        "history_mix": mix(history),
        "ema_mix": mix(ema),
    }
    if qa_vectors is not None:
        qa_counts = torch.arange(1, len(current), device=current.device, dtype=current.dtype)[:, None]
        mean_qa = torch.cat([torch.zeros_like(current[:1]), qa_vectors.cumsum(0) / qa_counts], dim=0)
        values["caption_qa"] = caption + QA_WEIGHT * mean_qa
        values["rewrite_qa"] = mix(current) + MIX_QA_WEIGHT * mean_qa

    output = {}
    for name, vectors in values.items():
        result = _unit(vectors, name)
        result[0] = current[0]
        output[name] = result
    return output
