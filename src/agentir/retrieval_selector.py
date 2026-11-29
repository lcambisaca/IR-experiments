"""Evaluation-only question selectors: which photos are sampled is separate from how a question is scored.

PlugIR's minimum-KL choice and the answer-entropy agent (probe_agent.py, `probe_vlm`) stay unchanged.
This module adds three arms, so sampling and scoring are never changed together:

    selection                  photos sampled (SAMPLERS)       question score (SCORERS)
    probe_vlm (probe_agent.py) top 20 by current score         answer entropy
    probe_retrieval            top 20 by current score         simulated retrieval gain
    probe_vlm_clusters         2 per PlugIR cluster (20)       answer entropy
    probe_retrieval_clusters   2 per PlugIR cluster (20)       simulated retrieval gain
    probe_vlm_written          top 20 by current score         answer entropy, over PlugIR's questions plus
                                                               3 written by a vision model (question_writer.py)

Every arm uses the same vision model (Qwen2.5-VL-3B) to predict each candidate question's answer on each
sampled photo, and logs both scores, so the two can be compared round by round.

Simulated retrieval gain. Each sampled photo is treated in turn as a hypothetical target. Its predicted
answer goes through the run's real query construction (`simulate`, built in live.py: the Qwen rewrite,
or fact extraction + fact fusion), the full collection is searched, and

    score(question) = mean over sampled photos of (1 / rank_after - 1 / rank_before).

Photos are weighted equally, as in the entropy score. This is a proxy for usefulness to the retrieval
pipeline. It says nothing certain about the real target, which may not be among the sampled photos and
whose answer comes from the user (BLIP-2), not from the agent's vision model.

What the selector may see: the current scores over the collection (`cossim_prev`), candidate questions,
sampled photos and their ranks, and `simulate`. It never receives the namespace, the real target's
name, image, answer or rank. Simulated answers and facts never enter the real conversation (live.py
checks this after every simulation). If no factual question has a positive score, the choice falls back
to PlugIR's own minimum-KL question (deterministic).
"""
from collections import Counter
import time

import torch

from .probe_agent import OPINION, VLM_PHOTOS, answer_entropy, bucket
from .retrieval import ranks_for_targets

ARMS = {"probe_retrieval": ("top", "retrieval"),
        "probe_vlm_clusters": ("clusters", "entropy"),
        "probe_retrieval_clusters": ("clusters", "retrieval"),
        "probe_vlm_written": ("top", "entropy")}
WRITES = {"probe_vlm_written"}  # Arms whose candidate list also gets vision-written questions.
PER_CLUSTER = 2  # Photos per PlugIR cluster; 10 clusters x 2 keeps the 20-photo budget of the top-20 arm.


def sample_top(cossim_prev, n=VLM_PHOTOS):
    """The answer-entropy agent's sample: the current top n (identical to probe_agent.py)."""
    return cossim_prev.argsort(descending=True)[:n].tolist()


def sample_clusters(record, n=VLM_PHOTOS, per_cluster=PER_CLUSTER):
    """Up to `per_cluster` photos from each of PlugIR's clusters, in PlugIR's own order.

    PlugIR sorts its pool by how specific each photo's catalogue caption is (lowest caption entropy first)
    and shows the first photo of each cluster as that cluster's representative. The first pick here is
    exactly that representative; the second is the next photo of the same cluster in the same order.
    Clusters with too few photos leave slots, which are filled from the whole pool in the same order,
    so the sample has n photos (with PlugIR's settings the pool never drops below 50; a smaller pool is
    sampled whole).
    """
    order, labels, pool = record["order"], record["labels"], record["pool"]
    picked = []
    for cluster in range(10):
        picked += [p for p in order if labels[p] == cluster][:per_cluster]
    picked += [p for p in order if p not in picked]
    return [pool[p] for p in picked[:n]]


def recording_related_captions(namespace, record):
    """PlugIR's get_related_captions, line for line, that also records its pool, clusters and order.

    Upstream returns caption strings only. The cluster sampler needs the photos behind them, and refitting
    KMeans would use up random numbers and change PlugIR's later clusters, so the one real fit is recorded.
    A test checks this copy returns the same captions and leaves the same random state as upstream.
    """
    def get_related_captions(caption_recon, round=1):
        ns = namespace
        threshold_low, captions, img_embs = ns["threshold_low"], ns["captions"], ns["img_embs"]
        get_text_features, normalize = ns["get_text_features"], ns["normalize"]
        caps = []
        related_size = int(threshold_low - (round-1) * (threshold_low / 10.0))
        emb = normalize(get_text_features(caption_recon), dim=-1)
        sim = torch.matmul(emb, img_embs.T).squeeze()
        topk = sim.argsort()[-related_size:]
        img_embs_topk = img_embs[topk]

        entropies = torch.zeros([related_size])
        for i in range(related_size):
            cap = captions[topk[i].item()]['caption']
            emb = normalize(get_text_features(cap), dim=-1)
            sim = torch.matmul(emb, img_embs_topk.T).squeeze()
            p = torch.nn.functional.softmax(sim, dim=0)
            entropy = (-p * p.log()).sum().detach().cpu()
            entropies[i] += entropy
        idx_entropies_sorted = entropies.argsort()

        cluster_label = ns["kmeans"].fit_predict(img_embs_topk)
        cluster_label_sorted = cluster_label[idx_entropies_sorted]
        for i in range(10):
            if (cluster_label_sorted == i).any():
                idx_c = (cluster_label_sorted == i).nonzero().squeeze().min()
                caps.append(captions[topk[idx_entropies_sorted[idx_c]].item()]['caption'][0])

        record.clear()
        record.update(round=round, pool=topk.tolist(), labels=[int(x) for x in cluster_label.tolist()],
                      order=idx_entropies_sorted.tolist())
        return caps

    return get_related_captions


def retrieval_gain(scores_after, photos, ranks_before):
    """Per photo 1/rank_after - 1/rank_before, where rank_after is that photo's rank under scores_after."""
    after = ranks_for_targets(scores_after.reshape(1, -1).expand(len(photos), -1).cpu(), photos)
    return [1 / int(a) - 1 / int(b) for a, b in zip(after, ranks_before)], [int(a) for a in after]


def make_selector(selection, *, plugir_select, search_space, questioner, vlm, resolve_image, simulate,
                  cluster_record=None, log, writer=None):
    """Return a drop-in replacement for PlugIR's select_question.

    plugir_select   PlugIR's original select_question (the fallback).
    simulate        simulate(question, answer) -> (scores over the whole collection, details dict). It runs
                    the real query construction from a copy of the current state; cached and isolated in live.py.
    cluster_record  filled by recording_related_captions earlier in the same round (cluster samplers only).
    log             receives this round's decision record.
    writer          writer(round, questions) -> (extra questions, record); only for WRITES arms. The extra
                    questions join PlugIR's list for scoring; the fallback still picks from PlugIR's own list.
    """
    if selection not in ARMS:
        raise ValueError(f"Unknown selection {selection!r}.")
    sampler, scorer = ARMS[selection]

    def select_question(caption_recon="", questions=[], cossim_prev=None, k=10, img_embs=None,
                        threshold=500, round=1):
        started = time.perf_counter()
        plugir_choice = lambda: plugir_select(caption_recon=caption_recon, questions=questions,
                                              cossim_prev=cossim_prev, k=k, img_embs=img_embs,
                                              threshold=threshold, round=round)
        written, write_record = writer(round, list(questions)) if writer is not None else ([], None)
        unique = list(dict.fromkeys(list(questions) + list(written)))
        factual = [q for q in unique if not OPINION.search(q)]
        entry = {"selection": selection, "sampler": sampler, "scorer": scorer,
                 "skipped_opinion": [q for q in unique if q not in factual], "candidates": []}
        if writer is not None:
            entry["written"] = write_record
        if not factual:
            entry.update(chosen=plugir_choice(), fallback_to_plugir=True, fallback_reason="no factual question")
            entry["cost"] = {"seconds": time.perf_counter() - started}
            log(entry)
            return entry["chosen"]
        if sampler == "top":
            photos = sample_top(cossim_prev)
        else:
            if cluster_record.get("round") != round:
                raise RuntimeError("Cluster sample is not from this round.")
            photos = sample_clusters(cluster_record)
        before = ranks_for_targets(cossim_prev.reshape(1, -1).expand(len(photos), -1).cpu(), photos).tolist()
        paths = [resolve_image(search_space[i]) for i in photos]
        questioner.park()  # Free GPU memory for the vision model.
        vlm_started = time.perf_counter()
        try:
            predicted = {q: vlm.answer(paths, q) for q in factual}
        finally:
            vlm.park()
        vlm_seconds = time.perf_counter() - vlm_started
        sim_started, simulated = time.perf_counter(), {}
        for question in factual:
            row = {"question": question, "source": "plugir" if question in questions else "vision",
                   "entropy": answer_entropy(predicted[question]),
                   "answers": dict(Counter(bucket(a) for a in predicted[question]))}
            if scorer == "retrieval":
                gains, after = [], []
                for i, photo in enumerate(photos):
                    answer = predicted[question][i]
                    if (question, answer) not in simulated:
                        simulated[(question, answer)] = simulate(question, answer)
                    scores, details = simulated[(question, answer)]
                    gain, rank = retrieval_gain(scores, [photo], [before[i]])
                    gains.append(gain[0])
                    after.append(rank[0])
                row["retrieval"] = sum(gains) / len(gains)
                row["rank_after"] = after
                row["simulations"] = {a: d for (q, a), (_, d) in simulated.items() if q == question}
            row["score"] = row[scorer]
            entry["candidates"].append(row)
        best = max(entry["candidates"], key=lambda r: r["score"])  # Ties: first in PlugIR's question order.
        fallback = best["score"] <= 0
        entry.update(photos=[search_space[i] for i in photos], rank_before=before,
                     chosen=plugir_choice() if fallback else best["question"], fallback_to_plugir=fallback,
                     fallback_reason="no positive score" if fallback else None)
        entry["chosen_source"] = "plugir" if entry["chosen"] in questions else "vision"
        entry["cost"] = {"vlm_answers": len(photos) * len(factual), "vlm_seconds": vlm_seconds,
                         "simulations": len(simulated), "simulation_seconds": time.perf_counter() - sim_started,
                         "simulated_llm_calls": sum(d.get("llm_calls", 0) for _, d in simulated.values()),
                         "simulated_llm_new": sum(d.get("llm_new", 0) for _, d in simulated.values()),
                         "searches": sum(d.get("new_search", 1) for _, d in simulated.values()),
                         "seconds": time.perf_counter() - started}
        log(entry)
        return entry["chosen"]

    return select_question
