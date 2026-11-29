"""A live copy of PlugIR with open models, as the baseline a real win must beat.

Follows PlugIR's generate_dialog.py (MIT) with its retrieval context, filtering and selection:
    1. Take the current query's top images, cluster them, and pick one caption per cluster.
    2. Ask for candidate questions that use those captions, filtering answerable ones.
    3. Pick the question that least disturbs the score distribution (KL selection).
    4. BLIP-2 answers while looking at the target; the LLM rewrites the conversation.

Arms, on the same targets, with the mix settings fixed before any of these runs:
    plugir      searches and chooses questions with the rewrite alone
    mix         the caption mix (share 0.3) also picks candidates and questions
The report also scores plugir's dialogues with shares 0.3 and 0.5, as a scoring-only change.

Differences from PlugIR: Qwen3 4B replaces gpt-3.5-turbo, captions come from caption_gallery.py
because PlugIR's file is not public, questions already asked are dropped, the "explain" line is
removed because replies are forced into JSON.

Usage: python live_plugir.py plugir 100     run one arm (saved after every target)
       python live_plugir.py report 100     compare the arms that have finished these targets
"""
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import random
import sys
import time

import torch
from torch.nn.functional import normalize, softmax

from agentir.cache import load_cache, read_json
from agentir.evaluation import matched_queries
from agentir.retrieval import BlipRetriever
import live_experiment as live
from live_variants import use_blip2
from ranking_experiments import compare, summary
from rerank_experiment import fetch


# SETTINGS
SEED = 42
ROUNDS = 10
N_QUESTIONS = 5          # PlugIR's q_n.
TRIES = 3                # Questions tried per slot before PlugIR's filter gives up.
RELATED_SIZE = 500       # Candidates in round 1; shrinks by a tenth each round.
CLUSTERS = 10
PRIMARY_MIX, SECONDARY_MIX = 0.3, 0.5
FALLBACK_QUESTION = "what is the other object in the image?"
CAPTIONS = "data/gallery_captions.json"
CAPTION_VECTORS = "data/embeddings/gallery_captions.pt"
STORE = "data/live/plugir_{arm}.json"
IMAGE_DIR = "data/live/photos"

REFERRING_SYSTEM = (
    "You are a proficient question generator tasked with aiding in the retrieval of a target image. "
    "Your role is to generate questions about the target image of the description via leveraging three "
    "key information sources:\n\n[Retrieval Candidates]: These are captions of images which are the "
    "candidates of the retrieval task for the target image described in [Description].\n[Description]: "
    "This is a concise explanation of the target image.\n[Dialogue]: Comprising question and answer "
    "pairs that seek additional details about the target image.\n\nYou should craft a question that "
    "narrows down the options for the attributes of the target image through drawing the information "
    "from the retrieval candidates. The generated question about the target image must be clear, "
    "succinct, and concise. Also, the question should only be asked about common objects in the "
    "description and candidates, which cannot be answered only from the description and the dialogue."
)
REFERRING_EXAMPLE = (
    "[Retrieval Candidates]\n0. man in yellow shirt\n1. a boy in a skateboard park\n2. the biker is "
    "performing a trick\n3. a man in a green hat doing half-pipe with a skateboard\n4. a skateboarding "
    "man catches the air in the midst of a trick\n[Description]\na man is doing a trick on a skateboard\n"
    "[Dialogue]\nQuestion: what type of trick is the man performing on the skateboard?\nAnswer: a jump\n"
    "Question: what is the location of the jump trick being performed?\nAnswer: a skate park\nQuestion: "
)
REFERRING_ANSWER = "what is the outfit of the man performing the jump trick at a skate park?"
FILTER_SYSTEM = (
    "Answer the question only according to the given context. If you cannot determine the answer or "
    'there are no objects that are asked by the question in the context , answer "Uncertain".'
)


def caption_vectors(retriever, paths, root):
    """BLIP text vectors of every gallery caption, in manifest order; encoded once."""
    path = root / CAPTION_VECTORS
    if path.is_file():
        return torch.load(path)
    store = read_json(root / CAPTIONS)
    texts = [store[name] for name in paths]
    output = []
    for start in range(0, len(texts), 2000):
        output.append(retriever.embed_texts(texts[start:start + 2000]))
        print(f"  caption vectors: {start + 2000}/{len(texts)}", flush=True)
    vectors = torch.cat(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(vectors, path)
    return vectors


def kmeans(vectors, clusters, seed, iterations=10):
    """Cosine k-means labels; PlugIR's library needs CUDA, so this is a plain version."""
    generator = torch.Generator().manual_seed(seed)
    centers = vectors[torch.randperm(len(vectors), generator=generator)[:clusters]]
    for _ in range(iterations):
        labels = (vectors @ centers.T).argmax(1)
        for c in range(clusters):
            if (labels == c).any():
                centers[c] = normalize(vectors[labels == c].mean(0), dim=-1)
    return (vectors @ centers.T).argmax(1)


def related_captions(scores, images, vectors, texts, round_number, seed):
    """PlugIR's candidates: per cluster of the top images, the lowest-entropy caption."""
    size = int(RELATED_SIZE - (round_number - 1) * (RELATED_SIZE / 10))
    top = scores.argsort()[-size:]
    p = softmax(vectors[top] @ images[top].T, dim=1)
    entropy = -(p * p.log()).sum(1)
    labels = kmeans(images[top], CLUSTERS, seed + round_number)
    chosen = []
    for position in entropy.argsort().tolist():
        if int(labels[position]) not in {label for label, _ in chosen}:
            chosen.append((int(labels[position]), texts[int(top[position])]))
    return [text for _, text in chosen]


def ask(caption, turns, candidates, prior, seed):
    listing = "".join(f"{i}. {text}\n" for i, text in enumerate(candidates))
    dialogue = "".join(f"Question: {q}\nAnswer: {a}\n" for q, a in turns)
    dialogue += "".join(f"Question: {q}\nAnswer:\n" for q in prior)
    prompt = f"[Retrieval Candidates]\n{listing}[Description]\n{caption}[Dialogue]\n{dialogue}Question: "
    messages = [{"role": "system", "content": REFERRING_SYSTEM},
                {"role": "user", "content": REFERRING_EXAMPLE},
                {"role": "assistant", "content": json.dumps({"question": REFERRING_ANSWER})},
                {"role": "user", "content": prompt}]
    text = live.chat(live.TEXT_MODEL, messages, 0.5, seed, 64, "question")
    first = text.split("?")[0].strip().splitlines()
    return first[0].strip() + "?" if first and first[0].strip() else FALLBACK_QUESTION


def uncertain(context, question, seed):
    """PlugIR's filter: a question the context can already answer adds nothing."""
    messages = [{"role": "system", "content": FILTER_SYSTEM},
                {"role": "user", "content": f"[Context]\n{context}\n[Question]\n{question}\n[Answer]\n"}]
    return "uncertain" in live.chat(live.TEXT_MODEL, messages, 0.0, seed, 32, "answer").lower()


def candidate_questions(caption, query, turns, candidates, seed):
    """PlugIR's loop: try until the filter finds a question it cannot answer from context."""
    asked = {q.casefold() for q, _ in turns}
    questions, prior = [], []
    for slot in range(N_QUESTIONS):
        question = FALLBACK_QUESTION
        for attempt in range(TRIES):
            question = ask(caption, turns, candidates, questions + prior, seed + 10 * slot + attempt)
            if uncertain(query, question, seed + 10 * slot + attempt):
                break
            prior.append(question)
        else:
            question = FALLBACK_QUESTION  # All tries were answerable from context.
        if question.casefold() not in asked and question not in questions:
            questions.append(question)
    return questions or [FALLBACK_QUESTION]


class Conversation:
    """Runs one arm; `share` sets how much caption the arm's search uses to steer itself."""

    def __init__(self, retriever, vectors, texts, answer, share):
        self.retriever, self.vectors, self.texts, self.answer, self.share = retriever, vectors, texts, answer, share

    def scores(self, texts, caption):
        queries = self.retriever.embed_texts(texts)
        if self.share:
            queries = normalize((1 - self.share) * queries + self.share * self.retriever.embed_texts([caption]), dim=-1)
        return queries.to(self.retriever.device) @ self.retriever.images.T

    def select(self, caption, query, questions, round_number):
        if len(questions) == 1:
            return questions[0]
        size = int(RELATED_SIZE - (round_number - 1) * (RELATED_SIZE / 10))
        scores = self.scores([query, *[f"{query}, {q}" for q in questions]], caption)
        related = scores[0].argsort()[-size:-10]
        before = softmax(scores[0][related], dim=0)
        after = softmax(scores[1:][:, related], dim=1)
        return questions[int((before * (before.log() - after.log())).sum(1).argmin())]

    def run(self, caption, photo, seed):
        turns, queries = [], [caption]
        for round_number in range(1, ROUNDS + 1):
            query = queries[-1]
            base = self.scores([query], caption)[0]
            candidates = related_captions(base, self.retriever.images, self.vectors, self.texts, round_number, seed)
            found = candidate_questions(caption, query, turns, candidates, seed + 100 * round_number)
            question = self.select(caption, query, found, round_number)
            turns.append((question, self.answer(photo, query, question, seed)))
            queries.append(live.rewrite(caption, turns, query, seed))
        return turns, queries


def setup():
    root = Path(__file__).resolve().parent
    config = read_json(root / "experiment.json")
    paths = {name: (root / value).resolve() for name, value in config.items()}
    cache = load_cache(paths["cache"], paths["manifest"])
    pairs = matched_queries(read_json(paths["baseline_queries"]),
                            read_json(paths["supplied_queries"]), cache.paths)
    retriever = BlipRetriever(cache, device="cpu")
    order = list(range(len(pairs)))
    random.Random(SEED).shuffle(order)
    report = sorted(order[len(order) // 2:])
    random.Random(SEED).shuffle(report)  # The same order as live_experiment.py.
    return root, cache, pairs, retriever, report


def run_arm(arm, count):
    root, cache, pairs, retriever, report = setup()
    vectors = caption_vectors(retriever, cache.paths, root)
    store_captions = read_json(root / CAPTIONS)
    texts = [store_captions[name] for name in cache.paths]
    conversation = Conversation(retriever, vectors, texts, use_blip2(), PRIMARY_MIX if arm == "mix" else 0.0)
    store_path = root / STORE.format(arm=arm)
    store = read_json(store_path) if store_path.is_file() else {}
    started = time.perf_counter()
    for done, index in enumerate(report[:count], 1):
        if str(index) in store:
            continue
        caption, target = pairs[index][0]["dialog"][0], pairs[index][0]["img"]
        turns, queries = conversation.run(caption, fetch(target, root / IMAGE_DIR), SEED + index)
        store[str(index)] = {"target": target, "caption": caption, "turns": turns, "queries": queries}
        store_path.parent.mkdir(parents=True, exist_ok=True)
        store_path.write_text(json.dumps(store, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  {arm} {done}/{count} targets ({time.perf_counter() - started:.0f}s)", flush=True)


def report_arms(count):
    root, cache, pairs, retriever, report = setup()
    path_to_id = {p: i for i, p in enumerate(cache.paths)}
    stores = {arm: read_json(root / STORE.format(arm=arm)) for arm in ("plugir", "mix") if (root / STORE.format(arm=arm)).is_file()}
    targets = [i for i in report[:count] if all(str(i) in store for store in stores.values())]
    ids = torch.tensor([path_to_id[pairs[i][0]["img"]] for i in targets])
    print(f"Comparing {len(targets)} targets finished by: {', '.join(stores)}")

    def vectors(texts_per_target):
        return retriever.embed_texts([t for texts in texts_per_target for t in texts]).view(len(targets), ROUNDS + 1, -1)

    def ranks(queries):
        output = []
        for r in range(ROUNDS + 1):
            scores = normalize(queries[:, r], dim=-1) @ retriever.images.T
            output.append((scores > scores.gather(1, ids[:, None])).sum(1) + 1)
        return torch.stack(output)

    captions = vectors([[pairs[i][0]["dialog"][0]] * (ROUNDS + 1) for i in targets])
    mix = lambda queries, share: (1 - share) * queries + share * captions
    baseline = vectors([stores["plugir"][str(i)]["queries"] for i in targets])
    methods = {
        "live PlugIR copy (baseline)": ranks(baseline),
        f"same dialogues, {PRIMARY_MIX} caption in scoring": ranks(mix(baseline, PRIMARY_MIX)),
        f"same dialogues, {SECONDARY_MIX} caption in scoring": ranks(mix(baseline, SECONDARY_MIX)),
    }
    if "mix" in stores:
        methods[f"mix also steers the conversation, {PRIMARY_MIX}"] = ranks(mix(
            vectors([stores["mix"][str(i)]["queries"] for i in targets]), PRIMARY_MIX))
    saved = vectors([pairs[i][1]["dialog"][:ROUNDS + 1] for i in targets])
    methods["saved PlugIR (GPT-3.5, for reference)"] = ranks(saved)
    reference = methods["live PlugIR copy (baseline)"]
    rows = []
    print(f"{'Method':<50}{'R@10 r5':>9}{'H@10 r5':>9}{'R@10 r10':>10}{'H@10 r10':>10}{'BRI':>8}")
    for name, data in methods.items():
        s, changes = summary(data), compare(data, reference)
        print(f"{name:<50}{s['recall'][5]:>9.1f}{s['hits'][5]:>9.1f}{s['recall'][-1]:>10.1f}{s['hits'][-1]:>10.1f}{s['bri']:>8.3f}")
        print("    change vs baseline at round 10: "
              f"R@10 {changes[ROUNDS]['recall'][0]:+.1f} [{changes[ROUNDS]['recall'][1]:+.1f}, {changes[ROUNDS]['recall'][2]:+.1f}]  "
              f"H@10 {changes[ROUNDS]['hits'][0]:+.1f} [{changes[ROUNDS]['hits'][1]:+.1f}, {changes[ROUNDS]['hits'][2]:+.1f}]")
        rows += [{"method": name, "round": r, "recall@10": s["recall"][r], "hits@10": s["hits"][r],
                  "recall_change": changes[r]["recall"][0], "recall_low": changes[r]["recall"][1], "recall_high": changes[r]["recall"][2],
                  "hits_change": changes[r]["hits"][0], "hits_low": changes[r]["hits"][1], "hits_high": changes[r]["hits"][2]} for r in range(ROUNDS + 1)]
    destination = root / "runs" / "live_plugir" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination.mkdir(parents=True)
    with (destination / "per_round.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (destination / "runner_snapshot.py").write_bytes(Path(__file__).read_bytes())
    print(f"\nSaved results to: {destination}")


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("plugir", "mix", "report"):
        raise SystemExit(__doc__)
    if sys.argv[1] == "report":
        report_arms(int(sys.argv[2]))
    else:
        run_arm(sys.argv[1], int(sys.argv[2]))


if __name__ == "__main__":
    main()
