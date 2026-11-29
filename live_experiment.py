"""Live conversations: does keeping the caption in the query still help without saved dialogues?

Open this file in VS Code, check the settings below, then click Run.
Each target starts from its caption only. For ten rounds, a local LLM asks a question without
seeing the target, a vision model answers while looking at the target, and the LLM rewrites
the conversation into one search query. Prompts follow PlugIR's generate_dialog.py (MIT).

Decided before any live result was seen: caption share 0.3 is the primary setting and 0.5 the
secondary. Both are scored on the same live dialogues as the rewrite alone, so the comparison
is paired, but the dialogues themselves never used the mix.

This is a pilot, not a PlugIR replica. Differences from PlugIR's full method:
    - question writer and rewriter are Qwen3 4B, not gpt-3.5-turbo
    - the answerer is Qwen2.5-VL 3B, because BLIP-2 needs 16 GB of disk
    - no candidate captions (PlugIR's file is not public), so questions do not read the results;
      the ranking still picks among candidate questions through PlugIR's KL selection
    - repeated questions are dropped, since the small model repeats itself
    - the answerer sees only the question, not the query, because this model repeated the query
    - replies are forced into JSON, because the small model otherwise wrote out its reasoning

Requires Ollama running with both models pulled. Dialogues are saved after every target, so an
interrupted run continues where it stopped.
"""
import base64
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import random
import statistics
import time
import urllib.request

import torch
from torch.nn.functional import normalize, softmax

from agentir.cache import load_cache, read_json
from agentir.evaluation import matched_queries
from agentir.retrieval import BlipRetriever
from ranking_experiments import compare, summary
from rerank_experiment import fetch


# SETTINGS
SEED = 42
N_TARGETS = 100          # From the report half used by ranking_experiments.py; raising it keeps earlier targets.
ROUNDS = 10
N_QUESTIONS = 5          # Candidate questions per round (PlugIR's q_n).
RELATED_SIZE = 500       # Images compared by KL selection in round 1; shrinks each round.
PRIMARY_MIX, SECONDARY_MIX = 0.3, 0.5
TEXT_MODEL = "qwen3:4b"
VISION_MODEL = "qwen2.5vl:3b"
DEVICE = "cpu"           # Search only; Ollama uses the GPU.
OLLAMA_URL = "http://localhost:11434/api/chat"
IMAGE_DIR = "data/live/photos"  # Not shared: rerank_experiment.py deletes its photos as it goes.
STORE = "data/live/qwen3_4b_qwen25vl_3b_no_candidates.json"

QUESTION_SYSTEM = (
    "You are a proficient question generator tasked with aiding in the retrieval of a target image. "
    "Your role is to generate questions about the target image of the description via leveraging two "
    "key information sources:\n\n[Description]: This is a concise explanation of the target image.\n"
    "[Dialogue]: Comprising question and answer pairs that seek additional details about the target "
    "image.\nYour generated question about the description must be clear, succinct, and concise, while "
    "differing from prior questions in the [Dialogue]."
)
QUESTION_EXAMPLE = (
    "[Description]\na man is doing a trick on a skateboard\n\n[Dialogue]\n"
    "Question: What type of trick is the man performing on the skateboard?\nAnswer: a jump\n"
    "Question: What is the location of the jump trick being performed?\nAnswer: a skate park\nQuestion: "
)
QUESTION_ANSWER = "what is the outfit of the man performing the jump trick at a skate park?"
REWRITE_SYSTEM = (
    "Your role is to reconstruct the [Caption] with the additional information given by following "
    "[Dialogue]. The reconstructed [New Caption] should be concise and in appropriate form to retrieve "
    "a target image from a pool of candidate images"
)
REWRITE_EXAMPLE = (
    "[Caption]: a woman sits on a bench holding a guitar in her lap [Dialogue]: is this in a park? yes, "
    "i believe it is, are there others around? no, she is alone, does she have a collection bucket? no, "
    "is her hair long? yes, pretty long, is she wearing a dress? i don't think so, hard to tell, does "
    "she have shoes on? yes, flip flops, is there grass nearby? yes, everywhere, is it a sunny day? yes, "
    "are there trees? in the background there are trees, is the guitar new? i don't think so  [New Caption]: "
)
REWRITE_ANSWER = (
    "a woman with pretty long hair sits alone on a grassy bench in a park on a sunny day, holding a "
    "guitar in her lap without a collection bucket, wearing flip flops, with trees in the background, "
    "with a slightly worn guitar"
)
PARAPHRASE_SYSTEM = (
    "Your role is to paraphrase the given text into a fluent and natural text while preserving the "
    "information in the given text. Do not add your internal knowledge while paraphrasing."
)


def chat(model, messages, temperature, seed, max_tokens, field=None):
    """One Ollama request; failures raise so a target is never half-saved.
    With `field`, the reply must be JSON holding that one string, which stops the
    small model from writing its reasoning into the answer.
    """
    body = {"model": model, "stream": False, "keep_alive": "30m", "messages": messages,
            "options": {"temperature": temperature, "seed": seed, "num_predict": max_tokens}}
    if field:
        body["think"] = False
        body["format"] = {"type": "object", "required": [field], "properties": {field: {"type": "string"}}}
    request = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        content = json.load(response)["message"]["content"].strip()
    return json.loads(content)[field].strip() if field else content


def ask_questions(caption, turns, seed):
    """Candidate questions, without repeats of each other or of earlier rounds."""
    dialogue = "".join(f"Question: {q}\nAnswer: {a}\n" for q, a in turns)
    prompt = f"\n[Description]\n{caption}\n\n[Dialogue]\n{dialogue}Question: "
    messages = [{"role": "system", "content": QUESTION_SYSTEM},
                {"role": "user", "content": QUESTION_EXAMPLE},
                {"role": "assistant", "content": json.dumps({"question": QUESTION_ANSWER})},
                {"role": "user", "content": prompt}]
    asked, found = {q.casefold() for q, _ in turns}, []
    for i in range(N_QUESTIONS):
        text = chat(TEXT_MODEL, messages, 0.5, seed + i, 64, "question").split("?")[0].strip()
        question = text.splitlines()[0].strip() + "?" if text else ""
        if question and question.casefold() not in asked:
            asked.add(question.casefold())
            found.append(question)
    return found


def select_question(retriever, query, questions, round_number):
    """PlugIR's KL selection: the question that least disturbs the current score distribution."""
    if len(questions) == 1:
        return questions[0]
    size = int(RELATED_SIZE - (round_number - 1) * (RELATED_SIZE / 10))
    scores = retriever.scores([query, *[f"{query}, {q}" for q in questions]])
    related = scores[0].argsort()[-size:-10]
    before = softmax(scores[0][related], dim=0)
    after = softmax(scores[1:][:, related], dim=1)
    distances = (before * (before.log() - after.log())).sum(1)
    return questions[int(distances.argmin())]


def answer(photo, question, seed):
    """PlugIR also passes the query here; this model then repeats it instead of answering."""
    prompt = f"Look at the photo. {question} Answer in a few words."
    image = base64.b64encode(photo.read_bytes()).decode()
    return chat(VISION_MODEL, [{"role": "user", "content": prompt, "images": [image]}], 0.0, seed, 32).splitlines()[0].strip()


def rewrite(caption, turns, previous, seed):
    dialogue = ", ".join(f"{q} {a}" for q, a in turns)
    messages = [{"role": "system", "content": REWRITE_SYSTEM},
                {"role": "user", "content": REWRITE_EXAMPLE},
                {"role": "assistant", "content": json.dumps({"caption": REWRITE_ANSWER})},
                {"role": "user", "content": f"[Caption]: {caption} [Dialogue]: {dialogue}  [New Caption]: "}]
    text = chat(TEXT_MODEL, messages, 0.0, seed, 256, "caption")
    if text == previous:  # As in PlugIR: an unchanged query is paraphrased once.
        text = chat(TEXT_MODEL, [{"role": "system", "content": PARAPHRASE_SYSTEM},
                                 {"role": "user", "content": f"Text: {text}\nParaphrased: "}], 0.7, seed, 256, "caption")
    return text


def converse(retriever, caption, photo, seed):
    """One full live conversation; returns the turns and the search query after each round."""
    turns, queries = [], [caption]
    for round_number in range(1, ROUNDS + 1):
        questions = ask_questions(caption, turns, seed + 100 * round_number)
        if not questions:  # Every candidate repeated an earlier question.
            questions = ["what else can be seen in the image?"]
        question = select_question(retriever, queries[-1], questions, round_number)
        turns.append((question, answer(photo, question, seed)))
        queries.append(rewrite(caption, turns, queries[-1], seed))
    return turns, queries


def main():
    root = Path(__file__).resolve().parent
    config = read_json(root / "experiment.json")
    paths = {name: (root / value).resolve() for name, value in config.items()}
    cache = load_cache(paths["cache"], paths["manifest"])
    pairs = matched_queries(read_json(paths["baseline_queries"]),
                            read_json(paths["supplied_queries"]), cache.paths)
    retriever = BlipRetriever(cache, device=DEVICE)
    path_to_id = {p: i for i, p in enumerate(cache.paths)}

    # Same report half as ranking_experiments.py.
    order = list(range(len(pairs)))
    random.Random(SEED).shuffle(order)
    report = sorted(order[len(order) // 2:])
    random.Random(SEED).shuffle(report)  # Raising N_TARGETS later keeps the earlier targets.
    targets = report[:N_TARGETS]

    store_path = root / STORE
    store = read_json(store_path) if store_path.is_file() else {}
    started = time.perf_counter()
    for done, index in enumerate(targets, 1):
        if str(index) not in store:
            caption, target = pairs[index][0]["dialog"][0], pairs[index][0]["img"]
            photo = fetch(target, root / IMAGE_DIR)
            turns, queries = converse(retriever, caption, photo, SEED + index)
            store[str(index)] = {"target": target, "caption": caption, "turns": turns, "queries": queries}
            store_path.parent.mkdir(parents=True, exist_ok=True)
            store_path.write_text(json.dumps(store, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"  {done}/{len(targets)} targets ({time.perf_counter() - started:.0f}s)", flush=True)

    rows = [store[str(i)] for i in targets]
    target_ids = torch.tensor([path_to_id[r["target"]] for r in rows])

    def vectors(texts_per_target):
        flat = [text for texts in texts_per_target for text in texts]
        return retriever.embed_texts(flat).view(len(texts_per_target), ROUNDS + 1, -1)

    def ranks(queries):
        output = []
        for r in range(ROUNDS + 1):
            scores = normalize(queries[:, r], dim=-1) @ retriever.images.T
            chosen = scores.gather(1, target_ids[:, None])
            output.append((scores > chosen).sum(1) + 1)
        return torch.stack(output)

    live = vectors([r["queries"] for r in rows])
    caption = live[:, :1]
    raw = vectors([[", ".join([r["caption"], *[f"{q} {a}" for q, a in r["turns"][:n]]]) for n in range(ROUNDS + 1)] for r in rows])
    saved = vectors([pairs[i][1]["dialog"][:ROUNDS + 1] for i in targets])
    mix = lambda queries, share: (1 - share) * queries + share * caption
    methods = {
        "caption only": ranks(caption.expand(-1, ROUNDS + 1, -1)),
        "live raw dialogue": ranks(raw),
        "live rewrite": ranks(live),
        f"live rewrite + {PRIMARY_MIX} caption (primary)": ranks(mix(live, PRIMARY_MIX)),
        f"live rewrite + {SECONDARY_MIX} caption (secondary)": ranks(mix(live, SECONDARY_MIX)),
        "saved PlugIR": ranks(saved),
        f"saved PlugIR + {PRIMARY_MIX} caption": ranks(mix(saved, PRIMARY_MIX)),
    }

    copies = statistics.mean(q == r["caption"] for r in rows for q in r["queries"][1:])
    repeats = statistics.mean(len({q.casefold() for q, _ in r["turns"]}) / ROUNDS for r in rows)
    print(f"\nLive pilot on {len(rows)} targets. {100 * copies:.1f}% of rewrites equal the caption; "
          f"{100 * repeats:.1f}% of questions are unique within a conversation.")
    print(f"{'Method':<42}{'R@10 r5':>9}{'H@10 r5':>9}{'R@10 r10':>10}{'H@10 r10':>10}{'BRI':>8}")
    table, per_round = [], []
    reference = methods["live rewrite"]
    for name, data in methods.items():
        s = summary(data)
        base = methods["saved PlugIR"] if name.startswith("saved") else reference
        changes = compare(data, base)
        print(f"{name:<42}{s['recall'][5]:>9.1f}{s['hits'][5]:>9.1f}{s['recall'][-1]:>10.1f}{s['hits'][-1]:>10.1f}{s['bri']:>8.3f}")
        if "caption" in name and name != "caption only":
            for label, metric in [("R@10", "recall"), ("H@10", "hits")]:
                print("    " + label + " change " + "   ".join(
                    f"r{r}: {changes[r][metric][0]:+.1f} [{changes[r][metric][1]:+.1f}, {changes[r][metric][2]:+.1f}]" for r in (5, ROUNDS)))
        table.append({"method": name, "recall@10_r10": s["recall"][-1], "hits@10_r10": s["hits"][-1], "bri": s["bri"],
                      "recall_change_r10": changes[ROUNDS]["recall"], "hits_change_r10": changes[ROUNDS]["hits"]})
        per_round += [{"method": name, "round": r, "recall@10": s["recall"][r], "hits@10": s["hits"][r]} for r in range(ROUNDS + 1)]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = root / "runs" / "live" / stamp
    destination.mkdir(parents=True)
    settings = {"seed": SEED, "targets": targets, "text_model": TEXT_MODEL, "vision_model": VISION_MODEL,
                "n_questions": N_QUESTIONS, "primary_mix": PRIMARY_MIX, "secondary_mix": SECONDARY_MIX, "store": STORE,
                "copies_of_caption": copies, "unique_question_share": repeats}
    (destination / "report.json").write_text(json.dumps({"settings": settings, "summary": table}, indent=2), encoding="utf-8")
    with (destination / "per_round.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_round[0]))
        writer.writeheader()
        writer.writerows(per_round)
    (destination / "runner_snapshot.py").write_bytes(Path(__file__).read_bytes())
    print(f"\nSaved results to: {destination}")


if __name__ == "__main__":
    main()
