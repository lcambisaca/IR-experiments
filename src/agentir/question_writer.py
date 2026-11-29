"""Vision-written candidate questions (arm `probe_vlm_written`), after A2R's question-writing step.

Each round the agent's own vision model (Qwen2.5-VL-3B, the same weights that answer candidate questions;
a separate 7B writer did not fit in the VM's 31 GB of RAM next to the other models) sees PlugIR's own cluster representatives (up to 10 photos, one
per cluster, the photos behind PlugIR's "Fake Information" captions) as one 2x5 grid, together with the
user's caption, the conversation so far and a banned list of questions already asked. It writes
WRITTEN_QUESTIONS short questions about visible differences between the photos. They are added to
PlugIR's candidate list; the answer-entropy selector then chooses as before, and its fallback still picks
from PlugIR's own list. Only the candidate list changes.

The writer never sees the target image, its rank or the user's answers beyond the conversation text.
Ref.: Xie et al., Ask-to-Retrieve (ICMR 2026), Discriminative Question Generation.
"""
from pathlib import Path
import re
import time

import torch

from .cache import read_json

from .live_models import VLM_ID as WRITER_ID  # Shares the answering model's weights.
WRITER_MAX_PIXELS = 1280 * 28 * 28  # The 1120x448 grid fits without downscaling.
WRITTEN_QUESTIONS = 3
GRID_PHOTOS, TILE = 10, 224
WRITER_PROMPT = (
    "These {n} photos (numbered 0 to {last}) are candidates for a photo that a user is searching for. "
    "The user described it as: \"{caption}\".\n"
    "Conversation so far:\n{dialog}\n"
    "Do not ask these questions again or rephrase them:\n{banned}\n"
    "Write {k} short questions that the user could answer by looking at their photo, and whose answers "
    "differ between these candidate photos. Ask about visible attributes such as colour, number, type, "
    "position, clothing or background. No yes/no questions, no questions about opinions or meaning, and "
    "do not mention the candidate photos or their numbers. Reply with one question per line and nothing else.")


def grid_photos(record, n=GRID_PHOTOS):
    """PlugIR's representatives: the first photo of each cluster in its own order, filled to n from the pool."""
    order, labels, pool = record["order"], record["labels"], record["pool"]
    picked = [next(p for p in order if labels[p] == c) for c in range(10) if c in set(labels)]
    picked += [p for p in order if p not in picked]
    return [pool[p] for p in picked[:n]]


def make_grid(paths, cols=5, tile=TILE):
    """One canvas: photos resized to tile x tile, left to right, top to bottom."""
    from PIL import Image
    rows = -(-len(paths) // cols)
    canvas = Image.new("RGB", (cols * tile, rows * tile), "white")
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            canvas.paste(image.convert("RGB").resize((tile, tile)), ((i % cols) * tile, (i // cols) * tile))
    return canvas


# The user never sees the candidate photos, and yes/no questions carry little information (the 3B pilot
# wrote both despite the prompt), so such questions are dropped.
MENTIONS_PHOTOS = re.compile(r"\b(?:photos?|pictures?|images?|candidates?)\b", re.I)
YES_NO = re.compile(r"^(?:is|are|was|were|does|do|did|can|could|has|have|had|will|would|should)\b", re.I)


STOP = set("a an the is are was were what which who whose where when how many much of in on at to and or "
            "this that there it its do does color colour kind type".split())
NEAR_REPEAT = 0.6  # Content-word overlap (Jaccard) at which a question counts as a rephrasing.


def content_words(question):
    return {w for w in re.findall(r"[a-z']+", question.lower().replace("'s", "")) if w not in STOP}


def near_repeat(question, others):
    words = content_words(question)
    return any(words and (o := content_words(other)) and len(words & o) / len(words | o) >= NEAR_REPEAT
               for other in others)


def parse_questions(text, banned=(), k=WRITTEN_QUESTIONS):
    """Clean lines into questions: strip numbering/bullets, keep the first sentence ending in '?', no repeats,
    nothing about the candidate photos, no yes/no questions and no rephrasing of a banned question."""
    seen, out = {q.strip().lower() for q in banned}, []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)]|q\d*[:.)])\s*", "", line, flags=re.I).strip().strip('"')
        if "?" not in line or len(line) < 8:
            continue
        question = line.split("?")[0].strip() + "?"
        if MENTIONS_PHOTOS.search(question) or YES_NO.match(question) or near_repeat(question, banned):
            continue
        if question.lower() not in seen:
            seen.add(question.lower())
            out.append(question)
    return out[:k]


class VisionWriter:
    """Writes questions from one grid image with the VisionAnswerer's own model (no second copy of the
    weights); only the processor is separate, so the grid gets a larger pixel budget. Greedy, cached per
    (grid photos, prompt)."""

    def __init__(self, folder, answerer):
        self.folder, self.answerer = Path(folder), answerer
        self.processor = self.revision = None

    @property
    def device(self):
        return self.answerer.device

    @property
    def model(self):
        return self.answerer.model

    def _activate(self):
        self.answerer._activate()
        if self.processor is None:
            from huggingface_hub import snapshot_download
            from transformers import AutoProcessor
            local = snapshot_download(WRITER_ID, local_files_only=self.answerer.offline)
            self.revision = Path(local).name
            self.processor = AutoProcessor.from_pretrained(local, max_pixels=WRITER_MAX_PIXELS)

    def park(self):
        self.answerer.park()

    def write(self, paths, prompt):
        """Raw reply for one grid of photos and one prompt; returns (text, reused)."""
        from .live import save_json, signature
        key = signature({"photos": [Path(p).name for p in paths], "prompt": prompt, "model": WRITER_ID})
        cached = self.folder / (key + ".json")
        if cached.is_file():
            return read_json(cached)["reply"], True
        self._activate()
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[make_grid(paths)], return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=120, do_sample=False)
        reply = self.processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        save_json(cached, {"photos": [Path(p).name for p in paths], "prompt": prompt, "model": WRITER_ID,
                           "revision": self.revision, "reply": reply})
        return reply, False


def make_writer(model, *, questioner, resolve_image, search_space, cluster_record, caption, dialogue, asked):
    """writer(round, questions) for retrieval_selector.make_selector.

    dialogue() -> the conversation text so far (caption, then "question answer" turns); asked() -> questions
    already asked. Both are the real conversation, which the user has seen; nothing about the target.
    """
    def writer(round, questions):
        if cluster_record.get("round") != round:
            raise RuntimeError("Cluster representatives are not from this round.")
        started = time.perf_counter()
        photos = grid_photos(cluster_record)
        banned = asked()
        prompt = WRITER_PROMPT.format(n=len(photos), last=len(photos) - 1, caption=caption, k=WRITTEN_QUESTIONS,
                                      dialog="\n".join(dialogue()[1:]) or "(none yet)",
                                      banned="\n".join(banned) or "(none yet)")
        questioner.park()  # Free GPU memory for the writer.
        try:
            reply, reused = model.write([resolve_image(search_space[i]) for i in photos], prompt)
        finally:
            model.park()
        written = parse_questions(reply, banned=banned + list(questions))
        return written, {"photos": [search_space[i] for i in photos], "reply": reply, "questions": written,
                         "reused": reused, "seconds": time.perf_counter() - started}

    return writer
