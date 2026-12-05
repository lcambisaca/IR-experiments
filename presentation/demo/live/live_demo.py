"""Live in-class demo: the audience is the user, the laptop runs a PlugIR-style loop over all 50,000 photos.

    cd IR-experiments && HF_HUB_OFFLINE=1 .venv/bin/python presentation/demo/live/live_demo.py      # then open http://localhost:8765

What runs live, on the laptop (Apple MPS or CPU), no internet:
  * BLIP blip-itm-large-coco text encoder against the team's cached 50k image vectors (same retriever as the paper runs);
  * Qwen3-4B-Instruct-2507 as questioner, "Uncertain" filter and rewriter, with PlugIR's prompts (Lee et al. 2024,
    Tables 18-20), candidate captions from the top results (k-means over image vectors, lowest-entropy member per
    cluster), and PlugIR's KL rule to pick one question;
  * the audience answers; the presenter types the answer.
Replay mode steps through the saved live run (PlugIR + Qwen, Qwen2.5-VL-3B user) for the same target, and needs
only BLIP. This is a simplified re-implementation for demonstration; reported numbers come from the full pipeline.
"""
import glob
import io
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import torch
from torch.nn.functional import normalize
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from agentir.cache import load_cache, read_json  # noqa: E402
from agentir.live import load_candidate_captions  # noqa: E402
from agentir.retrieval import BlipRetriever  # noqa: E402

PORT = int(os.environ.get("DEMO_PORT", "8765"))
GALLERY = ROOT / "data/gallery_photos"
CONVERSATIONS = ROOT / "results/conversations/plugir_qwen_qwenuser_targets_151_250.json"
PRESETS = ["unlabeled2017/000000485718.jpg", "unlabeled2017/000000295004.jpg"]
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
LOCK = threading.Lock()

print("Loading BLIP and the 50k image vectors ...", flush=True)
cfg = {k: ROOT / v for k, v in read_json(ROOT / "experiment.json").items()}
cache = load_cache(cfg["cache"], cfg["manifest"])
blip = BlipRetriever(cache, device="cpu", threads=8, local_files_only=True)
IMAGES = blip.images.float().cpu()
PATHS = list(cache.paths)
PID = {p: i for i, p in enumerate(PATHS)}
CAPTIONS = load_candidate_captions(ROOT / "assets/protocol/visdial_captions.json", PATHS)
SAVED = {c["target"]: c for c in read_json(CONVERSATIONS)["conversations"]}

QWEN = {}


def qwen():
    """Load Qwen3-4B once (about 13 s on an M4), on first use."""
    if "model" not in QWEN:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        snap = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/*"))[0]
        print("Loading Qwen3-4B on", DEVICE, "...", flush=True)
        QWEN["tok"] = AutoTokenizer.from_pretrained(snap, local_files_only=True)
        dtype = torch.bfloat16 if DEVICE == "mps" else torch.float32
        QWEN["model"] = AutoModelForCausalLM.from_pretrained(snap, local_files_only=True, torch_dtype=dtype).to(DEVICE).eval()
    return QWEN["tok"], QWEN["model"]


def chat(system, user, max_new_tokens=64, sample=False):
    tok, model = qwen()
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    x = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(DEVICE)
    with torch.inference_mode():
        y = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=max_new_tokens, do_sample=sample,
                           temperature=0.7 if sample else None, top_p=0.9 if sample else None,
                           pad_token_id=tok.eos_token_id)
    return tok.decode(y[0, x.shape[1]:], skip_special_tokens=True).strip()


QUESTIONER = ("You are a proficient question generator tasked with aiding in the retrieval of a target image. "
              "Your role is to generate questions about the target image of the description via leveraging three key "
              "information sources: [Retrieval Candidates]: captions of images which are the candidates of the retrieval "
              "task for the target image described in [Description]. [Description]: a concise explanation of the target "
              "image. [Dialogue]: question and answer pairs that seek additional details about the target image. Craft "
              "questions that narrow down the options for the attributes of the target image by drawing information from "
              "the retrieval candidates. Each question must be clear, succinct and concise, ask only about objects common "
              "to the description and the candidates, and must not be answerable from the description and dialogue alone.")
FILTER = ("Answer the question only according to the given context. If you cannot determine the answer or there are no "
          "objects that are asked by the question in the context, answer \"Uncertain\".")
REWRITER = ("Your role is to reconstruct the [Caption] with the additional information given by following [Dialogue]. "
            "The reconstructed [New Caption] should be concise and in appropriate form to retrieve a target image from a "
            "pool of candidate images. Reply with the new caption only.")

STATE = {}


def embed(texts):
    return normalize(blip.embed_texts(list(texts)).float().cpu(), dim=-1)


def scores_for(text):
    return (embed([text]) @ IMAGES.T)[0]


def rank_of(scores, target):
    return int((scores > scores[PID[target]]).sum()) + 1


def view(scores):
    top = scores.argsort(descending=True)[:10].tolist()
    return [PATHS[i] for i in top]


def candidate_captions(scores, rnd, k=10, seed=0):
    """PlugIR's retrieval-context step: top-n results, k-means (cosine) on image vectors, lowest-entropy member."""
    n = max(500 - 50 * rnd, 50)
    idx = scores.argsort(descending=True)[:n]
    X = IMAGES[idx]
    g = torch.Generator().manual_seed(seed)
    C = X[torch.randperm(n, generator=g)[:k]].clone()
    for _ in range(20):
        a = (X @ C.T).argmax(1)
        for j in range(k):
            m = a == j
            if m.any():
                C[j] = normalize(X[m].mean(0), dim=-1)
    a = (X @ C.T).argmax(1)
    p = torch.softmax((X @ X.T) / 0.05, dim=1)
    H = -(p * p.clamp_min(1e-12).log()).sum(1)
    out = []
    for j in range(k):
        m = (a == j).nonzero().flatten()
        if len(m):
            cap = CAPTIONS[PATHS[idx[m[H[m].argmin()]].item()]]
            out.append(cap[0] if isinstance(cap, list) else cap)
    return out, idx


def kl_scores(query, questions, cand_idx):
    """PlugIR's selection: lowest KL(p_query || p_query+question) over candidates outside the current top 10."""
    R = IMAGES[cand_idx[10:]]
    q = embed([query] + [f"{query} {x}" for x in questions])
    logits = (q @ R.T) / 0.05
    p = torch.log_softmax(logits, dim=1)
    base = p[0]
    return [float((base.exp() * (base - p[i + 1])).sum()) for i in range(len(questions))]


def history_text():
    return " ".join(f"Question: {d['q']} Answer: {d['a']}" for d in STATE["dialogue"]) or "(none)"


def start(target, mode):
    caption = SAVED[target]["caption"]
    s = scores_for(caption)
    STATE.clear()
    STATE.update(target=target, caption=caption, query=caption, dialogue=[], mode=mode, step=0,
                 history=[{"round": 0, "rank": rank_of(s, target)}])
    return {"target": target, "caption": caption, "rank": STATE["history"][0]["rank"], "top10": view(s),
            "history": STATE["history"], "mode": mode}


def ask():
    if STATE["mode"] == "replay":
        st = SAVED[STATE["target"]]["states"][STATE["step"] + 1]
        STATE["pending"] = st
        return {"question": st["question"], "candidates": [], "context": [], "seconds": 0,
                "replay_answer": st["answer"]}
    t0 = time.time()
    rnd = len(STATE["dialogue"])
    s = scores_for(STATE["query"])
    context, cand_idx = candidate_captions(s, rnd)
    asked = {d["q"].lower() for d in STATE["dialogue"]}
    user = ("[Retrieval Candidates] " + " ".join(f"{i}. {c}" for i, c in enumerate(context)) +
            f" [Description] {STATE['caption']} [Dialogue] {history_text()}\n"
            "Write 3 different questions, one per line, with no numbering and no explanation.")
    raw = chat(QUESTIONER, user, max_new_tokens=70, sample=True)
    questions = []
    for line in raw.splitlines():
        line = line.strip().lstrip("-•*0123456789. ").strip()
        if line.endswith("?") and line.lower() not in asked and line not in questions:
            questions.append(line)
    questions = questions[:3] or [raw.splitlines()[0]]
    context_text = STATE["query"] + (". " + history_text() if STATE["dialogue"] else "")
    verdicts = [chat(FILTER, f"[Context] {context_text} [Question] {q} [Answer]", max_new_tokens=6) for q in questions]
    kept = [i for i, v in enumerate(verdicts) if "uncertain" in v.lower()] or list(range(len(questions)))
    kls = kl_scores(STATE["query"], questions, cand_idx)
    best = min(kept, key=lambda i: kls[i])
    STATE["pending"] = {"question": questions[best]}
    cands = [{"q": q, "filter": verdicts[i], "kept": i in kept, "kl": round(kls[i], 4), "chosen": i == best}
             for i, q in enumerate(questions)]
    return {"question": questions[best], "candidates": cands, "context": context, "seconds": round(time.time() - t0, 1)}


def answer(text):
    q = STATE["pending"]["question"]
    if STATE["mode"] == "replay":
        st = STATE["pending"]
        text, new_query = st["answer"], st["query"]
        STATE["step"] += 1
    else:
        STATE["dialogue"].append({"q": q, "a": text})
        dialogue = ", ".join(f"{d['q']} {d['a']}" for d in STATE["dialogue"])
        new_query = chat(REWRITER, f"[Caption]: {STATE['caption']} [Dialogue]: {dialogue} [New Caption]:",
                         max_new_tokens=60).splitlines()[0].strip().strip('"')
    if STATE["mode"] == "replay":
        STATE["dialogue"].append({"q": q, "a": text})
    STATE["query"] = new_query
    s = scores_for(new_query)
    r = rank_of(s, STATE["target"])
    STATE["history"].append({"round": len(STATE["dialogue"]), "rank": r})
    return {"question": q, "answer": text, "rewrite": new_query, "rank": r, "top10": view(s), "history": STATE["history"]}


THUMBS = {}


def thumb(path, size):
    key = (path, size)
    if key not in THUMBS:
        full = (GALLERY / path).resolve()
        if GALLERY.resolve() not in full.parents:
            raise FileNotFoundError(path)
        im = Image.open(full).convert("RGB")
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        THUMBS[key] = buf.getvalue()
    return THUMBS[key]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            return self.send(200, (Path(__file__).parent / "live_demo.html").read_bytes(), "text/html; charset=utf-8")
        if u.path == "/img":
            q = parse_qs(u.query)
            try:
                return self.send(200, thumb(q["p"][0], int(q.get("s", ["300"])[0])), "image/jpeg")
            except (FileNotFoundError, KeyError, ValueError):
                return self.send(404, {"error": "no image"})
        if u.path == "/api/presets":
            return self.send(200, [{"target": t, "caption": SAVED[t]["caption"],
                                    "saved_ranks": [s["target_rank"] for s in SAVED[t]["states"]]} for t in PRESETS])
        self.send(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            with LOCK:
                if self.path == "/api/start":
                    return self.send(200, start(body["target"], body.get("mode", "live")))
                if self.path == "/api/ask":
                    return self.send(200, ask())
                if self.path == "/api/answer":
                    return self.send(200, answer(body.get("answer", "").strip()))
                if self.path == "/api/warm":
                    qwen()
                    return self.send(200, {"ok": True})
        except Exception as error:  # Shown on screen so the presenter can switch to replay.
            return self.send(500, {"error": f"{type(error).__name__}: {error}"})
        self.send(404, {"error": "not found"})


if __name__ == "__main__":
    print(f"Ready: http://localhost:{PORT}  (device {DEVICE})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
