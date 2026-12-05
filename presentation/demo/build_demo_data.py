"""Data for the embedding demo: one saved conversation (target 215931), PlugIR rewrite vs fact fusion.

    PYTHONPATH=src .venv/bin/python presentation/demo/build_demo_data.py  ->  presentation/demo/demo_data.json
Query vectors are rebuilt exactly as fact_fusion.py does; the target ranks are checked against the saved CSV.
2D layout: PCA of the shown image vectors (an approximation; ranks and cosine scores are exact).
"""
import base64, csv, io, json
from pathlib import Path
import torch
from torch.nn.functional import normalize
from PIL import Image
from agentir.cache import load_cache, read_json
from agentir.retrieval import BlipRetriever

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
TARGET = "unlabeled2017/000000215931.jpg"
TOP = 30
conv = next(c for c in read_json(ROOT / "results/conversations/plugir_qwen_targets_151_250.json")["conversations"]
            if c["target"] == TARGET)
facts_store = read_json(ROOT / "results/fact_fusion/facts_qwen3_4b_instruct_2507.json")
cfg = {k: (ROOT / v).resolve() for k, v in read_json(ROOT / "experiment.json").items()}
cache = load_cache(cfg["cache"], cfg["manifest"])
ret = BlipRetriever(cache, device="cpu", threads=4, local_files_only=True)
pid = {p: i for i, p in enumerate(cache.paths)}
images = ret.images.cpu()
t = pid[TARGET]
cap_text = conv["caption"]
cap = ret.embed_texts([cap_text])[0]
states = conv["states"][:11]
rewrites = ret.embed_texts([s["query"] for s in states])

rounds, facts = [], []
for r, s in enumerate(states):
    fact = None
    if r and s.get("question"):
        fact = facts_store.get(json.dumps((cap_text, s["question"], s["answer"] or "")))
        if fact:
            facts.append(fact)
    fvec = ret.embed_texts([f"{cap_text}, {f}" for f in facts]) if facts else torch.empty(0, cap.shape[0])
    q = {"plugir": rewrites[r], "facts": normalize(torch.cat([cap[None], fvec]).mean(0), dim=-1)}
    entry = {"round": r, "question": s.get("question"), "answer": s.get("answer"), "new_fact": fact,
             "rewrite": s["query"], "fact_list": list(facts)}
    for m, v in q.items():
        sc = images @ v
        entry[m] = {"vec": v, "rank": int((sc > sc[t]).sum()) + 1, "cos_target": round(float(sc[t]), 4),
                    "top": sc.argsort(descending=True)[:TOP].tolist()}
    rounds.append(entry)

saved = {row["method"]: [int(row[f"round_{i}"]) for i in range(11)]
         for row in csv.DictReader(open(ROOT / "results/fact_fusion/ranks_confirm_151_250.csv")) if row["target"] == TARGET}
assert [e["plugir"]["rank"] for e in rounds] == saved["rewrite"], ([e["plugir"]["rank"] for e in rounds], saved["rewrite"])
assert [e["facts"]["rank"] for e in rounds] == saved["facts_only"], ([e["facts"]["rank"] for e in rounds], saved["facts_only"])

shown = sorted({t} | {i for e in rounds for m in ("plugir", "facts") for i in e[m]["top"]})
X = images[shown]
Q = torch.stack([e[m]["vec"] for e in rounds for m in ("plugir", "facts")])
mean = X.mean(0)
_, _, V = torch.pca_lowrank(X - mean, q=2, center=False)
P = (X - mean) @ V[:, :2]
QP = (Q - mean) @ V[:, :2]
lo, hi = torch.cat([P, QP]).min(0).values, torch.cat([P, QP]).max(0).values
scale = lambda p: ((p - lo) / (hi - lo)).tolist()

def thumb(path):
    with Image.open(ROOT / "data/gallery_photos" / path) as im:
        im = im.convert("RGB"); im.thumbnail((160, 160))
        b = io.BytesIO(); im.save(b, "JPEG", quality=72)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()

out = {"target": TARGET, "target_index": shown.index(t), "caption": cap_text,
       "images": [{"path": cache.paths[i], "xy": [round(v, 4) for v in scale(P[k])], "thumb": thumb(cache.paths[i]),
                   "cos_target": round(float(images[i] @ images[t]), 4)} for k, i in enumerate(shown)],
       "rounds": []}
for k, e in enumerate(rounds):
    item = {key: e[key] for key in ("round", "question", "answer", "new_fact", "rewrite", "fact_list")}
    for j, m in enumerate(("plugir", "facts")):
        item[m] = {"rank": e[m]["rank"], "cos_target": e[m]["cos_target"],
                   "xy": [round(v, 4) for v in scale(QP[2 * k + j])], "top10": [shown.index(i) for i in e[m]["top"][:10]]}
    out["rounds"].append(item)
(HERE / "demo_data.json").write_text(json.dumps(out))
print("images shown", len(shown), "| plugir ranks", [e["plugir"]["rank"] for e in rounds], "| facts ranks", [e["facts"]["rank"] for e in rounds])

# Vision-written example (one real round from the current run; pulled from the GPU VM into vision_round_raw.json).
vx = json.loads((HERE / "vision_round_raw.json").read_text())
vx["grid_thumbs"] = [thumb(p) for p in vx["grid"]]
vx["target_thumb"] = thumb(vx["target"])
out["vision"] = vx
(HERE / "demo_data.json").write_text(json.dumps(out))
print("vision example added:", vx["chosen"], vx["rank_before"], "->", vx["rank_after"])
