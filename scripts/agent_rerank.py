"""Comparison re-ranking agent, sanity check: can a vision model that sees the candidates side by side
pick the target from its look-alikes better than the per-photo judge (scripts/vlm_judge.py)?

Matan suggested an agent for re-ranking. The judge on main looks at one photo at a time and accepts
about 45% of look-alikes (AUC 0.70, QWEN_USER_BASELINE.md). Telling look-alikes apart needs
comparison, so the agent sees the target and its 5 closest look-alikes together, as one numbered grid.

Same trials as the judge's sanity set (results/vlm_rerank/sanity_3b.jsonl): 100 targets (151-250),
rounds 0, 5 and 10, the dialogue so far (vlm_judge.dialogue_text: caption + Q&A, never PlugIR's
rewrite), and the target's 5 near misses (BLIP's top non-targets). Photos are shuffled with a fixed
seed, so the target's grid position is random and recorded.

Prompts (PROMPTS):
    compare         the agent: one short line per photo on what matches or contradicts, then rank all 6.
    compare_direct  ablation: the same grid, answer the number only (read from token probabilities).
    per_photo       ablation: your yes-probability judge on each photo alone (no comparison).

FIXED BEFORE ANY RUN. Metric: top-1 accuracy, the share of trials where the target is ranked first
of the 6 (chance 16.7%); a failed answer counts as a miss. Primary test: `compare` with qwen2.5vl:3b
(the judge's model size) against the judge's P(accept) order on the same 300 trials. The agent wins
if the paired bootstrap 95% CI of the difference is above zero. Everything else is secondary.

    python scripts/agent_rerank.py build                                     # CPU: runs/agent_rerank/trials.json
    python scripts/agent_rerank.py run --model qwen2.5vl:3b --prompt compare # GPU + Ollama (Kaggle notebook)
    python scripts/agent_rerank.py score                                     # CPU: every saved run vs baselines

`run` needs only the standard library, Pillow, an Ollama server, this script, trials.json and
vision_rerank_experiment.py (photo download, yes-probability judge). Answers are saved as they come
in and reused, so an interrupted run resumes.
"""
import argparse
from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import vision_rerank_experiment as v  # noqa: E402  (fetch_image, ask_vlm, SetupError, ServerDown)

SANITY = ROOT / "results" / "vlm_rerank" / "sanity_3b.jsonl"
CONVERSATIONS = ROOT / "results" / "conversations" / "plugir_qwen_targets_151_250.json"
OUT = ROOT / "runs" / "agent_rerank"
SEED = 42
N_LOOKALIKES = 5
TILE = 336              # Pixels per grid cell; the grid is 3 x 2 cells (1008 x 672).
COLUMNS = 3
MAX_TOKENS = 400        # Cap on the agent's per-photo lines plus its RANKING line (~150 tokens needed).
MAX_ATTEMPTS = 3
RETRY_TEMPERATURE = 0.7     # Attempt 1 is greedy; retries sample, or they would repeat the same bad answer.
RESCUE_TOKENS = 40          # The follow-up turn that asks only for the RANKING line.
MAX_FAILURES_IN_A_ROW = 9   # Stop the run instead of recording misses when the server is failing. Nine:
                            # a target the model cannot answer fails in all 3 rounds, so 3 such targets.
REQUEST_TIMEOUT = 300
RESAMPLES = 5000

SYSTEM = ("You help someone find one exact photo in a large collection. They described it in a "
          "conversation. You see candidate photos in one grid image; each photo has a large number "
          "in its top-left corner. At most one of them is the photo they mean; the others are look-alikes.")
PROMPTS = {
    "compare": {
        "kind": "compare",
        # Plain text, no JSON schema: Ollama's schema grammar crashed on these answers
        # ("Unexpected empty grammar stack", Kaggle 2026-11-26).
        # One short line per photo, then the ranking. The first version asked for an open-ended list of
        # stated details first; the 3B model repeated phrases there until the token cap and never wrote
        # the ranking (Kaggle smoke test 2026-11-27, 3 of 3 trials, before any run was scored).
        "instruction": ("Compare each photo with the conversation. Write exactly {n} short lines, one per "
                        "photo, in number order, like this:\n"
                        "Photo 1: <at most 12 words on what matches or contradicts the conversation>\n"
                        "Then write one last line like this:\n"
                        "RANKING: <all {n} photo numbers separated by commas, best match first>"),
        "rescue": ("Now write only the last line: RANKING: followed by all {n} photo numbers "
                   "separated by commas, best match first."),
    },
    "compare_direct": {
        "kind": "direct",
        "instruction": "Which photo is the one they mean? Answer with its number only.",
    },
    "per_photo": {"kind": "per_photo"},  # vision_rerank_experiment's yes_prob prompt, one photo at a time.
}


# ----------------------------------------------------------------------------- build (CPU)

def build_trials(sanity_path=SANITY, conversations_path=CONVERSATIONS):
    """One trial per (target, round) of the judge's sanity set: dialogue, target + 5 look-alikes in a
    seeded random order, and the judge's P(accept) and BLIP rank for each photo (the baselines)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from vlm_judge import dialogue_text
    conversations = {c["target"]: c for c in json.loads(Path(conversations_path).read_text(encoding="utf-8"))["conversations"]}
    groups = defaultdict(list)
    for line in Path(sanity_path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["kind"] in ("target", "near_miss"):
            groups[(row["target"], row["round"])].append(row)
    trials = []
    for (target, round_index), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda r: r["blip_rank"])
        if len(rows) != 1 + N_LOOKALIKES or sum(r["kind"] == "target" for r in rows) != 1:
            raise ValueError(f"Unexpected sanity group for {target} round {round_index}: {len(rows)} photos")
        order = [r["image"] for r in rows]
        random.Random(f"{SEED}|{target}|{round_index}").shuffle(order)
        by_image = {r["image"]: r for r in rows}
        trials.append({
            "id": f"{target}|{round_index}", "target": target, "round": round_index,
            "dialogue": dialogue_text(conversations[target], round_index),
            "images": order, "target_slot": order.index(target) + 1,
            "judge_p_accept": [by_image[i]["p_accept"] for i in order],
            "judge_label": [by_image[i]["label"] for i in order],
            "blip_rank": [by_image[i]["blip_rank"] for i in order],
        })
    return trials


# ----------------------------------------------------------------------------- run (GPU, Ollama)

def make_grid(paths, tile=TILE, columns=COLUMNS):
    """Paste photos into one numbered grid image (base64 JPEG). Photo i+1 is cell i, row-major."""
    import base64
    from PIL import Image, ImageDraw, ImageFont
    rows = math.ceil(len(paths) / columns)
    grid = Image.new("RGB", (columns * tile, rows * tile), (128, 128, 128))
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default(size=tile // 7)
    for i, path in enumerate(paths):
        with Image.open(path) as photo:
            photo = photo.convert("RGB")
            photo.thumbnail((tile - 8, tile - 8))
            x, y = (i % columns) * tile, (i // columns) * tile
            grid.paste(photo, (x + (tile - photo.width) // 2, y + (tile - photo.height) // 2))
        label = str(i + 1)
        box = draw.textbbox((0, 0), label, font=font)
        w, h = box[2] - box[0] + 16, box[3] - box[1] + 16
        draw.rectangle([x + 4, y + 4, x + 4 + w, y + 4 + h], fill="white", outline="black", width=3)
        draw.text((x + 12 - box[0], y + 12 - box[1]), label, fill="black", font=font)
    buffer = io.BytesIO()
    grid.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode()


def parse_ranking(content, n):
    """The ranking on the last "RANKING:" line if it is a permutation of 1..n, else None (retried)."""
    lines = re.findall(r"RANKING\s*:\s*([^\n]*)", content or "", flags=re.IGNORECASE)
    if not lines:
        return None
    ranking = [int(x) for x in re.findall(r"\d+", lines[-1])]
    if sorted(ranking) != list(range(1, n + 1)):
        return None
    return {"ranking": ranking, "reasoning": content.strip()}


def parse_slot_probs(reply, n):
    """Ranking from the first token's probabilities over "1".."n" (compare_direct)."""
    entries = (reply.get("logprobs") or [{}])[0].get("top_logprobs") or []
    if not entries:
        raise v.SetupError("No token log-probabilities in the reply: compare_direct needs Ollama >= 0.12.11.")
    probs, seen = defaultdict(float), set()
    for entry in entries:
        token = entry["token"].strip()
        if token.isdigit() and 1 <= int(token) <= n and entry["token"] not in seen:
            seen.add(entry["token"])
            probs[int(token)] += math.exp(entry["logprob"])
    if not probs:
        return None
    total = sum(probs.values())
    p = {slot: probs.get(slot, 0.0) / total for slot in range(1, n + 1)}
    return {"ranking": sorted(p, key=lambda s: (-p[s], s)), "p_slot": p}


def post(body):
    """Ollama's chat reply, or None for its placeholder reply when the model runner failed."""
    request = urllib.request.Request(v.OLLAMA_URL, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
        reply = json.load(response)
    if not reply.get("done"):
        print(f"    empty reply from the server (see ollama.log): {reply.get('error', '')}", flush=True)
        return None
    return reply


def photo_notes(content, n):
    """The agent's own "Photo k:" lines, each once and cut short, so a looping answer can still be ranked."""
    notes = []
    for line in (content or "").splitlines():
        line = line.strip()[:200]
        if re.match(r"photo\s*\d+\s*:", line, flags=re.IGNORECASE) and line not in notes:
            notes.append(line)
    return "\n".join(notes[:n])


def unload(model):
    """Stop the model's runner so the next request starts a fresh one.

    Kaggle 2026-11-27 (T4, qwen2.5vl:3b): after the first request Ollama aborted with "token repeat
    limit reached", every later request failed the same way (279 of 279 trials, 93 different targets),
    while the 21 trials before it were answered. Restarting after each failure fixed it (34 of 279
    failed, each on its own grid). Called after any failed answer, since other prompts may break the
    runner without that message."""
    request = urllib.request.Request(v.OLLAMA_URL.replace("/api/chat", "/api/generate"),
                                     data=json.dumps({"model": model, "keep_alive": 0}).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            response.read()
        print("    restarted the model (unloaded; the next request loads it fresh)", flush=True)
    except Exception as error:
        print(f"    could not unload the model: {error}", flush=True)


def ask_grid(model, prompt_name, dialogue, grid_b64, n):
    """One grid, one conversation. None after MAX_ATTEMPTS bad answers; ServerDown stops the run.

    compare: if an answer has per-photo lines but no valid RANKING line (it ran on or stopped early),
    one short follow-up turn gives the agent its own lines back and asks for the RANKING line only.
    Such answers are marked "rescued"."""
    prompt = PROMPTS[prompt_name]
    direct = prompt["kind"] == "direct"
    user = f"Conversation so far:\n{dialogue}\n\n{prompt['instruction'].format(n=n)}"
    for attempt in range(MAX_ATTEMPTS):
        temperature = 0 if attempt == 0 else RETRY_TEMPERATURE
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user, "images": [grid_b64]}]
        body = {"model": model, "stream": False, "messages": messages,
                "options": {"temperature": temperature, "seed": SEED + attempt,
                            "num_predict": 1 if direct else MAX_TOKENS}}
        if direct:
            body.update(logprobs=True, top_logprobs=20)
        answer = None
        try:
            reply = post(body)
            content = (reply or {}).get("message", {}).get("content", "")
            if reply is not None:
                answer = parse_slot_probs(reply, n) if direct else parse_ranking(content, n)
                if answer is None:
                    print(f"  attempt {attempt + 1}: unusable answer (done_reason={reply.get('done_reason')}, "
                          f"{reply.get('eval_count')} tokens), ends with: {content[-160:]!r}", flush=True)
            notes = "" if direct or reply is None else photo_notes(content, n)
            if answer is None and notes:
                follow_up = {**body, "messages": messages + [
                    {"role": "assistant", "content": notes},
                    {"role": "user", "content": prompt["rescue"].format(n=n)}]}
                follow_up["options"] = {**body["options"], "num_predict": RESCUE_TOKENS}
                rescue = post(follow_up)
                answer = rescue and parse_ranking(rescue["message"]["content"], n)
                if answer:
                    answer.update(reasoning=f"{notes}\n{answer['reasoning']}", rescued=True)
                else:
                    print(f"    follow-up for the RANKING line failed too: "
                          f"{(rescue or {}).get('message', {}).get('content', '')[:120]!r}", flush=True)
        except v.SetupError:
            raise
        except urllib.error.URLError as error:
            if isinstance(error.reason, ConnectionRefusedError):
                raise v.ServerDown(f"Ollama is not running at {v.OLLAMA_URL}: start it (ollama serve) and rerun.") from error
            detail = error.read()[:300].decode(errors="replace") if isinstance(error, urllib.error.HTTPError) else ""
            print(f"  attempt {attempt + 1} failed: {error} {detail}", flush=True)
        except Exception as error:
            print(f"  attempt {attempt + 1} failed: {error}", flush=True)
        if answer is not None:
            answer["attempt"] = attempt + 1  # Audit: 1 = greedy answer, 2-3 = sampled retry.
            return answer
        unload(model)  # Any failed answer may leave the runner broken (see unload): the next one starts fresh.
    return None


def ask_per_photo(model, dialogue, paths):
    """Ablation without comparison: the yes-probability judge on each photo alone."""
    v.MODEL = model
    scores = []
    for path in paths:
        answer = v.ask_vlm(dialogue, v.encode_image(path), "yes_prob")
        scores.append(None if answer is None else answer["score"] / 10)
    if any(s is None for s in scores):
        return None
    return {"ranking": sorted(range(1, len(paths) + 1), key=lambda s: (-scores[s - 1], s)), "p_yes": scores}


def store_path(model, prompt_name):
    settings = [SYSTEM, PROMPTS[prompt_name], model, TILE, COLUMNS, SEED, v.PROMPTS["yes_prob"] if prompt_name == "per_photo" else None]
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
    return OUT / f"answers_{model.replace(':', '_')}_{prompt_name}_{digest}.json"


def run(trials, model, prompt_name, limit=None):
    path = store_path(model, prompt_name)
    answers = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    todo = [t for t in trials[:limit] if t["id"] not in answers]
    print(f"{model} / {prompt_name}: {len(answers)} saved, {len(todo)} to ask -> {path.name}", flush=True)
    started, failed_in_a_row, failed = time.perf_counter(), 0, []
    for i, trial in enumerate(todo, 1):
        paths = [v.fetch_image(name) for name in trial["images"]]
        n = len(paths)
        if prompt_name == "per_photo":
            answer = ask_per_photo(model, trial["dialogue"], paths)
            if answer is None:
                unload(model)
        else:
            answer = ask_grid(model, prompt_name, trial["dialogue"], make_grid(paths), n)
        if answer is None:
            failed.append(trial["id"])
            failed_in_a_row += 1
            print(f"  {trial['id']}: no valid answer (counts as a miss)", flush=True)
            if failed_in_a_row >= MAX_FAILURES_IN_A_ROW:
                raise v.SetupError(f"{failed_in_a_row} trials in a row got no valid answer: check the reasons "
                                   "above and ollama.log before continuing.")
            continue
        failed_in_a_row = 0
        answer["order"] = trial["images"]  # Audit: which photo each number was.
        answers[trial["id"]] = answer
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(answers, indent=1, ensure_ascii=False), encoding="utf-8")
        if i % 10 == 0 or i == len(todo):
            elapsed = time.perf_counter() - started
            print(f"  {i}/{len(todo)} ({elapsed:.0f}s, ~{elapsed / i * (len(todo) - i) / 60:.0f} min left)", flush=True)
    if failed:
        print(f"{len(failed)} of {len(todo)} trials got no valid answer; they count as misses "
              "(rerunning retries them).", flush=True)
    return path


# ----------------------------------------------------------------------------- score (CPU)

def top1(ranking, trial):
    """1 if the target's grid number is ranked first, else 0 (also for a missing answer)."""
    return int(bool(ranking) and ranking[0] == trial["target_slot"])


def baseline_rankings(trial):
    slots = range(1, len(trial["images"]) + 1)
    p, label, blip = trial["judge_p_accept"], trial["judge_label"], trial["blip_rank"]
    return {
        "BLIP order": sorted(slots, key=lambda s: blip[s - 1]),
        "per-photo judge (3B), P(accept)": sorted(slots, key=lambda s: (-p[s - 1], blip[s - 1])),
        "per-photo judge (3B), accept first": sorted(slots, key=lambda s: (label[s - 1] != "accept", blip[s - 1])),
    }


def interval(values, seed=SEED):
    rng, n = random.Random(seed), len(values)
    boots = sorted(100 * sum(rng.choices(values, k=n)) / n for _ in range(RESAMPLES))
    return 100 * sum(values) / n, boots[int(0.025 * RESAMPLES) - 1], boots[int(0.975 * RESAMPLES) - 1]


def score(trials, answer_dir=OUT):
    """Top-1 accuracy of every saved run and the baselines, on the same trials, with paired CIs."""
    judge = [top1(baseline_rankings(t)["per-photo judge (3B), P(accept)"], t) for t in trials]
    methods = {name: [top1(baseline_rankings(t)[name], t) for t in trials] for name in baseline_rankings(trials[0])}
    runs = {}
    for path in sorted(Path(answer_dir).glob("answers_*.json")):
        answers = json.loads(path.read_text(encoding="utf-8"))
        name, digest = path.stem.removeprefix("answers_").rsplit("_", 1)
        if name in methods:  # An older prompt version of the same run: keep both, labelled apart.
            name = f"{name} ({digest})"
        methods[name] = [top1(answers.get(t["id"], {}).get("ranking"), t) for t in trials]
        runs[name] = answers
    lines = [f"Top-1 accuracy: target ranked first among itself + {N_LOOKALIKES} look-alikes "
             f"({len(trials)} trials; chance {100 / (1 + N_LOOKALIKES):.1f}%)"]
    for name, hits in methods.items():
        p, lo, hi = interval(hits)
        line = f"  {name:44s} {p:5.1f}% [{lo:.1f}, {hi:.1f}]"
        if name in runs:
            d, dlo, dhi = interval([a - b for a, b in zip(hits, judge)])
            missing = sum(t["id"] not in runs[name] for t in trials)
            line += f"   vs judge P(accept): {d:+.1f} [{dlo:+.1f}, {dhi:+.1f}]   missing {missing}"
        lines.append(line)
        if name in runs:
            for r in sorted({t["round"] for t in trials}):
                sub = [h for h, t in zip(hits, trials) if t["round"] == r]
                lines.append(f"      round {r:>2}: {100 * sum(sub) / len(sub):5.1f}%")
            chosen = [runs[name][t["id"]]["ranking"][0] for t in trials if t["id"] in runs[name]]
            lines.append("      picks by grid number (position bias check): "
                         + " ".join(f"{s}:{chosen.count(s)}" for s in range(1, N_LOOKALIKES + 2)))
            saved = runs[name].values()
            lines.append(f"      answers from a sampled retry: {sum(a.get('attempt', 1) > 1 for a in saved)}, "
                         f"ranking asked for in a follow-up turn: {sum(bool(a.get('rescued')) for a in saved)}")
            answered = [k for k, t in enumerate(trials) if t["id"] in runs[name]]
            if len(answered) < len(trials):  # Secondary: how much the failures (counted as misses) cost.
                d, dlo, dhi = interval([hits[k] - judge[k] for k in answered])
                lines.append(f"      on the {len(answered)} answered trials only: "
                             f"{100 * sum(hits[k] for k in answered) / len(answered):.1f}% vs judge "
                             f"{100 * sum(judge[k] for k in answered) / len(answered):.1f}%, "
                             f"difference {d:+.1f} [{dlo:+.1f}, {dhi:+.1f}]")
    print("\n".join(lines))
    return methods


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("phase", choices=["build", "run", "score"])
    parser.add_argument("--trials", default=str(OUT / "trials.json"))
    parser.add_argument("--model", default="qwen2.5vl:3b")
    parser.add_argument("--prompt", default="compare", choices=list(PROMPTS))
    parser.add_argument("--limit", type=int, help="run: only the first N trials (smoke test)")
    args = parser.parse_args()
    trials_path = Path(args.trials)
    try:
        if args.phase == "build":
            trials = build_trials()
            trials_path.parent.mkdir(parents=True, exist_ok=True)
            trials_path.write_text(json.dumps(trials, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"Saved {len(trials)} trials to {trials_path}")
        elif args.phase == "run":
            run(json.loads(trials_path.read_text(encoding="utf-8")), args.model, args.prompt, args.limit)
        else:
            score(json.loads(trials_path.read_text(encoding="utf-8")))
    except v.SetupError as error:
        sys.exit(f"\nStopped: {error} Answers so far are saved and will be reused.")


if __name__ == "__main__":
    main()
