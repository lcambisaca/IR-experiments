"""Leo's multi-agent Debate (specialists_target_questions_v10), live, on the same protocol as our other arms.

    PYTHONPATH=src python scripts/run_debate_live.py --start 150 --targets 10      # targets 151-160

Protocol (matches Agent Probe and the saved PlugIR + Qwen control,
results/conversations/plugir_qwen_qwenuser_targets_151_250.json):
  - matched targets pairs[start:start+targets], same order as scripts/run_plugir_live.py;
  - caption + 10 rounds, every round kept (no stopping at the first hit);
  - Qwen3-4B for every text call, Qwen2.5-VL-3B simulated user (no pinned revision, as in the control),
    BLIP blip-itm-large-coco retriever;
  - only question generation/selection differs: answering, PlugIR's rewrite and ranking are shared.
Resumable: rerunning continues from the per-target checkpoints. Finished targets are exported to
--output in the conversations format used by vlm_judge / agent_probe_interim.
"""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_evaluation as runner  # noqa: E402
from agentir.cache import load_cache, read_json  # noqa: E402
from agentir.evaluation import matched_queries  # noqa: E402
from agentir.live import load_candidate_captions, resolve_target_image, save_json, signature  # noqa: E402
from agentir.live_models import Qwen3, QwenVLAnswerer, require_cuda  # noqa: E402
from agentir.multagent_experiment.debate import DEBATE_POLICY, MAX_CALLS_PER_ROUND, generate_debate_dialogue  # noqa: E402
from agentir.multagent_experiment.setup import AGENTS  # noqa: E402
from agentir.retrieval import BlipRetriever  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--start", type=int, required=True, help="first matched target index (0 = target 1)")
parser.add_argument("--targets", type=int, required=True)
parser.add_argument("--states", type=int, default=11)
parser.add_argument("--fix", action="store_true", help="Debate + fix (debate_fix.py): its own arm and folders")
parser.add_argument("--out", type=Path, default=None)
parser.add_argument("--output", type=Path, default=None)
args = parser.parse_args()
tag = "debate_fix" if args.fix else "debate"
args.out = args.out or ROOT / f"runs/{tag}_qwenuser"
args.output = args.output or ROOT / f"results/conversations/{tag}_qwenuser_targets_151_250.json"
if args.fix:
    from agentir.multagent_experiment.debate_fix import DEBATE_FIX_POLICY as DEBATE_POLICY  # noqa: F811
    from agentir.multagent_experiment.debate_fix import generate_debate_fix_dialogue as generate_debate_dialogue  # noqa: F811

device = require_cuda("cuda")
paths = {k: ROOT / v for k, v in read_json(ROOT / "experiment.json").items()}
cache = load_cache(paths["cache"], paths["manifest"])
pairs = matched_queries(read_json(paths["baseline_queries"]), read_json(paths["supplied_queries"]), cache.paths)
block = pairs[args.start:args.start + args.targets]
settings = replace(AGENTS, max_calls_per_round=MAX_CALLS_PER_ROUND, max_targets=len(pairs))
retriever = BlipRetriever(cache, device="cuda", batch_size=runner.TEXT_BATCH_SIZE, threads=runner.CPU_THREADS,
                          local_files_only=True)
ids = {name: i for i, name in enumerate(cache.paths)}
catalogue = load_candidate_captions(ROOT / runner.CANDIDATE_CAPTIONS, cache.paths)
questioner = Qwen3(args.out / "qwen_calls", device="cuda", offline=True, max_input_tokens=runner.MAX_INPUT_TOKENS,
                   max_output_tokens=1024, seed=runner.LIVE.seed)
answerer = QwenVLAnswerer(args.out / "answerer_calls", device="cuda", offline=True)


def checkpoint(name):
    return args.out / "checkpoints" / (signature(name)[:20] + ".json")


for raw, _ in block:
    name, caption = raw["img"], raw["dialog"][0]
    path = checkpoint(name)
    if path.is_file() and read_json(path).get("status") == "complete":
        continue
    image = resolve_target_image(ROOT / runner.IMAGE_ROOT, name, download=False)
    t0 = time.time()
    print(f"debate · {name} · {caption}", flush=True)
    try:
        generate_debate_dialogue(retriever, settings=settings, initial_caption=caption, target_id=ids[name],
                                 image_path=image, captions=catalogue, questioner=questioner, answerer=answerer,
                                 n_states=args.states, checkpoint_path=path, stop_at_rank=None)
    finally:
        questioner.records.clear()
        answerer.records.clear()
    print(f"TARGET_DONE {name} in {(time.time() - t0) / 60:.1f} min", flush=True)

# Export every finished target, in matched order, in the shared conversations format.
conversations = []
for raw, _ in pairs:
    path = checkpoint(raw["img"])
    if not path.is_file():
        continue
    d = read_json(path)
    if d.get("status") != "complete":
        continue
    states = [{k: s.get(k) for k in ("round", "query", "raw_query", "target_rank", "question", "answer", "no_question",
                                     "skip_reason")} for s in d["states"]]
    conversations.append({"target": raw["img"], "caption": raw["dialog"][0], "selection": DEBATE_POLICY,
                          "answerer": "qwen_vl", "states": states})
args.output.parent.mkdir(parents=True, exist_ok=True)
json.dump({"description": f"Live {tag} ({DEBATE_POLICY}), Qwen3-4B agents, Qwen2.5-VL-3B user, all rounds kept",
           "n_targets": len(conversations), "conversations": conversations}, open(args.output, "w"))
print(f"exported {len(conversations)} conversations to {args.output}", flush=True)
