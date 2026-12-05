"""Collect finished live PlugIR dialogues from a run folder into one conversations file (vlm_judge input).

    python scripts/export_conversations.py --answerer qwen_vl --exclude results/conversations/plugir_qwen_qwenuser_targets_151_250.json \
        --output results/conversations/plugir_qwen_qwenuser_targets_251_310.json --description "..."

Blocks of the same method share one run folder, so --exclude drops targets already exported.
"""
import argparse
import glob
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--runs", default="runs/live_upstream")
parser.add_argument("--answerer", choices=["blip2", "qwen_vl"], default="qwen_vl")
parser.add_argument("--exclude", nargs="*", default=[])
parser.add_argument("--output", required=True)
parser.add_argument("--description", default="")
parser.add_argument("--selection", default="plugir_kl", help="question selection to export (probe_vlm = Agent Probe)")
args = parser.parse_args()

skip = set()
for path in args.exclude:
    skip |= {c["target"] for c in json.load(open(path))["conversations"]}

conversations = []
for identity_path in sorted(glob.glob(f"{args.runs}/*/identity.json")):
    identity = json.load(open(identity_path))
    if identity.get("method") != "upstream_plugir_qwen_v1":
        continue
    # Every identity lists an answerer model; only non-default answerers are named in source_sha256 (live.py).
    if identity.get("source_sha256", {}).get("answerer", "blip2") != args.answerer:
        continue
    for path in sorted(glob.glob(str(Path(identity_path).parent / "dialogues" / "*.json"))):
        d = json.load(open(path))
        target = d["identity"]["target"]
        if d.get("status") != "complete" or target in skip or d["identity"].get("selection", "plugir_kl") != args.selection:
            continue
        skip.add(target)
        conversations.append({"target": target, "caption": d["identity"]["initial_caption"], "selection": args.selection,
                              "answerer": args.answerer, "states": d["states"]})

Path(args.output).parent.mkdir(parents=True, exist_ok=True)
json.dump({"description": args.description, "n_targets": len(conversations), "conversations": conversations},
          open(args.output, "w"))
print(f"exported {len(conversations)} conversations to {args.output}")
