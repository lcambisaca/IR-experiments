"""Download the target JPEGs for a block of matched targets (same order as run_evaluation.py); no models.

    PYTHONPATH=src python scripts/gcp/fetch_targets.py --start 250 --targets 100
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import run_evaluation as runner
from agentir.cache import read_json
from agentir.live import resolve_target_image

parser = argparse.ArgumentParser()
parser.add_argument("--start", type=int, required=True)
parser.add_argument("--targets", type=int, required=True)
args = parser.parse_args()
root = Path(runner.__file__).resolve().parent
paths = {k: (root / v).resolve() for k, v in read_json(root / "experiment.json").items()}
cache = runner.load_cache(paths["cache"], paths["manifest"])
pairs = runner.matched_queries(read_json(paths["baseline_queries"]), read_json(paths["supplied_queries"]), cache.paths)
for raw, _ in pairs[args.start:args.start + args.targets]:
    resolve_target_image(root / runner.IMAGE_ROOT, raw["img"], download=True)
print(f"{args.targets} target images present for targets {args.start + 1}-{args.start + args.targets}")
