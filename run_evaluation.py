"""Open this file in VS Code, edit the settings/methods below, then click Run.

One entry point for saved baselines, custom methods and optional live experiments.
Uses the saved 50k image vectors. No image re-encoding or paid API calls.
Live Qwen/BLIP-2 inference/downloads happen only when explicitly enabled below.
"""
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import random

import torch

from agentir.cache import digest, load_cache, read_json
from agentir.evaluation import (
    PreparedExperiment, evaluate_experiments, matched_queries, print_experiment_comparison,
    save_experiment_results,
)
from agentir.retrieval import BlipRetriever
from agentir.live import LiveSettings
from agentir.multagent_experiment.setup import (
    N_STATES as PILOT_STATES, RUN_LABEL as PILOT_LABEL, prepare_three_agents, select_pilot_pairs,
)


# SETTINGS: start small; every search still includes all 50,000 candidate images.
N_TARGETS = 32         # Set to 32 for our reference sample, or None for all 2,064.
N_STATES = 2       # 1 = caption only; 11 = caption plus ten dialogue turns.
START_TARGET = 0      # Choose a different first matched example without changing the image pool.
K_VALUES = [1, 10, 100]
DEVICE = "cpu"        # Use "cuda" only with a working NVIDIA PyTorch setup.
TEXT_BATCH_SIZE = 8   # Maximum texts per encoding call; methods below run one case at a time.
CPU_THREADS = 4
OFFLINE = False       # True requires BLIP model files already on this machine.
SEED = 42
RUN_LABEL = "baseline_full_50k"

# OPTIONAL LIVE METHOD: False keeps your existing CPU/saved-baseline workflow.
# On GCP, start with N_TARGETS=1, N_STATES=3, DEVICE="cuda", then enable this.
RUN_MULTI_AGENT_PILOT = False  # Enable to run cake and giraffe for five rounds on CUDA.
RUN_LIVE_PLUGIR = False
LIVE_DEVICE = "cuda"       # Qwen/BLIP-2 generation GPU; DEVICE above controls BLIP retrieval.
SEARCH = "rewrite"         # "rewrite" = original PlugIR search; "facts" = fact fusion inside the live loop (facts_e2e.py).
ANSWERER = "blip2"         # "blip2" = PlugIR's simulated user; "qwen_vl" = Qwen2.5-VL answers (Matan, Nov 19).
SELECTION = "plugir_kl"    # "plugir_kl" = original PlugIR question choice; "probe_vlm" = answer-entropy agent (probe_agent.py).
                           # Evaluation-only arms (retrieval_selector.py): "probe_retrieval", "probe_vlm_clusters", "probe_retrieval_clusters".
MAX_INPUT_TOKENS = 4096    # Stop rather than silently truncate older Qwen dialogue.
# Output lengths/temperatures come directly from the original PlugIR functions:
# questions 32 tokens, filters 10, reformulation/paraphrase 512. BLIP-2 uses checkpoint defaults.
CANDIDATE_CAPTIONS = "assets/protocol/visdial_captions.json"  # Public candidate catalogue.
IMAGE_ROOT = "data/images" # Target JPEGs are needed by BLIP-2, not by saved-baseline retrieval.
IMAGE_ARCHIVE = None       # Optional local corpus tar; restore only selected target JPEGs.
DOWNLOAD_MISSING_TARGETS = True  # Fetch only chosen missing COCO JPEGs; OFFLINE disables this.
LIVE = LiveSettings(
    seed=1021,              # Local reproducibility; also original reconstruction seed.
    q_n=5,                  # Generate five alternatives sequentially, as in supplied filename.
    recall_hitting=10,      # Exclude current top 10 from original KL comparison.
    threshold_low=500,      # Original candidate window: 500 down to 50 across ten interactions.
    reconstruct=True,       # Rewrite caption using generated answers after each round.
    referring=True,         # Original ten-cluster/entropy candidate-caption prompting.
    filtering=True,         # Original sequential question filtering and retry/fallback logic.
    select=True,            # Original minimum-KL question choice.
)


def my_first_experiment(context, retriever):
    """Replace this function body with your own query-building idea.
    For now it returns the unchanged raw query, so enabling it should reproduce
    raw_dialogue, not claim a new improvement. Context has no target label.
    Return a description, vector_output(...), or SearchOutput(...) for fusion.
    """
    return context.current_query


# ADD METHODS HERE. Each name appears as its own comparison column.
# No template method runs until you uncomment its registration below.
EXPERIMENTS = {
    # "my_first_experiment": my_first_experiment,
}


def prepare_qwen_live(root, retriever, pairs, *, n_states, offline):
    """Build the live Qwen/BLIP-2 method using the SAME selected targets and BLIP cache.
    This preparation runs only when enabled. It generates/resumes conversations
    and returns ordinary search callbacks plus provenance and saved dialogue.
    """
    from agentir.live import prepare_live_experiment
    return prepare_live_experiment(root, retriever, pairs, n_states=n_states, settings=LIVE,
        device=LIVE_DEVICE, offline=offline, candidate_captions=CANDIDATE_CAPTIONS,
        image_root=IMAGE_ROOT, image_archive=IMAGE_ARCHIVE, download_missing=DOWNLOAD_MISSING_TARGETS,
        max_input_tokens=MAX_INPUT_TOKENS, search=SEARCH, selection=SELECTION, answerer=ANSWERER)


# FUTURE EXPERIMENTS THAT NEED SETUP/GENERATION FIRST:
# Add a function with prepare_qwen_live's signature returning PreparedExperiment.
# Ordinary per-state text/vector/fusion callbacks still belong in EXPERIMENTS above.
PREPARED_EXPERIMENTS = {
    # "my_agent_tree": prepare_my_agent_tree,
}


def collect_experiments(root, retriever, pairs, *, n_states=None):
    """Combine direct callbacks and enabled preparation-stage methods into one comparison.
    Check unique names and serializable provenance/artifacts. A preparation may
    generate live histories; metric callbacks receive no target labels/ranks.
    Return all callbacks and bundles to be exported with the common run.
    """
    methods, bundles = dict(EXPERIMENTS), {}
    preparers = dict(PREPARED_EXPERIMENTS)
    if RUN_MULTI_AGENT_PILOT:
        if "three_agents" in preparers:
            raise ValueError("three_agents is reserved for the built-in pilot.")
        preparers["three_agents"] = prepare_three_agents
    if RUN_LIVE_PLUGIR:
        if "qwen_live" in preparers:
            raise ValueError("qwen_live is reserved for the built-in live preparation.")
        preparers["qwen_live"] = prepare_qwen_live
    reserved = {"caption_only", "raw_dialogue", "supplied_plugir", "round", "example_index", "target"}
    if any(not isinstance(name, str) or not name.strip() or name in reserved or not callable(callback)
           for name, callback in methods.items()):
        raise ValueError("Use unique, non-reserved names and callable EXPERIMENTS.")
    for name, prepare in preparers.items():
        if not isinstance(name, str) or not name.isidentifier() or not callable(prepare):
            raise ValueError("Use identifier names and callable PREPARED_EXPERIMENTS.")
        bundle = prepare(root, retriever, pairs, n_states=N_STATES if n_states is None else n_states, offline=OFFLINE)
        if not isinstance(bundle, PreparedExperiment) or not isinstance(bundle.methods, dict) or not bundle.methods:
            raise TypeError("A preparation must return PreparedExperiment with at least one method.")
        for method, callback in bundle.methods.items():
            if not isinstance(method, str) or not method.strip() or method in reserved or method in methods or not callable(callback):
                raise ValueError(f"Prepared method names must be unique and callable: {method}")
        if not isinstance(bundle.metadata, dict) or not isinstance(bundle.artifacts, dict):
            raise TypeError("Prepared metadata and artifacts must be dictionaries.")
        for filename in bundle.artifacts:
            if not isinstance(filename, str) or not filename.endswith(".json") or "/" in filename or "\\" in filename or ":" in filename:
                raise ValueError("Prepared artifacts must use plain .json filenames.")
        json.dumps({"metadata": bundle.metadata, "artifacts": bundle.artifacts}, allow_nan=False)
        methods.update(bundle.methods)
        bundles[name] = bundle
    return methods, bundles


def main():
    """Load the shared cache/model and evaluate the registered methods together.
    Resolve paths relative to this file, print metrics, and save a new result
    folder. Click Run again after adding an idea to EXPERIMENTS to compare it
    against the same caption/raw/supplied references, targets, and image pool.
    Optional preparers run first; all enabled methods then share the metric/export
    pipeline. Saved-only defaults do not load Qwen or BLIP-2.
    """
    random.seed(SEED)
    torch.manual_seed(SEED)
    root = Path(__file__).resolve().parent
    config_path = root / "experiment.json"
    config = read_json(config_path)
    paths = {name: (root / value).resolve() for name, value in config.items()}
    cache = load_cache(paths["cache"], paths["manifest"])
    pairs = matched_queries(read_json(paths["baseline_queries"]),
                            read_json(paths["supplied_queries"]), cache.paths)
    available = len(pairs)
    n_states = PILOT_STATES if RUN_MULTI_AGENT_PILOT else N_STATES
    device = LIVE_DEVICE if RUN_MULTI_AGENT_PILOT else DEVICE
    if RUN_MULTI_AGENT_PILOT:
        pairs = select_pilot_pairs(pairs)
    else:
        if type(START_TARGET) is not int or not 0 <= START_TARGET < available:
            raise ValueError("START_TARGET must select an available matched example.")
        pairs = pairs[START_TARGET:]
        if N_TARGETS is not None:
            if isinstance(N_TARGETS, bool) or not isinstance(N_TARGETS, int) or not 1 <= N_TARGETS <= len(pairs):
                raise ValueError(f"N_TARGETS must be 1..{len(pairs)} or None for all remaining targets.")
            pairs = pairs[:N_TARGETS]
    if type(n_states) is not int or not 1 <= n_states <= 11:
        raise ValueError("N_STATES must be 1..11.")
    if not K_VALUES or any(type(k) is not int or not 1 <= k <= len(cache.paths) for k in K_VALUES):
        raise ValueError("K_VALUES must contain positive integers inside the image pool.")
    print(f"Evaluating {len(pairs)}/{available} targets, {n_states} states, {len(cache.paths):,} candidate images.")
    print("References: caption_only, raw_dialogue, supplied_plugir (saved queries, not a live LLM).")
    print(f"Custom experiments: {', '.join(EXPERIMENTS) or 'none registered yet'}")
    retriever = BlipRetriever(cache, device=device, batch_size=TEXT_BATCH_SIZE,
                              threads=CPU_THREADS, local_files_only=OFFLINE)
    methods, prepared = collect_experiments(root, retriever, pairs, n_states=n_states)
    print(f"Enabled comparison methods: {', '.join(methods) or 'saved references only'}")
    result = evaluate_experiments(retriever, pairs, methods, rounds=n_states, ks=K_VALUES)
    result["run"] = {
        "label": PILOT_LABEL if RUN_MULTI_AGENT_PILOT else RUN_LABEL, "seed": SEED, "device": device,
        "text_batch_size": TEXT_BATCH_SIZE, "threads": CPU_THREADS,
        "python": platform.python_version(), "platform": platform.platform(),
        "versions": {name: importlib.metadata.version(name) for name in
                     ("torch", "torchvision", "transformers", "tokenizers", "pillow", "numpy")},
        "cache": cache.report,
        "input_sha256": {name: digest(paths[name]) for name in
                         ("baseline_queries", "supplied_queries", "manifest")},
        "runner_sha256": digest(Path(__file__)),
        "selected_target_start": None if RUN_MULTI_AGENT_PILOT else START_TARGET,
        "selected_target_images": [raw["img"] for raw, _ in pairs],
        "prepared_experiments": {name: {"methods": list(bundle.methods), "metadata": bundle.metadata,
            "artifacts": [f"prepared/{name}/{filename}" for filename in bundle.artifacts]}
            for name, bundle in prepared.items()},
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = save_experiment_results(result, root / "runs" / "experiments" / stamp)
    # Save the editable runner used for this run, so later edits remain traceable.
    (destination / "runner_snapshot.py").write_bytes(Path(__file__).read_bytes())
    for name, bundle in prepared.items():
        folder = destination / "prepared" / name
        folder.mkdir(parents=True, exist_ok=True)
        for filename, content in bundle.artifacts.items():
            (folder / filename).write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print_experiment_comparison(result, k=10 if 10 in K_VALUES else min(K_VALUES))
    print(f"\nSaved comparison files to: {destination}")
    print("Open rank_comparison.csv for side-by-side target ranks; report.json includes query history.")


if __name__ == "__main__":
    main()