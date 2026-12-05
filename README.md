# AgentIR

Code and results for **AgentIR**, our Deep Learning final project at Cornell Tech
(Leonardo Cambisaca, Bilal Munawar, Arnav Sacheti).

AgentIR studies interactive text-to-image retrieval. A user describes a photo in one
caption, a questioner asks about it, a simulated user who can see the photo answers,
and the dialogue becomes a search over **50,000 COCO images** with BLIP
(`blip-itm-large-coco`). We start from [PlugIR](https://github.com/Saehyung-Lee/PlugIR),
run it with open models (Qwen3-4B as questioner and rewriter), and change one part of
the loop at a time:

| Part of the loop | What we tried | Result (Hits@10 after 10 rounds unless noted) |
|---|---|---|
| Questioner | Multi-agent critique and debate (3 specialist agents) | Below PlugIR: 79.8% vs 87.9% after 2 rounds (99 targets); Debate + fix 88.8% vs 95.0% (80 targets) |
| Question selector | Answer-Entropy Selection (AES): ask the question whose predicted answers split the top 20 most evenly | +5.0 after one round, −5.0 after ten (60 targets) |
| Simulated user | Qwen2.5-VL instead of BLIP-2 | 80.7% → 99.2% (+18.5, 119 targets) |
| Shown ranking | A vision-language judge reranks BLIP's top 50 against the dialogue every round | 91.9% → 95.6% (+3.8, 7 gained / 1 lost, 160 targets) |

The full write-up is the project report. [RESULTS.md](RESULTS.md) collects every number
with its source file.

## Repository layout

```
run_evaluation.py        main runner: live PlugIR, multi-agent critique and debate on shared targets
src/agentir/             retrieval, evaluation, the live PlugIR loop and all agents
  multagent_experiment/  critique and debate questioners (Section 4.1-4.3)
  probe_agent.py         Answer-Entropy Selection (Section 4.6)
scripts/                 live-run launchers, the vision judge and every analysis script
  gcp/                   shell launchers used on the GPU VM
*_experiment.py          round-0 studies: caption-rewrite fusion and vision reranking (Sections 5.6-5.7)
notebooks/               Kaggle notebooks for the round-0 reranker and the side-by-side agent
tests/                   CPU tests with scripted models (python -m pytest)
results/                 saved dialogues, judge outputs, per-target ranks and figures
outputs/                 multi-agent pilot runs (cake and giraffe, Figure 4)
docs/                    longer notes on individual experiments
presentation/            final slides and the interactive demo
third_party/PlugIR/      pinned original PlugIR source (MIT), checked by hash
assets/protocol/         target lists, the 50k image manifest and PlugIR's candidate captions
```

## Where each part of the report lives

Every command below runs on a CPU from files in `results/`. Run them from the
repository root with `PYTHONPATH=src`.

| Report | Code | Data | Reproduce |
|---|---|---|---|
| 4.1–4.3, 5.2–5.3 Multi-agent critique and debate | [multi_agent.py](src/agentir/multagent_experiment/multi_agent.py), [debate.py](src/agentir/multagent_experiment/debate.py), [scripts/run_hits10.py](scripts/run_hits10.py) | pilots in [outputs/](outputs/) | GPU only; see below |
| Debate + fix (Figure 8) | [debate_fix.py](src/agentir/multagent_experiment/debate_fix.py), [scripts/run_debate_live.py](scripts/run_debate_live.py) | [debate_fix_qwenuser_targets_151_250.json](results/conversations/) | `python scripts/compare_arms.py --name debatefix_80 "Debate + fix=results/conversations/debate_fix_qwenuser_targets_151_250.json"` |
| 4.5, 5.4 Simulated user (Table 4, Figure 5) | `QwenVLAnswerer` in [live_models.py](src/agentir/live_models.py) | `plugir_qwen_*` in [results/conversations/](results/conversations/) | `python scripts/compare_users.py` |
| 5.4 Which answers move the target | [scripts/question_types.py](scripts/question_types.py) | [results/question_types/](results/question_types/) | `python scripts/question_types.py` |
| 4.6, 5.5 Answer-Entropy Selection (Table 5, Figure 6) | [probe_agent.py](src/agentir/probe_agent.py), `VisionAnswerer` in [live_models.py](src/agentir/live_models.py) | [results/agent_probe/](results/agent_probe/), [results/agent_v2_vlm_probe/](results/agent_v2_vlm_probe/) (BLIP-2 user) | `python scripts/agent_probe_interim.py results/agent_probe/agent_probe_60.json` |
| 4.7, 5.6 Vision reranking (Tables 6–7, Figure 7) | [scripts/vlm_judge.py](scripts/vlm_judge.py) | [results/vlm_rerank/](results/vlm_rerank/) | `python scripts/combine_qwenuser.py`, `python scripts/rerank_analysis.py` |
| 5.6 Idefics3 judge, 7B-user dialogues | [scripts/compare_idefics.py](scripts/compare_idefics.py), [scripts/compare_devin.py](scripts/compare_devin.py) | [results/vlm_rerank/](results/vlm_rerank/) | `python scripts/compare_idefics.py`, `python scripts/compare_devin.py` |
| 5.6 Round-0 pilot: sorting vs filtering | [vision_rerank_experiment.py](vision_rerank_experiment.py), [notebook](notebooks/vision_rerank_kaggle.ipynb) | [results/vision_rerank/](results/vision_rerank/) | `python rewrite_vision_numbers.py` |
| 5.6 Comparing look-alikes side by side | [scripts/agent_rerank.py](scripts/agent_rerank.py), [notebook](notebooks/agent_rerank_kaggle.ipynb) | `results/vlm_rerank/sanity_3b.jsonl` | `build`, then the notebook, then `score` |
| 5.7 Fusing caption rewrites | [paraphrase_experiment.py](paraphrase_experiment.py), [strategy_experiment.py](strategy_experiment.py), [fusion_experiment.py](fusion_experiment.py) | [results/paraphrase/](results/paraphrase/), [results/rewrite_fusion/](results/rewrite_fusion/) | `python rewrite_vision_numbers.py` |
| Appendix A PlugIR | [plugir_upstream.py](src/agentir/plugir_upstream.py), [live.py](src/agentir/live.py), [third_party/PlugIR](third_party/PlugIR) | | |

Two more studies are in the repository but not in the report: caption mix and fact
fusion ([docs/CAPTION_MIX_FACT_FUSION.md](docs/CAPTION_MIX_FACT_FUSION.md)) and the
retrieval-aware selector arms in [retrieval_selector.py](src/agentir/retrieval_selector.py).

## Setup

Python 3.11 (3.12 also works).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test,analysis]"
python -m pytest
```

On Windows, `.\setup_windows.ps1` creates the environment from the CPU lock file.

The analysis scripts above need nothing else. Searching the gallery needs the BLIP image
embeddings. Download both files into `data/cache/` and keep their names:

- [corpus_blip_eval_d85c7c39be4ea84c.pth](https://drive.google.com/file/d/1V8ajL6VqbR2SV-zvz_BbRmo4xPufrRtw/view)
- [corpus_blip_eval_d85c7c39be4ea84c.json](https://drive.google.com/file/d/1uRFdwNYAOGYbPBzGO2pMB1yt7CfknR3O/view)

The `.pth` holds a `(50000, 256)` tensor; the `.json` records how it was made, and the
loader checks both against `assets/protocol/manifest_50k.json`. A quick check that
compares the caption, the raw VisDial dialogue and PlugIR's saved queries on a few
targets (no GPU, no new questions) is:

```bash
python run_evaluation.py   # with N_TARGETS = 4, N_STATES = 3, DEVICE = "cpu", RUN_LIVE_PLUGIR = False
```

Results go to a new folder under `runs/experiments/`. [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)
explains the outputs.

## Running live dialogues (NVIDIA GPU)

Install CUDA builds of `torch==2.11.0` and `torchvision==0.26.0`, then
`python -m pip install -e ".[live,test]"`. All models run locally; the questioner and the
simulated user take turns on one GPU (we used a 24 GB L4).

```bash
# PlugIR with the Qwen2.5-VL-3B user on targets 151-160
python scripts/run_plugir_live.py --start 150 --targets 10 --answerer qwen_vl
# the same with Answer-Entropy Selection
python scripts/run_plugir_live.py --start 150 --targets 10 --answerer qwen_vl --selection probe_vlm
# Debate (add --fix for Debate + fix)
python scripts/run_debate_live.py --start 150 --targets 10
# vision judge over saved dialogues
python scripts/vlm_judge.py rerank --model 3b --conversations results/conversations/plugir_qwen_qwenuser_targets_151_250.json
```

For the multi-agent critique and debate comparison against PlugIR, set the flags at the
top of [run_evaluation.py](run_evaluation.py) (`RUN_LIVE_PLUGIR`, `RUN_MULTI_AGENT`,
`RUN_MULTI_AGENT_DEBATE`, `N_TARGETS`, `N_STATES`) and run it, or use
[scripts/run_hits10.py](scripts/run_hits10.py). [AGENT_EXPERIMENT.md](src/agentir/multagent_experiment/AGENT_EXPERIMENT.md)
describes the agents and prompts.

Every model call is cached under `runs/`, so an interrupted run resumes where it stopped,
and `scripts/export_conversations.py` copies finished dialogues into `results/conversations/`.

## Attribution

PlugIR: [paper](https://arxiv.org/abs/2406.03411) and
[code](https://github.com/Saehyung-Lee/PlugIR) (MIT). The pinned source, its checksums
and licence are in [third_party/PlugIR](third_party/PlugIR); the candidate-caption
catalogue comes from the same release.
