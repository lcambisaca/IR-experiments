# Retrieval-aware question selection: protocol (fixed before any run)

**Hypothesis.** A question whose predicted answers would improve *our* retrieval is more useful than a
question whose predicted answers merely differ across candidates (answer entropy).

Code: [retrieval_selector.py](../../src/agentir/retrieval_selector.py) (selector, samplers),
`simulate` in [live.py](../../src/agentir/live.py) (the hypothetical next query),
[compare_selectors.py](../../scripts/compare_selectors.py) (evaluation),
[test_retrieval_selector.py](../../tests/test_retrieval_selector.py).

## Arms

Only the question-selection step changes. Question generation, filtering, the BLIP-2 user, query
construction (fact fusion, `--search facts`), Qwen3-4B, the vision model (Qwen2.5-VL-3B), seed 1021 and
the targets are the same in every arm.

| `--selection` | Photos scored per round | Question score |
|---|---|---|
| `probe_vlm` | top 20 by current score | answer entropy (existing agent v2) |
| `probe_retrieval` | top 20 by current score | simulated retrieval gain |
| `probe_vlm_clusters` | 2 per PlugIR cluster, 20 in total | answer entropy |
| `probe_retrieval_clusters` | 2 per PlugIR cluster, 20 in total | simulated retrieval gain |

- **Simulated retrieval gain.**
  - Each sampled photo is treated in turn as a hypothetical target.
  - Its predicted answer goes through the real query construction, starting from a copy of the current
    state. Under fact fusion that means one Qwen fact extraction with the frozen prompt and cleaning,
    then fact fusion. No usable fact leaves the query unchanged.
  - The full 50k collection is searched with the resulting query.
  - `score = mean over photos of (1/rank_after − 1/rank_before)`, with photos weighted equally.
  - This is a proxy: the real target may not be among the sampled photos, and its answer comes from the
    user (BLIP-2), not from the agent's vision model.
- **Cluster sample.** PlugIR already clusters its pool (500 photos in round 1, down to 50 in round 10)
  into 10 clusters and sorts the pool by caption specificity.
  - The first photo of each cluster is PlugIR's own representative. The second is the next photo of
    that cluster in the same order.
  - Unfilled slots are filled from the whole pool in that order.
  - PlugIR's single KMeans fit is recorded, not refitted, so its clusters and question generation are
    unchanged (tested).
- **Fallback (deterministic).** If no factual question has a positive score, or every question is an
  opinion question, the agent asks PlugIR's minimum-KL question. Ties go to the first question in
  PlugIR's order.
- **What the selector may see:**
  - **Can see:** the current scores, candidate questions, sampled photos and their ranks.
  - **Never sees:** the real target's name, image, answer or rank.
  - **Isolation:** simulated answers and facts never enter the conversation. Every simulation is checked:
    the dialogue, rewrite, facts and random state must be unchanged, and the simulation's Qwen calls get
    their own call slots and are left out of the round's call log.

## Comparisons (never change sampling and scoring together)

1. **Scoring on the top 20 (primary 1):** `probe_retrieval` vs `probe_vlm`.
2. **Scoring on the cluster sample (primary 2):** `probe_retrieval_clusters` vs `probe_vlm_clusters`.
3. **Sampling, with the score fixed (secondary; reuses the same runs):**
   - `probe_vlm_clusters` vs `probe_vlm`;
   - `probe_retrieval_clusters` vs `probe_retrieval`.

**Never compare** `probe_retrieval_clusters` with `probe_vlm`, because both sampling and scoring would
differ.

**Decision rule for each primary comparison:**
- B wins if the 95% CI of B − A Recall@10 at round 10 lies above 0 and Hits@10 is not clearly lower.
- Paired bootstrap, resampling whole target conversations, 5,000 resamples, seed 42.

**Also reported:**
- Recall@10 by round and cumulative Hits@10 by round;
- targets newly discovered and subsequently lost, and found by only one arm;
- Recall@1 and median rank;
- fallback rate and factual candidates per round;
- how often entropy and retrieval gain pick the same question on the same photos;
- runtime and added cost per target: vision-model answers, simulations, full searches, simulated Qwen
  calls (new vs cached), and seconds.

**Targets:**
- **Debugging:** development targets 31–60 (`--start 30`); agent v2's development block was 31–149.
- **Confirmation:** untouched targets 251–350 (`--start 250 --targets 100`). Run all four arms; no
  change to code or rules after the confirmation runs start.

**Caveats:**
- **Power.** With 100 targets the CI is about ±7 points; only a large effect can pass.
- **Possible bias of the top-20 sample.** Ranks before the question are 1–20 there. A photo at rank 1
  can only lose, so retrieval-gain scores tend to be negative and the agent may often fall back to
  PlugIR. The pilot reports the fallback rate. This is reported, not tuned.
- **Old checkpoints won't resume.** `live.py` and `facts_e2e.py` changed, so new run folder ids differ
  from earlier VM checkpoints. Saved results are unaffected.
- **Agent v2 can't be reused as arm A.** Its saved runs used the rewrite search, not fact fusion, so
  `probe_vlm` must be rerun with `--search facts`.

## Commands (on the GPU VM, repository root)

```bash
# 0. CPU tests first
PYTHONPATH=src python -m pytest tests/test_retrieval_selector.py tests/test_probe_agent.py tests/test_facts_e2e.py -q

# 1. Pilot: 3 development targets, 3 rounds, all four arms. Check the fallback rate, cost and logs.
for arm in probe_vlm probe_retrieval probe_vlm_clusters probe_retrieval_clusters; do
  PYTHONPATH=src python scripts/run_plugir_live.py --start 30 --targets 3 --states 4 --search facts --selection $arm
done

# Run folders: each launch prints "Checkpoints: runs/live_upstream/<id>"; or find them by arm:
for arm in probe_vlm probe_retrieval probe_vlm_clusters probe_retrieval_clusters; do
  echo $arm $(grep -l "\"selection\": \"$arm\"" runs/live_upstream/*/identity.json | xargs grep -l facts_only | xargs -n1 dirname)
done

PYTHONPATH=src python scripts/compare_selectors.py runs/live_upstream/<probe_vlm_id> runs/live_upstream/<probe_retrieval_id> --rounds 4

# 2. Debugging block (optional): 30 development targets, 10 rounds. The same identity resumes the pilot.
for arm in probe_vlm probe_retrieval probe_vlm_clusters probe_retrieval_clusters; do
  PYTHONPATH=src python scripts/run_plugir_live.py --start 30 --targets 30 --search facts --selection $arm
done

# 3. Confirmation: untouched targets 251-350, all four arms, then the two primary comparisons.
for arm in probe_vlm probe_retrieval probe_vlm_clusters probe_retrieval_clusters; do
  PYTHONPATH=src python scripts/run_plugir_live.py --start 250 --targets 100 --search facts --selection $arm
done
PYTHONPATH=src python scripts/compare_selectors.py runs/live_upstream/<probe_vlm_id> runs/live_upstream/<probe_retrieval_id> \
  --out results/retrieval_selector/top20_retrieval_vs_entropy.json
PYTHONPATH=src python scripts/compare_selectors.py runs/live_upstream/<probe_vlm_clusters_id> runs/live_upstream/<probe_retrieval_clusters_id> \
  --out results/retrieval_selector/clusters_retrieval_vs_entropy.json
```

Rerunning a command resumes from its checkpoints, and a run with more `--states` extends the same
checkpoints.
