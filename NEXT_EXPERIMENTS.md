# Next experiments: local evidence first, then a controlled GPU study

Plan date: **2026-11-14**. This is a proposed research sequence, not a record of
completed experiments or authorization to provision cloud resources.

**Research update:** the [literature review and revised proposal](<reports/AgentIR research and next experiments.md>) incorporates both project briefs, the broader experiment inventory and newer related work. It prioritizes coverage/headroom diagnostics, candidate verification and retrieval-aware question utility, and distinguishes these from the existing ES-EIG implementation. The [overnight results](results/overnight/20261114_results.md) are now complete.

**Progress:** Stages 1 and 2 have now been executed locally on the 119 common
targets. The [local results](results/local_replay/README.md) record all fixed
methods, limitations and artifact locations. All 2,618 saved rewrite ranks were
reproduced exactly, and 49 tests passed. No newly screened method establishes a
reduction in capped first-hit questions versus caption mixing. The next priority
is answer/rewrite fidelity and live readiness, rather than further fusion tuning.

## Research question

Can an agent inspect retrieved candidates and use the answers it receives to find
the target with fewer user questions, while retaining images it has already
retrieved? The gallery remains the same 50,000 images and the retriever remains
frozen. We should distinguish three possible contributions:

1. Better use of an unchanged conversation: information preservation and ranking.
2. Better questions: proposal diversity and candidate-grounded selection.
3. More computation: a stronger observer or slower image-text scoring.

Each comparison below changes one contribution at a time. Extra internal searches
do not count as extra user questions, but their computation and the number of
displayed images must be reported.

## Where the work lives

| Location | Role in the next study |
|---|---|
| This `IR-experiments` checkout, `paraphrase-experiment` | Historical baseline, local caches and exploratory scripts; local analysis outputs are written here. |
| Linked `../IR-plugir`, `es-eig-agent` | Newer live pipeline, saved 119-target study and uncommitted ES-EIG/fact-fusion work. Read as a source; do not overwrite it during local analysis. |
| Locally available `origin/plugir_setup` | Shared-context role/critique code and a separate verbatim-evidence experiment. These are different information policies and must not be combined into one claimed role ablation. |

The branch names describe the locally inspected state. They do not establish that
remote branches have not changed. Preserve existing uncommitted work. Before the
GPU study, choose and record one implementation revision and carry only the
required changes into an isolated integration branch.

## Stage 1 — local analysis of existing trajectories

No cloud GPU or new model generation is required for this stage.

Use the exported conversations and per-target ranks from the newer live study.
Compare only target IDs completed by every method in a comparison. Fail on
duplicates, missing rounds, invalid ranks or inconsistent initial states rather
than silently changing the cohort.

Produce:

- Per-round Recall@1/10/100, cumulative Hits@10 and BRI.
- Questions to first top-ten success, including caption-only successes at zero.
- Initial-success retention and recovery among initially unsuccessful targets.
- Paired differences and target-level bootstrap intervals.
- Question repetition and candidate-pool diagnostics.
- A deterministic manual-audit sample containing questions, answers and rewrites.

The historical study has 119 common targets, of which 85 were already in the
initial top ten. Report the initially unsuccessful subgroup separately so that
retention is not mistaken for new discovery. This subgroup is small; its
uncertainty must remain visible.

**Answer audit:** seven or more answer words is a *long-answer heuristic*, not a
ground-truth non-answer label. Label a sample for correctness, relevance,
description echo, unsupported rewrite additions, repeated questions and whether
the answer adds a new visible detail. Retain the raw text and audit rubric. Do
not claim an answerer error rate from answer length alone.

Acceptance checks:

- [x] Reproduce the published 119-target endpoint counts from saved ranks.
- [x] Record the exact cohort and SHA-256 of every input and analysis script.
- [x] Keep complete target trajectories together during resampling.
- [x] Distinguish automated flags from manually established errors.

## Stage 2 — local scoring experiments on unchanged conversations

Use cached BLIP weights and image vectors in offline mode. Do not regenerate the
dialogue. Keep the target cohort, rounds and information history identical.
Settings below are fixed screening choices, not settings selected after seeing
the new results.

| Method | Construction | Question tested |
|---|---|---|
| Rewrite | Saved rewrite, unchanged | Can saved ranks be reproduced? |
| Caption anchor | Normalize `0.7 * rewrite_vector + 0.3 * caption_vector` | Strong inexpensive reference |
| History mean | Normalize the mean of rewrite vectors from state 0 through the current state | Does preserving earlier descriptions reduce drift? |
| History plus anchor | Normalize `0.7 * normalized_history_mean + 0.3 * caption` | Does history add value beyond the caption anchor? |
| EMA plus anchor | Prefix mean with decay 0.5, normalized, then the same 0.7/0.3 anchor | Does favouring recent descriptions preserve useful updates? |
| Caption plus raw Q/A | Normalize `caption + 0.5 * mean_QA_so_far` | Diagnostic without the generative rewriter |
| Rewrite plus raw Q/A | Normalize `0.7 * rewrite + 0.3 * caption + 0.25 * mean_QA_so_far` | Does separately represented dialogue complement the rewrite? |

The implemented first screen embeds each actual question followed by its actual
answer, with no filtering or inferred additions. These are raw Q/A vectors, not
extracted positive facts. This is a cheap diagnostic for whether separate dialogue
representations are useful. A later fact-extraction experiment must explicitly
audit uncertainty, negation and factual correctness; an automated filter alone
does not establish a confirmed fact. Report every screened method.

Reproduce the local work with:

```bash
.venv/bin/python scripts/analyze_saved_live.py
.venv/bin/python scripts/run_local_replay.py --limit 2 --bootstrap 1000
.venv/bin/python scripts/run_local_replay.py
```

The first command needs no models. The replay commands use only local pinned
weights, run on CPU, and fail if rewrite-only ranks do not match the saved runs.
Outputs go to fresh `runs/local_analysis/` and `runs/local_replay/` folders.

If the local model files are unavailable, complete Stage 1 and record the missing
prerequisite. Do not silently download a replacement model or change its revision.
If CPU encoding is slow, cache text vectors with full model, tokenizer, query and
ordering identities; the 50k image vectors do not need re-encoding.

Acceptance checks:

- [x] Rewrite-only rescoring reproduces the saved ranks, with every discrepancy
  explained before new-method metrics are interpreted.
- [x] All scoring uses the same deterministic manifest-index tie convention.
- [x] A callback cannot use future answers, target IDs or measured ranks to choose
  its output.
- [x] A cached embedding mismatch fails closed.
- [x] Results are labelled retrospective screening on existing conversations.

These experiments can establish a scoring improvement for a fixed conversation.
They cannot establish improvement when the changed ranking steers the next
question. That requires Stage 4.

## Stage 3 — readiness work before cloud inference

These are small correctness and reproducibility changes, not a redesign of the
retriever.

- [ ] Resolve ES-EIG's current reporting mismatch: its live loop displays a
  caption-mixed ranking, while its generic evaluation callback returns the
  rewrite alone. Choose one official display/ranking policy; export both scores
  with unambiguous names when needed.
- [ ] Pin the vision observer revision. Include image content, model revision,
  prompt, answer options, generation settings and preprocessing in cache keys.
- [ ] Preserve offline/download/archive settings for candidate-image probes.
- [ ] Assert baseline parity rather than printing a reference number.
- [ ] Add target-swap decision-invariance checks for the ES-EIG path. Target-aware
  coverage, rank and observer-agreement diagnostics must never affect decisions.
- [ ] Check observer option-token scoring and answer interpretation on real
  examples; scripted-model tests do not establish calibration.
- [ ] Check whether the ES-EIG prior, already based on an answer-informed rewrite,
  overcounts evidence when past-answer likelihoods are multiplied again.
- [ ] Log actual text calls, tokens, observer passes, model transfers, memory and
  elapsed time. Do not budget from a nominal number of agents alone.
- [ ] Install the live extras, run the appropriate tests, validate the frozen
  cache and save the complete environment/configuration identity.

## Stage 4 — GPU smoke run and development pilot

1. **Five development targets, all ten questions:** verify checkpoints, resume,
   model placement, ranking parity, option scoring and complete output. Choose
   these targets without inspecting new method outcomes.
2. **Thirty development targets:** inspect real question quality, answer
   interpretation, candidate coverage, proposal diversity and runtime. Existing
   development IDs can be reused; never promote these IDs into the final cohort.
3. Freeze methods, prompts, weights, seed policy, target manifest, primary
   comparison and analysis before starting the main cohort.

The smoke run is a plumbing and timing gate. The development pilot is a method
design step. Neither is evidence of an improvement on the final cohort. Do not
set arbitrary quality thresholds after looking at the pilot, and do not advance
an uncalibrated observer simply because its retrieval score looks promising.

## Stage 5 — controlled live experiment

Use one shared information-state, answerer, rewriter, caption anchor and official
ranking policy in every cell. Changing from a generated summary to a verbatim
question/answer record is a separate experiment.

| Question pool | PlugIR KL selector | Expected-information-gain selector |
|---|---|---|
| Single proposer | Control | Selector contribution |
| Evidence-split proposers | Pool contribution | Combined method |

Match the single proposer's generation allowance to the evidence-split panel and
log actual consumption. Questions per user, images displayed, generation tokens,
candidate observations and GPU-seconds are different budgets; report them
separately. Where feasible, compute both selection scores over the same proposal
pool so the comparison does not also alter generation. A random selector is a
useful development sanity control.

Evidence-split agents receive different candidate evidence; roles sharing one
context test persona diversity. Critique adds computation and needs a matched
sampling/generation control before it can support an equal-compute claim.

Choose the final cohort size from the measured runtime and available budget.
About 300 new live-evaluation targets is a planning starting point, not a promise
of power. Use the development trajectories to estimate the paired-outcome
variance and report the smallest effect the chosen sample can resolve.

## Evaluation contract to freeze before the main run

**Primary comparison:** the preselected combined method versus the shared-policy
control. Other cells explain the mechanism and are secondary unless an explicit
multiple-comparison procedure is fixed in advance.

**Primary endpoint:** questions to first top-ten success. A state-0 success costs
zero questions; first success in state `t` costs `t`; no success through ten
questions is assigned eleven. Lower is better. This is a capped benchmark
quantity, not an uncensored estimate of how long a real user would search.

Report the paired change with a 95% bootstrap interval. A reduction has a negative
sign. Keep final Recall@10 and initial-success retention as key secondary
outcomes, and report the complete Recall/Hits curves, BRI and cost. Do not call a
cumulative-success gain a retention gain. Show the primary result for all targets
and the initially unsuccessful subgroup without selecting the subgroup after
observing outcomes.

Resample targets, preserving the entire paired trajectory. If several generation
seeds are run, document whether seeds are summarized separately or included in a
predefined hierarchical analysis; do not count each target/seed or each round as
an independent target. Use a fixed stopping rule and report failed/incomplete
runs and missingness. Do not stop when an interval first becomes favourable.

**Exposure policy:** the existing 119-target live study is now development
evidence. Saved-query aggregate results across all 2,064 targets have already been
viewed, so no subset can honestly be called wholly untouched. Freeze a new live
cohort by explicit image IDs, excluding targets used for live design, debugging
and pilot comparisons where possible. Keep an exposure log and describe final
claims as prospective live evaluation under this limitation.

## Secondary GPU work, after the main pipeline is stable

- **ITM confirmation:** retain the already selected depth/weight. Complete the
  732 report targets beyond the original 300-target pilot, reporting these new
  targets separately and the full 1,032-target result additionally. The pilot's
  approximate +2-point interval includes zero; it has not established a win.
- **Observer scale:** compare small and larger observers, such as 3B and 7B,
  inside the same agent. Keep the simulated user and text questioner fixed and
  report performance against inference cost.
- **Role/critique comparison:** integrate only after matching the authoritative
  record, proposal opportunity and ranking policy. Do not compare a verbatim-Q/A
  arm with a summary arm as though roles were the only difference.

More paraphrase generation, guessed-detail query expansion and a fresh 50k image
encoding are not priorities. Existing text-variant experiments have not beaten
the original search under equal display budgets.

## Compute and artifacts

Historical L4 throughput was approximately **8 minutes per target for live
PlugIR** and **12 minutes for agent v2**. At those rates a 300-target paired run
is roughly **100 GPU-hours**, before extra seeds or additional methods. This is a
historical estimate; newer hardware, model transfers and ES-EIG observation costs
can change it substantially. Time the five-target smoke run before requesting
or scheduling a larger allocation. No cloud machine is provisioned by this plan.

Each run should retain:

- A target/exposure manifest and immutable method configuration.
- Model, source, input, cache and environment identities.
- Complete conversations, rejected proposals, decisions and checkpoints.
- Official displayed ranks and clearly named diagnostic ranks.
- Per-target/per-round metrics, paired intervals and subgroup summaries.
- Actual tokens, calls, image observations, timing and memory measurements.
- A short report distinguishing completed evidence, failures and next decisions.

Generated analysis belongs under fresh `runs/` subdirectories. Preserve historical
results. Commit source and documentation deliberately; do not commit model
weights, image archives, private configuration or existing ignored caches.
