# Matched proposer experiment — 14 November 2026

Status: implementation and upload bundle prepared; all 90 local checks pass.
Chrome SSH verified the VM running, no GPU compute processes, and access to the
existing project environment. Upload is pending a browser-focus handoff: the
native file picker did not open under automation. **No new GPU inference job has
launched.** Record the actual remote run, process, start time, checkpoint and
deadline only after observing them.

Prepared archive: `/tmp/agentir-matched-proposers.tar.gz`, 9,716,881 bytes.
SHA-256: `947f0990588c1f646ce661b71470f83169b29dedb04ca653f34c50c793f303e2`.
It contains the pinned sources, target manifest, protocol and sixty existing
public target JPEGs. All sixty-seven payload-file checksums were verified.
The archive contains the pre-launch protocol copy; this local status entry is
an execution record added afterward.

## Question

Does question specialization or allocation of candidate evidence help us find
the target in fewer user questions, beyond repeatedly sampling a generalist?
This is a controlled adaptation of existing code, not a new implementation of
the full Leo or ES-EIG systems.

## Three conditions

| Arm | Three independent proposal calls | Evidence per call |
| --- | --- | --- |
| `generalist_shared` | Full/generalist prompt in three distinct sample slots | Same common bank in all three calls |
| `specialist_shared` | Full, attributes, relations | Same common bank in all three calls |
| `specialist_split` | The same full, attributes, relations prompts | Full: common bank; attributes: its six highest-ranked members; relations: its three closest nonoverlapping pairs |

The common bank consists of up to ten representative captions obtained by the
same original PlugIR clustering helper. The split condition chooses within that
bank, never from extra candidate images. Every arm therefore has the same union
of available candidate evidence at the same prefix. Smaller banks yield smaller
views; no missing evidence is invented. The split condition tests evidence-view
allocation while retaining the specialist prompts, rather than changing both at
once. Its pair view contains the selected candidates' captions.

Each call may produce at most two questions: six proposals before common
filtering. Sample slots distinguish the generalist's calls and seeds; no proposer
sees another proposer's output before the pool is complete. Equal call and
question ceilings do not imply identical token or GPU cost, which must be logged.

The primary contrasts are specialists minus generalist, and split minus shared
specialists. The first tests role specialization; the second tests view
allocation. Full ES-EIG's VLM observer, EIG, Bayesian memory and templates are
not added in this experiment. Peer critique is not enabled.

## Fixed pipeline

- Reuse the prompts, common role-blind batch filter, neutral rewrite and fidelity
  audit from Leo's commit `2608ecb2e370f3bdc9f323659ec55d17d59c2cee`, in an isolated
  source snapshot. The two-question limit differs from his five-question limit.
  Apply one common prompt correction to every arm: replace the claim that all
  agents receive identical captions with an instruction to use the candidate
  captions supplied in that request. Save the actual prompt pack and its hash.
- All arms use the same exact/history question-memory policy, candidate bank,
  original minimum-KL selector, Qwen3-4B model and BLIP-2 simulated-user answerer.
  Only the selected question receives a target-image answer.
- Each answered round has at most six Qwen calls: three proposals, a combined
  filter, neutral rewrite and fidelity audit. Proposal caps of 224 tokens and a
  filter cap of at most 384 fit the existing 512-token transport. All raw outputs,
  parsing/filter failures, tokens and timings are retained.
- Candidate extraction and KL use the common neutral rewrite in every arm.
  The original shrinking retrieval window is retained. User display uses
  `normalize(0.7 * embed(rewrite) + 0.3 * embed(initial_caption))` in every arm,
  scored directly against the fixed 50,000-image index. The exact displayed rank
  is authoritative for metrics; rewrite-only rank is a separate diagnostic.
- Maximum ten user questions and eleven recorded states, including the initial
  caption. Each display contains ten images. Questionless states do not invent
  answers or count as answered user questions.
- Observable caption, actual Q/A history, round and sample slot determine
  proposal sampling. Target names, historical ranks, stratum labels, pixels and
  future answers must not enter question-policy prompts or decisions. The
  simulated user and evaluator remain the target-aware components.
- Keep the existing pinned offline model environment. No retriever training,
  package upgrades, model downloads or cloud-access changes are part of this run.

## Fixed development cohort

Manifest: `scripts/gcp/matched_proposer_targets.json`, a JSON list of sixty
entries with `target`, `caption`, `stratum`, `historical_initial_rank`, `index`,
development-data status, selection rule and source hashes.

Selection was fixed before this experiment's inference:

1. Intersect all four methods in the existing 119-target rank CSV.
2. Sort target filenames within historical initial-rank strata.
3. Select the first thirty of thirty-four targets initially outside the top ten,
   and the first thirty of eighty-five initially in the top ten.
4. Interleave difficult/easy targets, difficult first. Rotate three-arm execution
   order by target index so every six-block prefix balances stratum and arm order.

Captions are the original caption strings from the matched baseline protocol.
They were checked against the exported live conversations and initial queries.
No saved future dialogue enters the new live experiment. These targets have
already been inspected and are development data, not a held-out evaluation.
Historical ranks choose the cohort only; newly measured initial ranks are logged
and checked separately rather than supplied to agents.

Manifest SHA-256:
`a77c3d9fafec13ec37694ee69c971c9090a745be0ee3fa404124f63ffa17fcec`.

Source SHA-256 values relative to the linked `IR-plugir` worktree:

| File | SHA-256 |
| --- | --- |
| `results/agent_v2_vlm_probe/per_target_ranks.csv` | `1716547e19e3ee0575cb4a075e7743195037a6a45a9197fe137016a9b84badc6` |
| `assets/protocol/baseline_matched.json` | `6db15734e21df441c932b84cf538ba660350e82dcb18e5d3ab8d0f99691cd210` |
| `results/live_experiments/conversations/plugir_qwen_targets_31_150.json` | `9afe1cffe1e12a8c48313c4dd4ccdd500f3a4112c71c30122ed949de94f0c397` |

## Execution and reporting

Preflight validates offline models, data, source identity, photos, common display
scoring and CUDA availability. A one-target, one-question smoke run checks all
three arms in a separate output namespace and is excluded from the main study.
Passing the smoke permits the fixed main queue; it does not permit prompt tuning
based on which method happens to improve that example.

Queue sixty complete three-arm target blocks under an eight-hour runtime cap,
with atomic round checkpoints and a short interruption grace. Sixty is a maximum
queue, not a completion or runtime promise. Record actual throughput from the
first full block and estimate likely completed blocks using observed time. The
queue must not be padded with repeated targets to consume a clock budget. Keep
the VM on after the process ends unless the user separately requests shutdown.
The fixed operational stop rule is two consecutive fully attempted target blocks
with at least one failed algorithm in each block. This detects repeated execution
problems; retrieval scores do not trigger early stopping or prompt changes.

Primary outcome is mean capped actual user questions to first displayed top-ten
success, with initial success costing zero and no observed success costing eleven.
Preserve an already observed first hit if an arm later fails. Report algorithm
failures explicitly and retain them in the planned comparison; do not silently
exclude difficult failures. Deadline-incomplete blocks are scheduling-censored
and must be counted and reported separately from algorithm failures. Also show a
valid-complete paired analysis so attrition is visible.

Report both strata separately, success by question budgets 1/3/5/10, final
Recall@10, initially successful retention, no-question/filter/fidelity failures,
question diversity, repeats, model calls, tokens and GPU time. Bootstrap complete
target blocks, preserving all arms together; intervals are exploratory. Identical
requests can reuse cached calls across arms: report logical calls/tokens separately
from new calls and actual study GPU time. Cached execution time is not an estimate
of each arm's standalone deployment latency. The balanced development cohort is
not population-weighted; its combined average must not be presented as a random
VisDial benchmark estimate. Any later claim requires a frozen live comparison on
new targets.

This experiment isolates proposer organization under a common downstream
pipeline. Selector EIG versus retrieval-aware rollouts and the unfinished
fact-fusion comparison remain separate later experiments.
