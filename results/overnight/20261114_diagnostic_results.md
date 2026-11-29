# Diagnostic results, 14 November 2026

The finite diagnostic queue completed in 18 minutes 52 seconds, from
12:47:21 p.m. to 1:06:13 p.m. Eastern. Eight hours was its maximum runtime,
not a queue sized to run overnight. Both stages exited normally. This did
not fulfill the requested overnight workload.

Remote run: `/home/bilal/IR-plugir/runs/diagnostics/20261114T174617885894Z`.
The following values were read directly from its two JSON reports through
Chrome SSH. This file is a transcription and interpretation, not a download
of the complete raw artifacts. No further inference job was launched while
retrieving these results. The VM remained running.

## Question-pool headroom

Source: `results/question_headroom/report.json` under the remote run.

| Measure | Result |
| --- | ---: |
| Distinct targets / completed cases | 20 / 20 |
| Total branches, including selected controls | 53 |
| Alternative branches | 33 |
| Cases with more than one question | 16 |
| Mean log-rank improvement of oracle over selected question | 0.12475648948514365 |
| Cases never previously in the top ten | 4 |
| New top-ten hits from selected questions | 0 |
| New top-ten hits from oracle-best questions | 0 |

The oracle selects the best resulting target rank, including the original
selected question. Consequently, its rank improvement is nonnegative by
construction. Some rank improvement exists in aggregate, but it generated
no additional first top-ten success. Only four cases could yield a new
discovery because the other sixteen had already exposed the target in a
previous display. This is a small, mostly already-successful development
sample. It does not establish a useful online question selector or fewer
user turns, and it does not rule out better questions on genuinely hard
trajectories.

## Candidate verification

Source: `results/candidate_verification/report.json` under the remote run.
All methods are compared on the same seventeen completed cases, with ten
displayed images per method.

| Method | Target in top ten | Recall@10 |
| --- | ---: | ---: |
| Rewrite | 10/17 | 58.82% |
| fusion_mix | 11/17 | 64.71% |
| Fusion pool reordered by rewrite | 10/17 | 58.82% |
| fusion_mix + candidate verification | 10/17 | 58.82% |

The verifier's fixed 0.01 soft adjustment has a net loss of one top-ten
success versus fusion_mix, or 5.88 percentage points. Aggregate totals do
not identify the paired gains and losses, or imply identical successful
targets for methods with equal totals. This pilot does not support scaling
the current verification configuration unchanged.

All twenty planned cases were photo-eligible. Three failed constraint
extraction and were excluded from the reported comparison (15% attrition):

- `59df2fa1ad2af0083689`
- `689b2ca921477472608f`
- `3d6636921baf78a6b210`

The report labels these `extraction_failed`; their detailed errors and raw
model replies have not yet been retrieved. Do not attribute them to missing
photos. Among the seventeen completed cases, fifteen targets were in the
fixed top-fifty fusion pool and eleven were among observed candidates;
two cases had no active constraints. The observer recorded 420 new batches
and 840 image passes. These counts include repeated observations for
different constraints, not 840 distinct candidate images.

## What to do next

Neither diagnostic demonstrates fewer user turns. Retain fusion_mix as the
comparison method. Before another GPU night, retrieve the per-case artifacts
to inspect the verifier's paired changes, constraint failures, and answer
fidelity; include fusion fallback for failed extractions in an all-twenty
analysis. Do not claim that fallback result until calculated.

The next substantive experiment should complete the existing fact-fusion
study on full saved development trajectories, comparing rewrite, fusion_mix,
and provenance-checked extracted facts. Evaluate first top-ten hit, retention,
final Recall@10, and processing cost by target. This can assess whether
preserving explicit answers is more useful than the current verifier.
Replay results still require a later live paired test before a causal
turn-reduction claim. A larger runner and a timed shard are needed before
promising an overnight duration; the current diagnostic scripts cap at
twenty states and do not schedule additional experiments automatically.
