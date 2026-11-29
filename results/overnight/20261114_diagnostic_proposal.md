# GPU diagnostics launched after the first overnight run

Status: completed, verified through Chrome SSH at 18:18 UTC. The orchestrator
finished at 18:06:13 UTC (1:06 p.m. Eastern), well before the eight-hour cap.
Both diagnostic stages exited zero. Headroom completed 20 states and 53 question
branches. Candidate verification had all 20 cases photo-eligible and produced
17 completed usable cases; its constraint stage retained 17 cases. The verifier
logged 420 new batches and 840 image passes. Report metrics were subsequently
read through Chrome SSH; see `20261114_diagnostic_results.md`. Verification
reduced top-ten success from 11/17 with fusion_mix to 10/17. Oracle question
selection produced zero additional first top-ten hits. Raw paired-case outcomes
and the detailed extraction errors still require retrieval.

- Remote run: `/home/bilal/IR-plugir/runs/diagnostics/20261114T174617885894Z`.
- Orchestrator PID: `4319`; first headroom child PID: `4322`.
- Started: `2026-11-14T17:47:21.867697+00:00` (12:47 p.m. Eastern).
- Finished: `2026-11-14T18:06:13.582600+00:00` (1:06 p.m. Eastern).
- Runtime limit: approximately 8:47 p.m. Eastern, with checkpoint grace.
- Detached log: `/tmp/ir-diagnostics-34d6c05a72fd-run.log`.
- Detached PID file: `/tmp/ir-diagnostics-34d6c05a72fd-run.pid`.

Preflight initially found 68 missing candidate photos, leaving only two
verification cases eligible. All 68 public COCO photos were downloaded locally
through the dataset's HTTPS S3 object endpoint, transferred, checked by SHA-256
and JPEG validation, and imported without overwriting differing existing data.
The final check reported zero remaining missing photos and twenty photo-ready
cases. Their exact bytes and source URLs are recorded on the VM in
`image_repair_manifest.json` under this run. Model inference remains offline.

## Workload

Use completed KL conversations from the previous VM run:
`/home/bilal/IR-plugir/runs/overnight/20261114T062123603998Z`.

Select twenty distinct development targets by sorted target ID, with one state
per target and question rounds cycling 1, 3, 5. This selection does not use target
ranks. These are already exposed development data.

1. **Question-pool headroom:** replay the original selected question, answer and
   rewrite, requiring exact historical parity; evaluate up to three other saved
   question proposals from the same historical prefix. At most eighty branches
   including twenty selected controls. Known target pixels are used only through
   the simulated-user channel for this explicitly offline oracle diagnostic.
   Report selected versus oracle-best one-step rank, newly successful cases,
   proposal availability and actual inference cost. A failed control stops this
   stage rather than producing an invalid historical comparison.
2. **Candidate verification:** use the same twenty distinct targets and selected
   states, including answers through that state. Extract up to four constraints
   with verbatim answer provenance; check twenty candidate photos selected from
   a fixed top-fifty fusion pool. Compare rewrite, fusion_mix, pool_rewrite and
   fusion_verification; every method displays ten images. Generated YES/NO/UNKNOWN
   judgments produce a fixed soft score adjustment of 0.01, not calibrated
   confidence. Preserve unobserved scores and the complete candidate ranking.
   Report missing-photo/extraction attrition and pool/observed coverage. No new
   user questions are asked in this stage.

The second test compares equal displayed-image counts, while adding paid
candidate observation. Its measured inference cost remains a separate outcome.
Neither diagnostic establishes a full live reduction in user turns.

## Execution and validation

- Existing VM: `dl-gpu2-us-central1-c`, `utility-tempo-512916-r8`, `us-central1-c`.
- Existing pinned Qwen3-4B and BLIP2 answerer; the cached observer snapshot is
  resolved to an immutable revision and recorded in each diagnostic identity.
- Offline model inference: no model installation or model downloads. Missing
  public candidate JPEGs required an additional data preparation step.
- Source snapshot, fresh outputs, input dialogue hashes, model/cache identities
  and atomic checkpoints. Historical results and live source are preserved.
- Shared GPU lock and busy-process guard; never interrupt an unrelated job.
- Eight-hour inference cap, first stage limited to at most four hours, remaining
  time available to verification; finish early when both complete.
- Thirty-second checkpoint grace on deadline; VM remains on afterward.
- Preparation validates both workers before inference. Runtime model/input
  identities are recorded again; preflight and inference use separate output
  directories. The orchestrator asserts input-dialogue hashes and source hashes
  still match the prepared study.
- Eighteen meaningful local checks passed across worker invariants, snapshot
  integrity and deadline interruption; the full local suite passed all 67 tests,
  and all three scripts compile. Both VM preflights passed and inference
  checkpoints were subsequently observed.

## Payload

Local archive: `/tmp/agentir-diagnostic-payload.tar.gz`, 15,605 bytes.
SHA-256: `34d6c05a72fd652ba21c665ca3ae09265bea53a314d87064c7b6a13c1ab3a876`.

| File | SHA-256 |
| --- | --- |
| overnight_diagnostics.py | 9a47fc193e4d0c920942dd9ce108d5703e741f9ee975c6d334ecf4821bd3f1ec |
| question_headroom.py | 22ec95c6f1383a58b0d571330edff3284de2ed6d932c076921202528408adc32 |
| candidate_verification.py | 2e0b42534176439e2842bf8c148c29ddade7fec50095c5083f151b9f37eda4fb |

Image archive: `/tmp/agentir-candidate-photos.tar.gz`, 68 images, 11,184,132 bytes.
SHA-256: `33b3157f7b7c898b35b84c758219b54422a4753fe0a9e18219087e75b49d034e`.

This is an immediate bounded run, not a recurring automation. Update progress
only after reading actual remote checkpoints; this document does not monitor
the VM automatically.
