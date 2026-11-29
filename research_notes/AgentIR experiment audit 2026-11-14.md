# AgentIR completed-experiment audit (read-only source audit, 2026-11-14)

Roots:
- A = /Users/test/Desktop/Deep Learning Final Project/IR-experiments
- B = /Users/test/Desktop/Deep Learning Final Project/IR-plugir (read only)

All main experiments use 50,000 frozen BLIP image vectors. A saved-dialogue evaluation is not evidence that a new question policy works live. These cohort sizes and protocols differ; do not compare table entries as a leaderboard.

## Completed evidence matrix

| Experiment | Cohort and protocol | Main result | Implication / exact source |
|---|---|---|---|
| Baselines | 2,064 targets, caption + 10 saved turns | Caption R10 71.1%; raw human VisDial R10 59.4%, H10 85.0%; supplied PlugIR R10 74.3%, H10 91.5% | Raw VisDial is ChatIR-style input, not a reproduction of the trained ChatIR model. Authors' PlugIR queries use different conversations. A/results/README.md; A/results/baseline/final_metrics.csv |
| Five caption paraphrases | All 2,064, round0; Qwen3:4b via Ollama | Original R10 71.12; mean embedding71.17; RRF70.69; confidence choice69.96; consensus70.54; target-aware best-of-original+5 oracle77.37 | Ordinary multi-query generation/fusion already tested; oracle is inadmissible as a deployable method. A/results/paraphrase/summary.csv |
| Query subject/focus/split/details/mix | 100-target pilot, then500-target screen; caption-only | 500 original73.8; max-score merges paraphrase72.6,focus69.4,split67.6,details67.6,mix68.0; mean-score73.8,67.4,70.4,63.4,67.8. Pool recall80-ish is below equal-image-count original controls81.4–89.8 | More photos confounds oracle pool improvements. A/runs/strategies/20261103T034542Z/summary.csv. Full paraphrase2064 maxmerge70.49 vs71.12, pooloracle77.37 vs equal-countcontrol78.10 in A/runs/strategies/20261102T193940Z/report.json |
| PRF, hub correction, temporal/caption/turn fusion | Saved queries;1032 tune +1032 report | Caption PRF71.03->71.80 (+.78 CI[-.29,1.84]); hub71.61 (+.58 CI[-.48,1.65]). SavedPlugIR75.39;PRF75.29;hub75.87. Caption blend84.79 (H10 falls91.57->90.21; BRI worsens.746->.829); rollingavg83.33 (H88.76,BRI.867); separate turns76.94 (H92.15,BRI.725) | Caption anchoring/history/PRF/hubness/separate-turn embeddings are already tested. A/runs/ranking/20261104T030905Z/report.json and runner_snapshot.py |
| BLIP image-text matching reranker | Caption queries,100 tune/300 report; depths20/50/100,weights0..1 | Chosen depth50 fullITM R10 74.33->76.33, difference2pp CI[-.67,5], wins12/losses6 | A useful diagnostic but not a clear established gain; already tried reranking. A/runs/rerank/20261104T064423Z/report.json |
| Reserved caption/PlugIR slots, shortening, negative-answer handling | Saved queries,1032 report, settings chosen on same1032 tune split | PlugIR75.39/H91.57; fixedcaptionmix82.95/H91.76; reservedslots84.40/H90.79; shortquery84.21/H90.41; rolling+caption84.21/H90.41. Separate human turns: caption71.03/H71.03; allturns74.52/H79.17; drop-no75.87/H81.30; subtract-question-for-no76.74/H82.46 | Naive negation vectors and permanent slots already explored, but structured candidate likelihood updates would be distinct. A/runs/replay/20261104T133943Z/summary.csv; A/replay_experiments.py. Reserved ranks are binary1/11, not full ranks, so onlyR10/H10 valid |
| Early independent live loop without candidate conditioning | 30 pilot,100 random targets,10rounds; Qwen3:4b +Qwen2.5VL:3b | 100 caption67;raw64/H81;rewrite70/H85;captionmix.3 74/H85 (+4pp CI[1,8]);BRI1.069->1.100 | This is separate from later unchanged authors' PlugIR wrapper; do not merge. A/runs/live/20261104T135042Z/report.json. BLIP2 variant only3 easytargets =smoke, not substantive |
| Extra searches on live conversations | 30 PlugIR conversations, k6 details/focus/split; posthoc display-only | Original63.3; merged R10 max56.7/60/53.3, mean56.7/53.3/56.7; best pool63.3–73.3, equal-countoriginal83.3 | Multiquery external search tried and failed fair exposure control. B/results/extra_search_strategies/summary.csv; B/results/live_experiments/README.md |
| Agentv1 guessed-answer probe split | 30 development targets, full live loop | R10 PlugIR63.3 vsagent50; diff-13.3 CI[-30,3.3]; H83.3vs80 | Hypothetical answer diversity does not establish useful real answers. Few distinct proposals, guessed colors generic; BLIP2answererrors. B/results/agent_probe_split/README.md |
| Agentv2 vision answers on top20, highest entropy | 119 formerlyfresh targets31–149, full live loop | PlugIRR10 62.2/H80.7;agent59.7/H78.2;R10diff-2.5 CI[-10.1,5];agent1.5xslower~12vs8min/L4target | Top20 entropy-only already tested. Prospective split now examined, so reuse=development. 120planned,119because billing stopped, not optional stopping. B/results/agent_v2_vlm_probe/README.md and per_target_ranks.csv |
| Captionmix on119 live histories | Exact display rescoring;2618ranks reproduced | PlugIR62.2->68.1;agent59.7->66.4;HPlugIR80.7->79.8,agent78.2unchanged | Same questions/answers; no prospective policy test. B/results/agent_v2_vlm_probe/summary.json |
| Model-free119 trajectory audit | No new calls; exact paired targets |85 initiallytop10,34hard. PlugIRmix retains78vs71 initialeasyfinal;hardfinal3both,ever10mixvs11. Agentmix retains76vs68;hardfinal3both,ever8both. PlugIRcappedfirsthit2.395->2.462,BRI1.177->1.200 | This directly isolates119fusiongainas easy retention. A/runs/local_analysis/20261114T052757095830Z/summary.json |
| Sevenfixed displays on119 live histories | CPU,4253textqueries,2618exactranks, no parameter sweep | PlugIR historymix72.3vscaptionmix68.1 butquestions2.647vs2.462,BRI1.285vs1.200. Agenthistorymix73.9vs66.4 butfirsthitdifference-.143 CI[-.420,.059],BRI+.075 CI[.032,.121]. RawQA andEMA no clearfirsthitgain | RawQA fusion is not extractedfacts; all newlyscreened firsthitCIs cross0 vscaptionmix. A/results/local_replay/README.md; A/runs/local_replay/20261114T053009862252Z/report.json |
| Overnight KL/random selector control |26 matched developmenttargets;27KL+26random completed;10rounds | KLrewriteR10 57.69/H80.77/questions2.4615;random57.69/H84.62/questions2.6154. KLfusion65.38/H80.77/questions2.5385,BRI1.4376vs1.3655. 572rewrite ranks exactlymatched (286perarm). DiffKLfusionR10+7.69 CI[0,19.23] | Final gain preliminary; equalH counts alone cannotprove retention. No clearKL advantage. Generationdeadline,notinferenceerror, interruptedrandomtarget27. A/results/overnight/20261114_results.md |

## Important qualitative diagnostics

Model-free reanalysis: normalized exact repeated questions249/1190 PlugIR (20.9%),240/1190 agent (20.2%); proposed distinct questions2.463/2.413 average. Singleuniquequestion299/1190 (25.1%) PlugIR and257/1190 (21.6%) agent. This suggests question generation/diversity bottleneck before selector sophistication.

The old README calls >=7wordanswers 'non-answers' around43%. This is an unvalidated heuristic; do not treat as measured answer error rate. Model-free code explicitly warns about this. The 60-row manual audit CSV remains unlabeled. Need manual answer/rewrite fidelity labels before causal claims.

## Implemented / proposed, not locally validated as a completed comparative study

- B/src/agentir/es_eig.py: evidence-split panel (cluster,candidate,contrast,templates),semanticdedupe,gate+options,softbelief+otherbucket,vision optionlikelihoodEIG,not-visiblefilter,nonanswerblock,confirmed-positive rewrite,0.3captiondisplay. Code mentions25-targetpilot but local checkedresults/runs/vm_results contained no ES-EIG checkpoint/report export. Need retrieve actual VMpilot artifacts before claiming untested/existing result. Candidate-scoped EIG + answer handling already substantiallyimplemented.
- ES-EIG reporting mismatch explicit in prepare_es_eig_experiment: common evaluation uses generated_query_method (rewriteonly), saved target_rank iscaptionmix. Compare matching displays and enforce rank parity before study.
- ES-EIG observer identity currently [VLM_ID,VLM_MAX_PIXELS], not exactmodelrevision; revisit cacheprovenance.
- B/fact_fusion.py: preregisteredNov12code extractspositive3–8wordfacts with Qwen3-4B, skipsNONE/nonanswers/negation, scoresfacts_only,rewrite_facts,facts_RRF,history_mean vscaptionmix on119 live histories. No local results/fact_fusion output found. Thus finishing structuredfactsstudy is newevidence, not a whollynew algorithm proposal.
- B/agent_pilot.log is early CPU Qwenloadfailure; B/pilot.log is completed1target3states all100%=smoke only.

## Recommendation boundary for root synthesis

Do not propose plain entropyontop20, paraphrase/focus/split, genericcaptionhistoryfusion, PRF/hubcorrection,BLIPITM,naivenegativevectors,orreservedslots as untouched new methods. These can be controls or ablations.

Highest-value differences from existing evidence: causal component audit of answerer/rewriter; complete extracted-fact comparison; calibrated/noisy answer likelihood and supportcoverage-aware utility (rather than unweighted entropy); diverse candidateproposals ablated separately; an actual ask/search/verify policy with strict10imageexposure andcostaccounting. ES-EIGcombination must be decomposed; changingallcomponentsatonce would notdiagnosewhyithelps/fails.

## Branch-by-branch reconciliation after the multi-agent proposal

Scope: all six remote branch heads were checked with `git ls-remote --heads
origin` on November 14 and matched the available origin tracking refs. All eight
local branches, both worktrees, ignored local result directories and the Matan
export were inspected. No branch checkout, reset or experiment launch was made.
This does not inspect ignored output directories on Leo's machine or recover
the missing ES-EIG VM pilot. Absence of a shared artifact is not proof a run
never happened.

| Branch / snapshot | What it contributes | Evidence status |
| --- | --- | --- |
| `origin/main` `8edbe87`; `paraphrase-experiment` `c2ee157` | Shared evaluation and baseline/paraphrase study; these two refs have the same tree. Local `main` `6629e92` is older. | Saved baseline and 2,064-target paraphrase results; no independent main-branch replication. |
| `origin/arnav_rephrasing` `2cf1888` | Adds `strategy_experiment.py` and `fusion_experiment.py`. | No new committed results. Local strategy outputs use a materially different saved runner; attribute them to that snapshot. No local `runs/fusion` output found for the branch's fusion settings. |
| `agent-probe-split` / origin `18e9b80` | Qwen guesses answers, searches each hypothetical branch, chooses by soft-vote mutual information. | 30-target live Agent v1 study; final R@10 50 vs 63.3 for PlugIR. |
| Local `matan-strategies-live` `cba6b91` | Adds details/focus/split search variants on completed conversations. | 30-history display study; merged final ten underperform and larger unions lose to equal-exposure controls. |
| Local `agent-v2-vlm-probe` `7ce0232` | Candidate-image observer; highest answer entropy over top twenty. | 119 matched live targets; no demonstrated quality gain, about 1.5x runtime. |
| `origin/live-results-agent-v2-and-caption-mix` `51be832` | Exports v1/v2, extra-search and caption-mix evidence. | These are the same studies above, not additional replications. |
| Local `es-eig-agent` HEAD `51be832`, with uncommitted work | ES-EIG and fact fusion, modified runner/model code. | Committed tree equals live-results. ES-EIG/fact-fusion code is untracked; no local comparative outputs found. Code references a prior 25-target pilot. |
| Local Leo `plugir_setup` `c83d937` | Role-specific rewrites, separate retrieval evidence, one question per role, optional critique, up to forty calls. | Earlier development implementation. No shared multi-agent quality result found. |
| Latest Leo `origin/plugir_setup` `2608ecb` | Shared evidence, three specialist batches, combined filter, minimum KL, audited neutral rewrite. | Active runner is two selected cases, five Q/A rounds, critique off. No committed multi-agent quality result found. |

The probe, Matan, v2 and live-results refs are a linear development chain. The
`Matan update Nov 9` folder duplicates the 119-target and 30-history exports.
Counting branches or exports as independent experiments would overstate evidence.

### Current Leo implementation versus the local ES-EIG implementation

Sources for Leo are pinned to [2608ecb](https://github.com/lcambisaca/IR-experiments/tree/2608ecb2e370f3bdc9f323659ec55d17d59c2cee),
especially `AGENT_EXPERIMENT.md`, `src/agentir/multi_agent.py`, `agent_prompts.py`
and `run_evaluation.py`. Local ES-EIG source is `B/src/agentir/es_eig.py`.

| Component | Latest active Leo | Local ES-EIG |
| --- | --- | --- |
| Proposers | Generalist, attributes, relations | Cluster, likely-candidate, contrast, plus templates |
| Evidence | Same neutral query, record, pool and ten representative captions for every role | Different candidate views per proposer; confirmed dialogue is shared |
| Proposal budget | Up to five per role, fifteen before filtering | Bounded combined panel; current max gated twelve |
| Candidate-image observation | None | Qwen2.5-VL option likelihoods on twenty candidates within top thirty |
| Selector | Original minimum KL | History-dependent Bayesian EIG, with yes/no penalty |
| Memory / rewriting | Actual caption + asked Q/A; one neutral rewrite and fallible fidelity audit | Interpreted outcomes, non-answer blocking, positive facts in rewrite, negatives in belief |
| Official display | Neutral rewrite, no fusion | 0.7 rewrite + 0.3 original caption |
| Critique | Retained as optional phase two, disabled in active runner | No peer debate |
| Hypothetical downstream update/retrieval | Absent | Absent: option likelihood/EIG is not an actual answer-to-rewrite-to-retrieval rollout |

Leo's active budget is six Qwen calls per answered round: three proposal batches,
one combined filter, one rewrite and one fidelity audit. Earlier descriptions of
forty calls and enabled critique are stale for the active runner. His selected
cake and giraffe cases have documented CPU starting ranks 9 and 89; two chosen
development examples cannot establish a benchmark improvement. The documented
92 passing/3 skipped Windows CPU checks are workflow tests, not retrieval results.

The latest branch also retains `shared_evidence.py` and
`run_shared_development.py`, with neutral-three / specialist / specialist-plus-
critique conditions, literal caption partitions, record-only answerability and
presupposition checks. Its official query is verbatim caption + asked Q/A, not
the active neutral rewrite. `TESTING.md` calls that path abandoned and says its
twelve tests were removed. Its three default examples already started at rank
one. The comparison design exists in code; no comparative quality result was
found. It must not be described as either a new proposal or a failed benchmark.

The last conversational proposal (overview/candidate/contrast) duplicates local
ES-EIG's already implemented proposers. A useful new experiment is a controlled
component comparison, not implementing that architecture again.

### Recomputed discovery versus retention

Independent standard-library recomputation from
`B/results/agent_v2_vlm_probe/per_target_ranks.csv`, all 119 common targets:

| Method | Final top ten | Ever top ten | Initially successful retained at final | Initially difficult discovered ever |
| --- | ---: | ---: | ---: | ---: |
| PlugIR | 74/119 | 96/119 | 71/85 | 11/34 |
| PlugIR + caption mix | 81/119 | 95/119 | 78/85 | 10/34 |
| Agent v2 | 71/119 | 93/119 | 68/85 | 8/34 |
| Agent v2 + caption mix | 79/119 | 93/119 | 76/85 | 8/34 |

All seven additional final successes for PlugIR + mix come from retention of
initially successful targets; initially difficult final successes remain 3/34.
Capped first-hit questions are 2.395, 2.462, 2.597 and 2.605 respectively, where
initial success costs zero and failure costs eleven. Caption mix is useful
retention evidence, not demonstrated turn reduction. Source hashes, branch refs
and these recomputed counts are in
`A/runs/local_analysis/branch_audit_20261114.json`.

Latest GPU diagnostic additions: the twenty-state old-pool oracle evaluated 53
branches and added zero new first top-ten hits; only four prefixes had never
previously succeeded. The verifier completed seventeen of twenty photo-ready
states: fusion_mix 11/17 versus verification 10/17, with three extraction failures
excluded. These are small development diagnostics, not full live policies. See
`A/results/overnight/20261114_diagnostic_results.md`.

### Findings that should constrain the next test

- Generic paraphrase/query fan-out, max/mean/RRF merging and broader display
  unions have not produced a fair, useful new-discovery result.
- Agent v1's guessed-answer probes were worse in the small sample; its interval
  crosses zero. Agent v2 entropy added cost without a demonstrated gain. Neither
  establishes that all candidate-grounded lookahead is ineffective.
- Minimum KL versus random on the 26-target overnight comparison has no clear
  efficiency separation. It is a control, not a proven best selector.
- History mixing and permanent caption slots can improve final recall while
  worsening ever-hit/first-hit behavior. Final Recall@10 alone misses the goal.
- Candidate verification's fixed current setting did not improve the pilot.
  Exact extraction failures and paired per-case changes still need retrieval.
- PRF/hub correction have no clear gain; the ITM 300-report-target signal is
  inconclusive (+2 points, interval -0.67 to +5), not a new untouched method.
- No shared artifacts establish whether Leo's current specialists, critique,
  local ES-EIG, Arnav's added fusion settings, fact fusion, CLIP+BLIP ensemble or
  the intended larger ITM follow-up improve quality. These are missing outcomes,
  not measured failures. The 43% long-answer proxy is not a validated answer
  error rate; the answerer/rewriter attribution remains unresolved.

### Revised next experiments

1. **Recover and harmonize evidence first.** Retrieve the referenced ES-EIG
   25-target pilot and Leo's ignored GPU outputs if available. Fix ES-EIG's
   rewrite-only common-evaluator versus caption-mixed display mismatch; pin
   observer/image/preprocessing cache identities; check target-independent
   decisions and possible history double counting. Audit a fixed trace sample
   for answer fidelity and rewrite additions/omissions rather than using answer
   length as a correctness label. This is preparation, not another full-system
   run.
2. **Isolate proposer organization.** On fixed development prefixes before first
   success, compare a repeatedly sampled generalist, Leo's shared-evidence
   specialists, and ES-EIG's evidence-split proposers. Match the union of available
   candidate evidence, calls/tokens, maximum proposals, common gate, state update,
   answerer, KL selector and displayed scoring. If evidence allocation changes
   what is inspected, either match the inspection budget or report that difference.
   Apply the same faithful state policy to all arms; changing it only for one
   condition confounds the result. Use a random selector as a diagnostic control.
   Offline oracle answer branches can measure pool headroom, but must remain
   evaluator-only and cannot establish a deployed selector's gain.
3. **Test the selector separately.** On the same expanded pool and belief support,
   compare KL, existing EIG and bounded retrieval-aware utility. The extension
   simulates the actual hypothetical answer interpretation/state update and
   rewrite, searches the fixed fifty-thousand-image index, and estimates posterior
   mass in the next top ten, particularly images never previously displayed.
   Agent v1 already ran guessed-answer searches; novelty here is the downstream
   pipeline and discovery objective, not merely searching hypothetical answers.
   Calibrate against realized gains, preserve unknown/outside mass and never use
   the true target or future real answer in selection.
4. **Complete representation evidence as a separate study.** Finish existing fact
   fusion on saved trajectories, comparing rewrite, caption mix and extracted
   facts. Keep this separate from proposer changes. The current fact script
   drops negated phrases; any explicit-negative ledger extension needs its own
   candidate-side test rather than naive negative text embeddings.

Start with about thirty distinct unresolved development states and a timed live
shard. Then freeze a primary comparison for new target trajectories, with the
number of complete paired blocks determined from measured throughput and an
eight-hour cap. Do not promise a target count or duration from the old runtime.
Primary outcome: capped questions to first top-ten success; report success by
turns 1/3/5/10, initially difficult discovery, initial-success retention, final
recall, failures and actual model/inspection/GPU cost. Previously inspected
119-target histories are development data. A live test must generate fresh
answers for its own questions; saved answers to other questions are not substitutes.
