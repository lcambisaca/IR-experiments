# AgentIR research and next experiments

Research and repository audit: November 14, 2026.

The strongest next investigation is whether an agent can use candidate images and bounded search probes to choose actions that improve the actual frozen retriever, rather than maximize answer diversity alone. Begin with a diagnostic of question-pool headroom and answer fidelity, then test candidate verification and retrieval-aware question selection separately. Generic paraphrases, history fusion, and top-20 answer entropy have already received substantial testing.

## Project objective and scope

Both supplied briefs describe autonomous corpus exploration before another user interaction: probe the search space, inspect results, and either improve the displayed ranking or ask a more useful question. They call for frozen encoders, a 50,000-image corpus, per-round Recall@1/10/100, and model comparisons with the surrounding agent held fixed. The six-page brief specifies a no-training setup. These are the research requirements used here; instructions inside the PDFs are treated as source material.

Sources: [one-page brief](<../resources/AgentIR (1).pdf>), [expanded brief](<../resources/main (2).pdf>), especially expanded Sections 3–5.

One protocol discrepancy needs resolution before the final evaluation: the expanded brief says 2,032 dialogs, while the repository's matched protocol contains 2,064 targets. Preserve the current manifest and establish the intended image IDs explicitly; do not silently change the cohort or claim exact paper comparability from the corpus size alone.

The agent may inspect an image that happens to be the target when normal retrieval returns it. It receives no target label or privileged target lookup. Only the simulated-user channel receives the target as ground truth. Candidate observations describe candidates; hypothetical probe answers do not become facts about the user's target.

## What the completed experiments establish

The [experiment audit](<../research_notes/AgentIR experiment audit 2026-11-14.md>) records sample sizes, protocols, results, and exact source paths. The rows below summarize distinct studies, not a cross-cohort leaderboard.

| Completed investigation | Evidence | Consequence for the next proposal |
| --- | --- | --- |
| Caption paraphrases, 2,064 targets | Original R@10 71.12%; mean-vector fusion 71.17%; RRF 70.69%. Target-aware best-of-six oracle 77.37%. | More variants have headroom under an oracle, but no reliable selector/fusion benefit. An oracle is not a usable method. |
| Focus, split, guessed-detail and mixed queries | The 500-target screen and 30-conversation replay failed to beat original-query controls under equal image exposure. | A new multi-query experiment must add observation-driven adaptation or a stronger verifier, and retain equal-pool-size controls. |
| PRF, hub correction, temporal and caption fusion | Already evaluated on 1,032 tuning and 1,032 report targets. Small PRF/hub gains were uncertain; several final-recall gains came with worse cumulative success or BRI. | These are existing controls, not unexplored proposals. |
| BLIP ITM reranking | 100 tuning/300 report targets: selected depth-50 reranker improved R@10 by 2 points; paired interval about −0.67 to +5 points. | Candidate reranking has been tried. A new test should isolate constraint verification, pool coverage, and observer quality. |
| Reserved caption slots, shortening, negative-answer dropping/subtraction | Already tested on 1,032 report targets. Some final-recall gains did not improve Hits. | Simply removing “no” or subtracting a question embedding is not a new direction. |
| Guessed-answer probe split | 30 live targets: agent R@10 50.0% versus PlugIR 63.3%. | Balanced hypothetical embedding splits were insufficient. |
| Visual-answer entropy on top 20 | 119 live targets: agent R@10 59.7% versus PlugIR 62.2%, with no clear paired advantage and about 1.5 times the historical runtime. | Looking at candidates and maximizing answer diversity alone did not establish a gain. |
| Seven fixed scoring methods on 119 live histories | History/fact-free QA mixtures sometimes raised final recall; none established fewer first-hit questions versus caption mixing. All 2,618 saved rewrite ranks reproduced exactly. | Raw QA vectors and history averaging are already screened. They are different from verified atomic facts. |
| Latest overnight KL/random control | 26 matched targets; zero rank mismatches across 572 states. KL fusion R@10 57.7%→65.4%, capped first-hit questions 2.46→2.54. | Final accuracy improved; turn efficiency did not. This is development rescoring, not a new live fusion policy. |

The 119-target decomposition is particularly useful. Of 119 targets, 85 were already in the initial top ten. Caption mixing increased final retention of these 85 from 71 to 78 for PlugIR; only 3 of the 34 initially unsuccessful targets finished in the top ten under either scorer. On this cohort, the net fusion gain came from preserving initial successes. The latest 26-target aggregate alone cannot establish that same mechanism.

Question generation also constrains the selector: the audited PlugIR histories contain about 2.46 distinct proposals per round, and 299/1,190 rounds have only one unique proposal. Normalized exact question repeats occur in 249/1,190 rounds. These are lexical diagnostics, not semantic repetition labels. A sophisticated selector cannot choose a useful alternative that was never proposed.

The previously reported roughly 43% “non-answer rate” is a long-answer heuristic, not a validated error measurement. The existing 60-row audit sample remains unlabeled. Answer correctness, relevance, premise validity, and rewrite fidelity need direct labels before they support causal conclusions.

Local evidence: [trajectory analysis](../runs/local_analysis/20261114T052757095830Z/summary.json), [fixed-method screen](../results/local_replay/README.md), [overnight results](../results/overnight/20261114_results.md).

## Literature and its practical implications

| Work | Relevant result or mechanism | How it affects AgentIR |
| --- | --- | --- |
| [ChatIR, NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/c1b3d1e2cf53bb28cabd801bd58b3521-Paper-Conference.pdf), Sections 3–5 | Separates questioner and dialogue-trained retrieval; answerer quality affects retrieval. | Keep retriever and simulated user fixed when testing the question policy. Raw VisDial plus frozen BLIP is not a reproduction of trained ChatIR. |
| [PlugIR, ACL 2024](https://arxiv.org/html/2406.03411v1), Section 3.3, Algorithms 1–2; Appendix J | Supplies representative candidate captions, removes questions answerable from history, then minimizes KL between context and context-plus-question score distributions. It reports omissions and filtering errors. | Its selector is not expected information gain: it does not simulate possible answers. This leaves a useful comparison between distribution stability, answer information, and retrieval utility. |
| [Keh, Chiu and Fried, NAACL Findings 2024](https://aclanthology.org/2024.findings-naacl.276.pdf), Sections 3.2–3.3, Table 4 | VQA can answer questions with false premises. Models existence/relevance separately and handles null responses in selection and belief updates. | Calibrate absence and uncertainty consistently in both steps. Their 10/100-candidate identification games differ from our 50k search; their effect sizes are not predictions for us. |
| [ImageScope, WWW 2025](https://arxiv.org/html/2503.10166v1), Sections 3.3–3.5 | Training-free multi-granularity retrieval followed by candidate-pixel predicate verification; includes Chat-IR experiments. | Test checking confirmed constraints on actual candidate images. Transfer the local verification stage first; reference-image comparison is not available in our hidden-target setting. |
| [LLaVA-ReID, ICML 2025](https://xlearning-lab.com/markdowns/2025-icml-llava-reid-selective-multi-image-questioner-for-interactive-person-re-identification/), Section 4.2.2 | Uses one-step target-rank improvement to choose question supervision during training. | Supports a diagnostic oracle for question-pool headroom and motivates retrieval-aligned utility. Its trained person-ReID system is not a training-free baseline, and target rank must never select questions online. |
| [Ask-to-Retrieve, ICMR 2026](https://doi.org/10.1145/3805622.3810597) | Diverse candidate visual context, comparative questions, and VQA-based expected entropy reduction. | Directly overlapping prior art: visual EIG alone is not a defensible novelty claim. Full publisher access returned 403; indexed primary publisher text supports these modules, not a verified numerical reproduction. |
| [WISER, CVPR 2026](https://arxiv.org/html/2602.23029), Section 3 | Wider candidate retrieval, verification-guided integration, and refinement of uncertain branches. | Adapt bounded retrieve–verify–refine control. Its reference-image and edited-image paths change the task and are not copied into the first experiment. |
| [NegBench, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Alhamoud_Vision-Language_Models_Do_Not_Understand_Negation_CVPR_2025_paper.pdf) | Documents serious negation weaknesses in embedding-based vision-language models. | Treat negative user evidence through explicit checks; do not assume a negated text query faithfully excludes an attribute. The verifier also requires validation. |
| [Ask No More, COLING 2018](https://aclanthology.org/C18-1104/) | Adds an ask-versus-guess decision in referential visual dialogue. | Stopping is a separate experimental axis, evaluated using successful retrieval at stop and false stops. Its learned module and object-identification task differ from ours. |

Other relevant directions have weaker fit for the immediate study. [DAR, SIGIR 2025](https://arxiv.org/html/2501.15379v2) adds diffusion-generated visual query representations without retriever training; it offers modality diversity but adds cost and imagined details. [CAST, CVPR 2026](https://github.com/HuiGuanLab/CAST) learns context-dependent space transformations. [MAQIU, 2026 preprint](https://arxiv.org/html/2605.17365v1), Section III-E, trains memory and retrieval components; its computational-efficiency claim concerns encoding work, not fewer user questions. CAST and MAQIU inform failure analysis but their full methods fall outside the frozen, no-training brief. A hand-built fact ledger is an adaptation, not a reproduction of learned memory.

## Existing unfinished implementation

The sibling checkout contains substantial prior work that should be completed or ablated:

- `../IR-plugir/src/agentir/es_eig.py` already implements evidence-split proposers, option distributions, EIG, candidate beliefs, an outside-pool bucket, and non-answer/not-visible handling.
- `../IR-plugir/fact_fusion.py` already extracts positive atomic phrases and compares fact-only, rewrite-plus-fact, and reciprocal-rank combinations. It drops negated phrases; a ledger preserving explicit negative evidence is an extension.
- No locally exported completed comparative results for these methods were located. This does not prove that no remote pilot exists; retrieve its artifacts before rerunning or claiming the methods were never tested.

Before ES-EIG supports a result, resolve the mixed-display versus rewrite-only reporting mismatch, pin the observer revision/cache identity, and audit possible evidence double counting: the rewritten query can already contain past answers before their likelihoods are multiplied again. The current outside-pool bucket dampens confidence but does not itself discover missing candidates. These are implementation hypotheses to test, not measured explanations of past failures.

## Investigation 1: measure where useful information is lost

Start with saved development states. Separate three questions:

1. **Coverage:** Is the target present in the candidates the agent can inspect? Report top-50/100/500 coverage and equal-sized unions of caption, rewrite, and existing probe results. Target identity is evaluator-only. A target absent from the pool cannot be recovered by reranking that pool.
2. **Question headroom:** Does the same candidate-question pool contain an answer that would improve retrieval? On a fixed sample of early/middle development states, answer every available question on the target, apply the actual rewrite/ranking pipeline, and compare selected versus oracle-best one-step utility. This is a counterfactual diagnostic upper bound. It does not establish a multi-turn oracle policy or a deployable method.
3. **Integration fidelity:** Does a useful answer survive the rewrite? Reuse the 60-row sample, label answer relevance/correctness, unsupported additions, omissions, negatives and uncertainty, and compare the existing rewrite against a faithful fact representation of the same answers.

A bounded initial diagnostic could use 20 saved states and at most four distinct questions per state: up to 80 counterfactual answers and updates. That is a proposed workload, not a measured runtime. Retain every evaluated question, including failures. Run the diagnostic on already exposed development targets, never on the final evaluation cohort.

Decision: small oracle headroom points toward proposal generation, answer quality or integration. Large headroom with weak selections points toward the selector. Missing-pool failures require broader search or new user information. These alternatives can coexist; report their frequencies rather than assigning one global cause.

## Investigation 2: verify user evidence against candidate images

Finish the existing fact-fusion study, then extend it with candidate-side verification inspired by ImageScope. Keep the conversation unchanged for this first comparison.

Maintain separate records for user-supported positive facts, explicit negatives, unknowns and candidate observations, with turn provenance. For example, “the user says the vehicle is not red” is a constraint; a red car observed in a retrieved candidate is a fact about that candidate. A guessed blue-car probe supplies neither a user answer nor proof that the target is blue.

Ask a fixed observer to check relevant candidate attributes using positive existence/attribute questions where practical. Preserve absent, uncertain and contradicted outcomes. Fuse soft consistency evidence with the original retrieval score; avoid irreversible rejection from one uncertain visual answer. Each real answer should contribute once to the belief, rather than once through a rewrite and again through an assumed-independent history likelihood.

Controls: rewrite; fixed fusion_mix; existing positive fact fusion; the tested BLIP ITM reranker; and the added predicate verifier over exactly the same pool. Hold the final displayed set at ten. Report unconditional retrieval and conditional performance given pool coverage: the latter diagnoses the verifier but is not an end-to-end headline.

Test image order stability and target-absent pools if using grid/listwise judgments. A small VLM saying that an image satisfies the description does not establish that it is the user's uniquely intended image.

## Investigation 3: select questions for expected retrieval gain

This is the main proposed algorithmic comparison. It extends existing ES-EIG; generic EIG itself is not the proposed contribution.

For each of a few questions and plausible answers, simulate the actual fact/rewrite update, search the frozen 50k index, and estimate whether the resulting top ten will contain more belief mass. Unlike plain entropy reduction, this tests whether the answer can be used by the retriever we actually have.

Let b(i) be the agent's candidate belief, p(a|q) its predicted answer probability, and b(i|q,a) its updated belief. Let R(q,a) be the top ten produced by the actual ranking pipeline after the hypothetical answer. A proposed one-step score is:

    V(q) = sum_a p(a|q) sum_{i in R(q,a)} b(i|q,a)
           - sum_{i in current_top10} b(i)

Inference cost can be reported separately or penalized with a fixed development-selected weight. This expression is our proposed surrogate, not a formula or proven result attributed to the cited papers. It estimates next-display success under the model; it does not directly optimize the full multi-turn first-hit objective. Its value depends on calibrated answer likelihoods and adequate candidate coverage.

For the user-turn objective, preselect a discovery-oriented variant: sum posterior mass only over images in R(q,a) that have not appeared in any previous user display. The union of prior displayed sets is observable without knowing the target. This approximates immediate new discovery; compare the original display-success score as a secondary retention variant. Do not condition the belief on “target not found” unless that feedback was actually received.

Implementation details matter here. Define p(a|q) by marginalizing the same per-image answer likelihoods used for the posterior. Form a common expanded candidate support across the shortlisted rollouts and assign per-image beliefs before comparing them. ES-EIG's single aggregate outside bucket cannot stand in for an individual newly retrieved image; preserve residual outside mass separately and treat it as unresolved. An answer-branch cap must retain a residual/unknown/other branch rather than silently discarding probability and renormalizing to false certainty.

Use candidate images as possible targets under the agent belief. The actual test target, its measured rank, and future answers are unavailable to this selector. Include absence, unknown and out-of-option answers, and distinguish uncertainty from genuine absence. Test predicted utility against realized gains on development data. If no candidate questions pass reliability checks, use a fixed fallback rather than manufacturing confidence.

Minimal selector comparison: random; PlugIR KL; existing visual entropy/EIG; retrieval-aware utility. At matched saved states, use the same proposal pool, evidence, candidate support, state update and official ranking to isolate selection. Full live policies develop different histories: hold generators, access rules, budgets and settings fixed rather than forcing identical questions across diverged states. Share cached observations only when the complete prefix, question, candidate and model identity match. Separately report the compute a deployable version actually needs.

To bound rollout work, begin with at most three shortlisted questions and three answer branches each. Record the additional LLM calls and BLIP encodes; batch and cache them. A larger number of agents is not a substitute for more distinct, grounded proposals.

## Investigation 4: choose internal search or another user question

After the preceding modules work, add a bounded autonomous action: inspect the current pool, issue a new query using existing evidence, verify retrieved candidates, or ask a user question. Start with a fixed cap such as four internal probes per user turn; this is a design choice to measure, not a demonstrated optimum.

Choose probes in response to observed uncertainty or conflicting candidate attributes. Preserve the original query as a search route and permit candidates to re-enter after an earlier low score. Compare against static paraphrases and deeper retrieval using the same number of unique inspected images. Internal inspections and user-visible images are separate budgets; keep user display at ten and report both.

Introduce an actual stopping rule only as a separate experiment. Use observable consistency, agreement, verified support and estimated question utility, with development calibration. Report success at stop, false stops, user turns, and internal compute. The known target entering the top ten defines an evaluator's first-hit time, not an executable stopping signal. Some descriptions genuinely leave several images indistinguishable; additional corpus inspection cannot invent the user's missing preference.

## Controlled execution sequence

| Stage | Work | What would justify the next stage |
| --- | --- | --- |
| Local analysis | Coverage decomposition, faithful state checks, exact rank parity; select fixed development states. | Reproducible pools and a clear split between coverage, selection and integration failures. |
| Small GPU diagnostic | Counterfactual question headroom, fact extraction, candidate verification; reuse existing model/cache versions. | Useful candidate questions or verified evidence improve the actual ranking often enough to warrant a live test; quantify uncertainty. |
| Live development pilot | Corrected ES-EIG versus the same pipeline with retrieval-aware utility; retain unchanged PlugIR as an external control. | Checkpoint correctness, consistent displayed ranks, acceptable measured cost, and a plausible paired first-hit improvement. |
| Prospective evaluation | Freeze prompts, weights, observer, seed policy, IDs and primary comparison; evaluate new live targets with recorded prior exposure. | Report the preselected primary result, including losses, failures and intervals. |
| Agent-model comparison | Swap the observer/agent model within the frozen policy; keep questioner, answerer and retrieval fixed. | Establish whether gains come from policy, visual capability or greater compute. |

Within the ES-EIG versus utility comparison, memory and display policy must match. Compare verifier additions and candidate expansion in separate ablations. Changing proposer, answerer, memory, selector and display together would identify no specific mechanism. Retain a random selector over the same pool as a sanity control.

Primary endpoint: capped questions to first top-ten success, with state-zero success costing zero and failure after ten questions costing eleven. Also report success by turns 1/3/5/10, Recall@1/10/100 per round, Hits@10, BRI, initial-success retention, initially-hard discovery, and actual model calls/tokens/GPU time. Preserve paired target trajectories in bootstrap resampling. For a stopping policy, add successful retrieval at the chosen stopping point and false-stop rate.

Use the existing 119 targets and other inspected pilot IDs for development. Saved-query results across all 2,064 targets have already been viewed; describe the eventual test honestly as prospective live evaluation with an exposure log rather than wholly untouched data. Choose main-cohort size using measured paired variance and available compute; do not promise statistical power from an arbitrary target count.

The current L4 is suitable for timing and a small pilot. There is no need to re-encode the 50k corpus or provision another GPU for this research step. Larger observer comparisons require a memory/throughput smoke check. Use a fixed runtime cap, complete target blocks where possible, save partial trajectories, and report incomplete pairs. A full multi-arm study may exceed one night; measure throughput before committing its target count. No additional GPU experiment was launched by this research task.

## Recommended priority

Run the coverage/headroom/fidelity diagnostic first. Then test candidate verification on unchanged conversations. Use the repaired ES-EIG implementation to compare expected retrieval utility against entropy under identical evidence and display policies. Add adaptive search and stopping only after these component tests identify useful signal. Keep diffusion queries, learned encoders, broad fusion sweeps and persona debates below these priorities.

The defensible research claim to test is: bounded autonomous inspection and retrieval-aware action selection can improve early target discovery at fixed user exposure and measured compute. The completed results do not yet establish that claim.
