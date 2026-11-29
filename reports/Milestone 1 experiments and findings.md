# Agentic Image Retrieval: Experiments and Findings to Date

CS5787 Milestone 1: experiment record · November 15, 2026

> **About this document.** This file records everything we have run so far: setup, methods, protocols, every
> result with its uncertainty, and where each piece lives in the repository. It is reference material for
> writing Sections 3–4 of the milestone and for the GitHub interview. The course does not allow GenAI to
> write the report, so write the submitted text in your own words. Use this file as the source of facts and
> numbers. AI coding assistance must also be acknowledged in the report's appendix.

---

## 1 Problem Setting

### 1.1 Task

We study interactive text-to-image retrieval.
- **Corpus.** $\mathcal{D}$ contains 50,000 natural images: the VisDial test images plus COCO distractors (Section 4.2 of the project description).
- **Target.** A user has one target image $I^* \in \mathcal{D}$ in mind and opens with a short caption $D_0$.
- **Dialogue.** The system runs $T = 10$ rounds. In round $t$ it asks a question $q_t$, receives an answer $a_t$, and then ranks the whole corpus again.
- **Retriever.** Every ranking uses a frozen dual encoder: BLIP's text encoder $f_T$ and image encoder $f_I$, with L2-normalised outputs.
- **Scoring.** A query vector $\mathbf{u}_t$ gives image $I_j$ the score $s_j = \mathbf{u}_t^\top f_I(I_j)$, and the corpus is sorted by $s_j$.
- **Image cache.** The image embeddings $f_I(\mathcal{D})$ are computed once and cached as a $(50000, 256)$ tensor.

### 1.2 Simulated user and agent models

Collecting human dialogues for every target is impractical, so the user is simulated, following ChatIR [3] and PlugIR [2]. The project description requires the same agent model and protocol for every compared configuration, so all methods share these components:

| Role | Model | Notes |
|---|---|---|
| Questioner, rewriter, fact extractor | `Qwen/Qwen3-4B-Instruct-2507` | Run locally through HF Transformers |
| Simulated user (answerer) | BLIP-2 flan-t5-xl | Sees the target image; PlugIR's original answer prompt |
| Retriever | BLIP `Salesforce/blip-itm-large-coco` | Fixed throughout; no CLIP |
| Agent observer (agents only) | `Qwen/Qwen2.5-VL-3B-Instruct` | Looks at the agent's *own* candidate images, never told which one is the target |

No model is trained or fine-tuned. All live runs used one NVIDIA L4 GPU on Google Cloud.

### 1.3 Metrics

We use the project description's metric and report:
- **Recall@K at round $t$**: the share of targets with $\mathrm{rank}_t(I^*) \le K$. The main metric is Recall@10 at round 10; we also give Recall@1.
- **Hits@K at round $t$**: the share of targets that reached the top $K$ at *any* round $\le t$:
  $$\mathrm{Hits@}K(t) = \frac{1}{N}\sum_{n=1}^{N} \mathbb{1}\Big[\min_{\tau \le t}\mathrm{rank}_\tau(I^*_n) \le K\Big].$$
  Hits@K can never be lower than Recall@K. It rewards finding the target at some point; Recall@K rewards still holding it at the end.
- **Recall@10 averaged over rounds 1–10**, which summarises the whole trajectory.

**Uncertainty.** Every comparison is paired, because both methods are evaluated on the same targets.
- Each target contributes a difference $\delta_n \in \{-1, 0, +1\}$.
- We report the mean difference in percentage points with a paired bootstrap 95% CI: 5,000 resamples of targets, seed 42.
- A difference counts as reliable when its CI excludes zero.

### 1.4 Targets

- We use the matched VisDial target protocol shipped in the repository (`assets/protocol/`, 2,064 matched targets).
- Every live run uses a contiguous block of targets in that fixed order. The blocks never change, so no method can be evaluated on targets chosen after seeing results.

| Block | Role |
|---|---|
| Targets 1–30 | Development: methods were designed and debugged here |
| Targets 31–150 | Primary evaluation. 119 targets have complete conversations for both PlugIR and agent v2; the run stopped at 119 when cloud billing was suspended, not because of the results |
| Targets 151–250 | Held-out confirmation. Never looked at before the confirmation protocol was fixed |

---

## 2 Baselines

### 2.1 Saved references (historical, not controls)

Before running anything live, we evaluated saved queries over all 2,064 targets (Recall@10 at round 10):

| Saved query | Recall@10 | Hits@10 |
|---|---:|---:|
| Caption only, $D_0$ | 71.1 | 71.1 |
| Raw VisDial human dialogue, concatenated | 59.4 | 85.0 |
| PlugIR authors' supplied queries (GPT-3.5) | 74.3 | 91.5 |

These use different LLMs and dialogues from our live pipeline, so they are context, not controls.

### 2.2 Live PlugIR + Qwen3-4B (our control)

- **Pipeline.** We wrap the authors' unchanged `generate_dialog.py` ([third_party/PlugIR](../../IR-plugir/third_party/PlugIR)) and run it live with Qwen3-4B in place of GPT-3.5. Each round:
  1. Take a candidate window of the top 500 images, shrinking by 50 per round.
  2. Group it into 10 k-means clusters and take one representative caption per cluster.
  3. Qwen writes candidate questions conditioned on those captions.
  4. A filter removes questions the dialogue already answers.
  5. The question with the **minimum KL divergence** is selected; this is PlugIR's rule.
  6. BLIP-2 answers it.
  7. Qwen **rewrites** the caption and dialogue into one description $d_t$.
- **Ranking.** The corpus is ranked by $\mathbf{u}_t = f_T(d_t)$.
- **Performance.** On the 119 primary targets, live PlugIR + Qwen reaches **62.2** Recall@10 at round 10 (Hits@10 80.7).
  - This is *below* the caption alone (71.4 at round 0): ten rounds of dialogue make the final ranking worse.
  - On the same 119 targets, the authors' saved GPT-3.5 queries reach 82.4.

**Failure modes** observed in 1,190 live rounds:
- **Repeated questions:** the same question is asked again in about 22% of rounds.
- **Long answers:** in about 43% of rounds BLIP-2 replies with a sentence of 7 or more words instead of a short answer. About 30% of answers only echo the caption.
- **Fallback question:** "what is the other object in the image?" makes up 14% of questions.
- **Rewrite drift:** the rewriter hallucinates details. For example, a microwave photographed outdoors on grass becomes "in a kitchen with white cabinets".

These observations motivated both directions below.

---

## 3 Methods

Every method we tried changes exactly one of two components of the loop:
- **(A) the questioner:** which question is asked in each round;
- **(B) the query construction:** how the dialogue so far becomes the search vector $\mathbf{u}_t$.

### 3.1 (A) Question selection with additional agent searches

These follow the project description's idea of an agent that issues its own searches to choose a better question.

**Matan's extra-search strategies (Stage A).**
- **Queries.** Each round, Qwen writes 5 variant queries; with the original that makes $k = 6$. Three strategies:
  - *details*: same subject, a different detail emphasised;
  - *focus*: a different main subject;
  - *split*: short single-focus queries.
- **Merging.** The top 10 of each query are pooled and re-ranked by maximum score or by mean score.
- **Setup.** Applied to 30 live PlugIR conversations. The display does not change PlugIR's questions, so the scoring is exact.

**Agent v1 (`probe_split`).**
- For each candidate question, Qwen guesses up to three answers.
- The agent searches "description + question + guessed answer" for each guess.
- It asks the question whose probe searches split the current candidates most (soft-vote mutual information).

**Agent v2 (`probe_vlm`).**
- For each factual candidate question, the agent's own vision model (Qwen2.5-VL-3B) answers it on the current top 20 images.
- The agent asks the question whose 20 answers have the highest entropy, i.e. the question most likely to split the candidates.
- Opinion questions are skipped. If every question gets identical answers, it falls back to PlugIR's KL rule (8 of 1,190 rounds).

**ES-EIG (evidence-split expected information gain).**

*Proposers.* Several Qwen proposers each see *different* evidence and propose questions independently:
- PlugIR's own cluster-caption proposer;
- a candidate proposer that sees captions of the most likely images;
- a contrast proposer that sees the closest pairs of candidates;
- a fixed template bank (counts, indoors/outdoors, and so on).

*Gatekeeper.* One Qwen call drops questions that are already answered and attaches 2–5 answer options to each remaining one.

*Belief over candidates.* The candidate set $\mathcal{C}_t$ is the top 30 images.
- The observer VLM gives, for every question $q$, option $o$ and candidate $c$, the probability $p(o \mid q, c)$, read from the next-token distribution over the option letters.
- The belief is the BLIP prior combined with the likelihood of each previous answer, smoothed with $\epsilon = 0.1$ uniform noise:
  $$b_t(c) \propto \exp(s_c/\tau)\prod_{\tau'<t}\big[(1-\epsilon)\,p(a_{\tau'} \mid q_{\tau'}, c) + \epsilon/|O|\big].$$

*Selection.* The agent asks the question with the largest expected information gain
$$\mathrm{EIG}(q) = H(b_t) - \sum_{o} p_t(o \mid q)\, H(b_t \mid o), \qquad p_t(o \mid q) = \sum_c b_t(c)\,p(o\mid q,c).$$

*Versions.*
- v1 used this rule directly.
- v2 changes three things:
  - yes/no questions need twice the EIG to win, because BLIP-2 over-answers "yes";
  - prompts ask for open what/which/how-many questions;
  - negative and "not visible" answers are kept out of the rewrite, and negated clauses are stripped, because BLIP behaves as a bag of words and retrieves "no red car" as a red car (Assumption 2 of the project description).

**Random questioner (control).** Ask a random candidate question instead of PlugIR's minimum-KL question. This measures how much PlugIR's selection rule contributes.

### 3.2 (B) Query construction

Let $D_0$ be the caption, $d_t$ the rewritten description after round $t$, and $\mathrm{norm}(\cdot)$ L2 normalisation.

**Rewrite (PlugIR).** $\mathbf{u}_t = f_T(d_t)$.

**Caption mix.** $\mathbf{u}_t = \mathrm{norm}\big(0.7\,f_T(d_t) + 0.3\,f_T(D_0)\big)$.
- This anchors the search to what the user actually said, against rewrite drift.
- The share 0.3 was fixed beforehand on saved GPT-3.5 data and never tuned on the evaluation targets.

**Facts.** No rewritten sentence is used at all.
- **Extraction.** After each round, one greedy call to the same Qwen3-4B turns $(q_t, a_t)$ into a short positive visual phrase $\phi_t$, such as "red skis" or "a white jacket". The prompt is frozen.
- **Discarding.** The extractor outputs `NONE`, and no fact is kept, when the answer is a non-answer, an echo of the caption, absent or not visible, or uncertain. Phrases with a negation word are also dropped.
- **Query.** With facts $\phi_1, \dots, \phi_k$ collected so far, and $D_0 \oplus \phi_i$ meaning the text "$D_0$, $\phi_i$":
  $$\mathbf{u}_t = \mathrm{norm}\Big(\frac{1}{k+1}\Big[f_T(D_0) + \sum_{i=1}^{k} f_T(D_0 \oplus \phi_i)\Big]\Big).$$
- **Interpretation.** In the terms of the project description, the agent issues $k+1$ short searches, each anchored to the caption and adding one confirmed detail, and fuses them, instead of compressing the dialogue into one long sentence. Each fact keeps a separate, equal vote. A hallucinated or dropped detail in a rewrite can no longer pull the whole query away from the target.

**Secondary variants**, scored alongside and fixed in advance:
- *history mean*: the mean of all rewrites so far;
- *rewrite + facts*: $0.7$ rewrite $+\ 0.3$ facts;
- *facts RRF*: reciprocal-rank fusion ($k = 60$) of the caption mix and every fact query.

### 3.3 Post-hoc versus end-to-end evaluation

Every conversation in this document was generated **live**: Qwen asked, BLIP-2 answered, nothing was copied from a dataset. The methods in Section 3.2 can be evaluated in two ways.

**Post-hoc.** Re-score the *saved* live PlugIR conversations with a different query construction.
- Questions and answers are identical across methods, so differences come only from the final ranking.
- For the caption mix this is exact: re-searching the saved rewrites reproduced all 2,618 live ranks.
- It is not a complete test, because PlugIR's ranking also chooses the candidate images that seed the next question.

**End to end.** The facts vector $\mathbf{u}_t$ replaces $f_T(d_t)$ *inside* the live loop.
- It drives the shown ranking, the candidate window and clusters that seed questions, and the minimum-KL question choice.
- Everything else is unchanged: the same questioner, filter, answerer prompt, rewriter (still used as text context), seed 1021 and 11 states.
- This is the full pipeline run end to end, as our mentor requested.

---

## 4 Experimental Protocol

**Pre-registration.** Before each decisive run, we fixed in a committed file:
- the targets;
- the single primary test;
- the pass rule: the 95% CI lower bound must be above 0;
- every secondary quantity that would be reported.

No target was dropped or rerun after results were seen. Incomplete targets at a time cap are listed and excluded from both sides.

**Fact-fusion protocol** (docstring of `fact_fusion.py`, fixed Nov 12).
- Primary data: the 119 PlugIR targets.
- A method passes if its paired CI against the **caption mix** is above zero, for Recall@10 at round 10 *or* averaged over rounds 1–10.

**Confirmation protocol** (`results/fact_fusion_confirm/PROTOCOL.md`).
- New live PlugIR conversations on held-out targets 151–250, scored with the *byte-identical* `fact_fusion.py`. Its SHA-256 is recorded in `fact_fusion.sha256`.
- Primary test: facts minus caption mix, Recall@10 at round 10.

**End-to-end protocol** (`results/fact_fusion_confirm/PROTOCOL_E2E.md`).
- A live facts-driven run on the same targets 151–250.
- Primary test: end-to-end facts (its own displayed rank) minus live PlugIR with caption mix, Recall@10 at round 10.

**Cost.** Live PlugIR + Qwen takes about 6.5 minutes per target on one L4: 100 targets in about 11 GPU hours, about \$9. Agent v2 is about 1.5 times slower. Post-hoc scoring costs minutes.

---

## 5 Results

All numbers are percentages at round 10 unless stated. Brackets give the paired bootstrap 95% CI.

### 5.1 (A) Questioner experiments

| Experiment | Targets | Method | Control (live PlugIR) | Difference |
|---|---|---|---|---|
| Matan's strategies, merged top 10 | 30 | R@10 53–60 | 63 | below the control for every strategy and merge |
| Agent v1 (`probe_split`) | 1–30 | R@10 50.0 | 63.3 | −13.3 [−30, +3.3] |
| **Agent v2 (`probe_vlm`)** | 31–149 (119) | R@10 59.7, R@1 34.5, H@10 78.2 | 62.2, 28.6, 80.7 | R@10 −2.5 [−10.1, +5.0]; R@1 +5.9 [−0.8, +13.4] |
| Agent v2 vs PlugIR, both with caption mix | 119 | — | — | R@10 −1.7 [−8.4, +5.0] |
| ES-EIG v1 | first 25 | R@10 56.0 | 72.0 | lost |
| **ES-EIG v2** | 1–30 | R@10 60.0 (rewrite), 70.0 (mix) | 63.3, 66.7 | tie within noise |
| Random vs minimum-KL question | 26 | R@10 57.7 | 57.7 | 0 [−15.4, +15.4] |

**Pooled extra searches against a fair control.**
- Under Matan's strategies, the target appears in at least one of the six top-10 lists for 63–73% of targets.
- But the pooled lists contain about 38–48 images, and the original single search showing that many images already reaches 83–87%.
- So even a perfect re-ranker of the pool would fall below this same-count control.

**Summary of (A).** None of the questioner changes beat live PlugIR + Qwen. PlugIR's own minimum-KL selection is indistinguishable from random selection with this model. Two plausible reasons:
1. Every answer still reaches the search through the drifting rewrite.
2. About 30–43% of BLIP-2 answers carry little information.

In both cases, improving the question does not reach the ranking.

### 5.2 (B) Query construction: caption mix

| 119 primary targets | Recall@10 | Recall@1 | Hits@10 |
|---|---:|---:|---:|
| PlugIR rewrite | 62.2 | 28.6 | 80.7 |
| PlugIR + caption mix | 68.1 | 37.8 | 79.8 |
| Difference | **+5.9 [+1.7, +10.1]** | | ~0 |

The caption mix also improves agent v2 by +6.7 [+2.5, +11.8]. On the 219 pooled targets, mix minus rewrite is +7.3 [+4.1, +11.0].

### 5.3 (B) Query construction: facts (main result)

Post-hoc on live PlugIR conversations (`results/fact_fusion/`):

| Targets | Rewrite | Caption mix | **Facts** | Facts − mix | Facts − rewrite |
|---|---:|---:|---:|---|---|
| 119 primary (31–149) | 62.2 | 68.1 | **73.9** | **+5.9 [+1.7, +10.9]**, passes | |
| 100 held-out (151–250) | 67.0 | 76.0 | **81.0** | +5.0 [−1.0, +11.0], does not pass | |
| 219 pooled | 64.4 | 71.7 | **77.2** | **+5.5 [+1.8, +9.1]** | **+12.8 [+7.8, +17.8]** |

Secondary metrics:

| | Rewrite | Caption mix | Facts |
|---|---:|---:|---:|
| Recall@1, 219 pooled | 31.5 | 40.6 | 41.1 |
| Hits@10, 219 pooled | 85.4 | 84.0 | 79.0 |
| Facts − mix, Hits@10 | | | −5.0 [−8.2, −2.3] |

- **Averaged over rounds 1–10 on the held-out block**, facts minus mix is +4.4 [+0.9, +8.1]. This is the second pre-specified criterion; it clears zero.
- **Secondary variants.**
  - *Facts RRF* behaves like facts: +5.0 on 119, +4.0 on 100.
  - *History mean* and *rewrite + facts* do not beat the mix: any facts weight placed next to the rewrite inherits its drift.

**Recall@10 by round, 219 pooled targets:**

| Round | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Rewrite | 73.5 | 72.1 | 71.7 | 70.8 | 67.1 | 69.9 | 67.1 | 66.2 | 65.3 | 65.3 | 64.4 |
| Caption mix | 73.5 | 72.1 | 73.1 | 74.9 | 71.7 | 73.1 | 73.1 | 73.1 | 71.7 | 72.1 | 71.7 |
| Facts | 73.5 | 74.4 | 72.6 | 74.4 | 75.3 | 74.9 | 77.2 | 76.7 | 77.2 | 77.2 | 77.2 |

This table shows the central finding:
- With PlugIR's rewrite, more dialogue makes retrieval *worse*: 73.5 to 64.4.
- The caption mix roughly holds the starting level.
- Facts is the only construction under which the dialogue *improves* on the caption: 73.5 to 77.2.

### 5.4 End-to-end facts (full live pipeline)

Targets 151–250, all 100 complete (`results/fact_fusion_confirm/e2e_report.json`):

| Method | R@10 r10 | R@10 avg 1–10 | R@1 r10 | Hits@10 | Median rank r10 |
|---|---:|---:|---:|---:|---:|
| Live PlugIR, rewrite | 67.0 | 70.3 | 35.0 | 91.0 | 4 |
| Live PlugIR, caption mix | 76.0 | 76.0 | 44.0 | 89.0 | 2 |
| **Live facts end to end** | **79.0** | 78.2 | 41.0 | 86.0 | 2 |
| Rewrite rank inside the facts-driven loop | 71.0 | 70.9 | 33.0 | 90.0 | 4 |
| Post-hoc facts on the PlugIR conversations | 81.0 | 80.4 | 42.0 | 84.0 | 2 |

| Paired difference (end-to-end facts minus …) | R@10 r10 | Better / worse / same |
|---|---|---|
| Live PlugIR rewrite | **+12.0 [+4.0, +20.0]** | 49 / 20 / 31 |
| Live PlugIR caption mix (primary) | +3.0 [−3.0, +10.0], **does not pass** | 31 / 27 / 42 |
| Post-hoc facts on PlugIR conversations | −2.0 [−8.0, +4.0] | 28 / 24 / 48 |

**Why steering the conversation with facts adds nothing.** Conversation diagnostics over 1,000 rounds per arm:

| Diagnostic | PlugIR | Facts end to end |
|---|---:|---:|
| Repeated questions | 22.2% | 23.9% |
| "Other object" fallback question | 14.8% | 11.3% |
| Answers that echo the caption | 30.1% | 30.6% |
| Rounds that yield a fact | 65.1% | 70.3% |
| Candidate-caption turnover per round | 98.3% | 97.9% |
| Distinct candidate questions per round | 2.5 | 2.5 |

The two loops ask different questions from round 1 onward; only 8.5% of same-round questions are identical. But the questions are no better. The gain of facts comes from how the final query is formed, not from asking better questions.

### 5.5 Caption paraphrasing (round 0 only, all 2,064 targets)

| Query | R@1 | R@10 | R@100 |
|---|---:|---:|---:|
| Original caption | 41.9 | 71.1 | 93.8 |
| One Qwen paraphrase (average) | 38.5 | 69.0 | 92.7 |
| Mean embedding of the caption and 5 paraphrases | 40.4 | 71.2 | 93.5 |
| RRF of the 6 | 40.2 | 70.7 | 93.6 |
| Best of the 6 (oracle, uses the target) | 48.2 | 77.4 | 95.7 |

Rewording the caption alone adds no information, and the oracle row is an upper bound, not a usable method.

---

## 6 Interpretation

1. **The bottleneck is query construction, not question choice.**
   - With Qwen3-4B, live PlugIR's dialogue *hurts* its own final ranking, because the single rewritten sentence drifts and hallucinates.
   - Five questioner designs, including two vision-grounded agents and an information-gain panel, tie PlugIR, and so does random selection.
   - Changing how answers reach the retriever produces the only reliable gains.
2. **Facts beat plain PlugIR robustly**: +12.8 [+7.8, +17.8] on 219 targets post-hoc, and +12.0 [+4.0, +20.0] fully end to end.
3. **Facts versus the caption mix is consistent but not yet confirmed.**
   - The difference was positive on every block: +5.9, +5.0, +3.0 end to end, and +5.5 pooled.
   - It passed on the primary block and on the pooled set, but missed the pre-registered held-out test (+5.0 [−1.0, +11.0]) and the end-to-end test (+3.0 [−3.0, +10.0]).
   - The honest status is "consistent direction, not confirmed at 100 targets".
4. **The trade-off: facts holds targets rather than finding more of them.**
   - Hits@10 falls about 5 points against the caption mix, while Recall@10 at round 10 rises about 5 points.
   - Facts keeps the target in the top 10 once it is there; the rewrite finds it briefly and then loses it.
5. **Assumption 2 of the project description is confirmed in practice.** BLIP treats negated phrases as bags of words. Removing negatives from the rewrite (ES-EIG v2) and from facts was necessary to avoid retrieving the excluded concept.

---

## 7 Limitations and Sample Size

- **Subset of targets.**
  - We evaluated 119 + 100 = 219 targets with complete live conversations, and 100 end to end, out of 2,064.
  - Each target is one binary outcome, so one target is worth 1 point at $N = 100$ and about 0.46 points at $N = 219$.
  - Typical 95% half-widths for paired differences:

| $N$ | Approximate 95% half-width |
|---|---|
| 30 | ±13 points |
| 100 | ±6–10 points |
| 219 | ±4 points |
| ~400 | ±3 points, enough to resolve a 5-point difference reliably |

- **Not comparable to published numbers.** The PlugIR paper uses GPT-3.5 and the full test set. Our control is live PlugIR with Qwen3-4B, as the project requires; this control is about 20 points below the authors' saved GPT-3.5 queries on the same 119 targets.
- **Simulated user.** BLIP-2's echoing and verbose answers limit what any questioner can gain. A stronger answerer is a separate variable we have not changed.
- **Multiple comparisons.** Development and secondary comparisons are exploratory and not corrected for multiplicity. Only the pre-registered primary tests carry confirmatory weight.
- **Agent results are small.** ES-EIG ran on 25–30 development targets only.

---

## 8 Next Steps (toward the final report)

1. **More live PlugIR targets.**
   - Add about 180 targets (251–430), so that the pooled facts versus caption mix test reaches about 400 targets.
   - Cost: about 20 GPU hours, about \$17. Post-hoc scoring is free.
   - The end-to-end variant is not needed at this scale, because it matched the post-hoc result at twice the cost.
2. **Combine facts with a questioner designed for facts.**
   - The diagnostics show 22–24% repeated questions and about 30% caption echoes in both loops.
   - A questioner that targets attributes not yet covered by the fact list, together with blocking repeats, is the remaining lever on the (A) side.
3. **Recover Hits@10.** Facts loses about 5 points of Hits@10, which can be studied on saved conversations at no GPU cost.
   - Examine targets that the caption mix found and facts lost.
   - Consider showing a mixed list: for example, top 5 by facts and top 5 by caption mix.
4. **Report the agentic framing.** The facts query is itself a set of autonomous caption-anchored searches that are fused. Pooling extra searches without anchoring (Matan's Stage A) fell below a fair control. Both points speak directly to the project's hypothesis about issuing multiple queries.

---

## 9 Where Everything Lives (for the GitHub interview)

Repository `IR-plugir`; the new work is on branch `es-eig-agent`.

| Component | File |
|---|---|
| Settings and entry point (`SELECTION`, `SEARCH`) | `run_evaluation.py` |
| Original PlugIR loop (unchanged, pinned) | `third_party/PlugIR/generate_dialog.py` |
| Live wrapper: checkpoints, resume, rank logging, facts hook | `src/agentir/live.py` |
| Local Qwen, BLIP-2 and Qwen2.5-VL model connections | `src/agentir/live_models.py` |
| BLIP retrieval over the 50k cache | `src/agentir/retrieval.py`, `src/agentir/cache.py` |
| Metrics (Recall, Hits, BRI) and exports | `src/agentir/evaluation.py` |
| Agent v1/v2 question selection | `src/agentir/probe_agent.py` |
| ES-EIG panel | `src/agentir/es_eig.py`, `scripts/run_es_eig.py` |
| Matan's extra-search strategies | `src/agentir/extra_searches.py`, `matan_strategies.py` |
| Caption mix on finished conversations | `caption_mix_live.py`, `final_results.py` |
| Facts post-hoc (frozen, pre-registered) | `fact_fusion.py` |
| Facts end to end inside the loop | `src/agentir/facts_e2e.py` |
| GPU launch, collection, comparison, diagnostics | `scripts/run_plugir_live.py`, `scripts/collect_confirm.py`, `scripts/compare_e2e.py`, `scripts/diagnose_e2e.py` |
| Tests (76 pass): scripted models on CPU, resume, rank recomputation, prompt identity | `tests/` |
| Results and protocols | `results/live_experiments/`, `results/fact_fusion/`, `results/fact_fusion_confirm/` |
| All live conversations (compact JSON) | `results/live_experiments/conversations/` |

**Questions worth being ready for:**
- How does one live round run?
- Where exactly is the facts vector substituted? `facts_e2e.install` wraps `get_text_features`.
- How do you know post-hoc scoring is exact? Re-searching the saved rewrites reproduces every live rank; `compare_e2e.py` asserts this.
- How is resumption made deterministic?
- Why is the primary test fixed in advance?

---

## 10 Ownership (to be completed by the team)

The rubric requires each member to own a part. Fill this in yourselves; a possible split by what each person built:
- **Leo:** live PlugIR wrapper and the multi-agent role questioner.
- **Bilal:** agents v1/v2 and ES-EIG, caption mix, facts search, and the live experiment protocol.
- **Arnav:** to be agreed by the team (for example, paraphrasing, extended evaluation, or a stronger answerer).

---

### References

[1] Das et al., *Visual Dialog*, CVPR 2017. [2] Lee et al., *Interactive Text-to-Image Retrieval with Large
Language Models: A Plug-and-Play Approach* (PlugIR), ACL 2024. [3] Levy et al., *Chatting Makes Perfect:
Chat-based Image Retrieval* (ChatIR), NeurIPS 2023. [4] Lin et al., *Microsoft COCO*, ECCV 2014.
[5] Li et al., *BLIP*, ICML 2022; *BLIP-2*, ICML 2023. [6] Qwen Team, *Qwen3* and *Qwen2.5-VL* technical reports, 2025.
