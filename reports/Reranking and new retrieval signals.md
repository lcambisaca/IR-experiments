# Anchor dialogue to captions, then test reranking

AgentIR's best next move is to keep the original caption inside every later search query and test that change in a live loop against a PlugIR copy built with the same open models. In replay on saved dialogues, mixing 30% caption into PlugIR's round-10 query raised **Recall@10 from 74.3 to 82.7 on all 2,064 targets** and left Hits@10 unchanged at 91.5. On the 1,032 report targets the change was R@10 **+7.6 [+5.9, +9.3]** and H@10 **+0.2 [-0.7, +1.1]**. The 30% setting was picked after viewing report-half numbers, so it needs live confirmation before anyone calls it a result. The method uses no labels and no extra photos, so it is a real, non-oracle gain in replay, but PlugIR's saved queries came from gpt-3.5-turbo and a small local model may benefit less. Text query variants should stop: they lost to the original caption shown the same number of images, and their merges never beat it. Two cheap scoring fixes, feedback and hub correction, showed no clear gain. The ITM rerank test is **still running and has no results**, so this report makes no prediction about it. No idea measured so far gives a meaningful rise in Hits@10, which means real Hits@10 gains most likely have to come from better questions or new information. The plan below gets a controlled pilot done by Nov 16 and a controlled result by Nov 30.

All project numbers below are **replay on saved dialogues, not live**, unless a passage says otherwise. Published numbers come from other models and usually a 5K gallery, ten times smaller than ours, so use them for direction and not for size.

| Term | Plain meaning |
|---|---|
| Recall@10 (R@10) | Share of targets in the top 10 at this round |
| Hits@10 (H@10) | Share of targets in the top 10 at any round so far. It can never fall. |
| BRI | PlugIR's score built from the best rank reached across rounds. Lower is better. |
| Oracle | A score that uses the right answer to pick the best list. A real system cannot do this. |
| ITC | BLIP's fast score: encode text and image separately, then compare the vectors. We use this now. |
| ITM | BLIP's slower score: read the text and the photo together. It needs the photos, not only saved vectors. |
| Rerank depth | How many top results the slower scorer looks at. A target below this depth cannot be rescued. |
| Caption share (a) | Query = (1 − a) × current PlugIR query + a × caption, using their vectors |
| Replay / live | Replay reuses saved dialogue. Live means the system's own rankings shape its next question. |
| [low, high] | 95% paired bootstrap range for a change on the same targets. If it includes 0, the change is not clearly real. |

## Text variants lost, while one vector addition gained 7.6 points

The text-variant result is a useful negative finding. On 500 captions, every best-of-6 oracle scored below the original caption shown the same number of images (`runs/strategies/20261103T034542Z/summary.csv`). Best-of-6 looks good only because it shows more images: six separate top-10 lists show 17–45 unique images, not 10. The original shown 10 images scored 73.8 on these captions.

| Strategy | Best-of-6 oracle R@10 | Avg. images shown | Original at same images |
|---|---|---|---|
| Paraphrase | 80.0 | 17.1 | 81.4 |
| Focus | 80.8 | 32.6 | 88.4 |
| Split | 80.2 | 38.4 | 88.4 |
| Details | 79.0 | 45.2 | 89.8 |
| Mix | 81.4 | 38.5 | 89.4 |

Pooling all 20 variants reached **86.0 with 86 images, against 95.2 for the original's top 86**. Max-score and mean-score merges, the only versions a real system could run, never beat the original. They scored 67.6–72.6 and 63.4–73.8 against 73.8, so the best case was a tie. More text from the same caption adds images, not information.

The saved-vector experiment then screened scoring ideas on 1,032 held-out targets, and its baselines reproduced exactly (`runs/ranking/20261104T030905Z/report.json`). Caption alone scored R@10 71.0. **Feedback added +0.8 [-0.3, +1.8] and NNN hub correction added +0.6 [-0.5, +1.6]**, so neither is clearly real. PlugIR at round 10 scored R@10 75.4, H@10 91.6 on this half. Those differ slightly from the 74.3 and 91.5 on all targets because this is a subset. The large gain came from the caption mix:

| Caption share a | R@10 (change vs 74.3) | H@10 (change vs 91.5) | BRI (0.767 baseline, lower is better) |
|---|---|---|---|
| 0.1 | 77.9 (+3.6) | 91.7 (+0.2) | 0.766 |
| 0.2 | 80.8 (+6.5) | 91.7 (+0.2) | 0.770 |
| **0.3** | **82.7 (+8.4)** | **91.5 (0.0)** | **0.780** |
| 0.5 | 84.4 (+10.1) | 90.3 (−1.2) | 0.850 |
| 0.6 | 84.3 (+10.0) | 88.5 (−3.0) | 0.914 |
| 0.7 | 82.3 (+8.0) | 86.3 (−5.2) | 1.009 |

*Round 10, all 2,064 targets. I recomputed this table from the saved vectors and it matched.*

On the 1,032 report half, a=0.3 gives R +7.6 [+5.9, +9.3] and H +0.2 [-0.7, +1.1]. a=0.5 gives R +9.4 [+7.4, +11.5] and H -1.4 [-2.5, -0.2]. The script's own tune-half search chose a=0.5, so **a=0.5 is the only cleanly selected setting; a=0.3 was picked after viewing report-half numbers**. The trade-off is also real in BRI: every share of 0.2 or more makes BRI worse, and a=0.5 makes it clearly worse. BRI matters because it tracked human judgments best in PlugIR's user study, with Spearman 0.88 against 0.46 for Recall and 0.51 for Hits ([PlugIR](https://arxiv.org/html/2406.03411)).

The mechanism is easy to picture. At round 10, the caption and the PlugIR query both find the target for 59.8% of targets. Only the caption finds 11.3%, only PlugIR finds 14.5%, and neither finds 14.3%. The mix keeps most of both groups, so stability replaces a lucky reshuffle (`research_notes/Reranking and new retrieval signals/dialogue_round_methods.md`). Top-10 turnover per round falls from 4.6 entries to 3.1 at a=0.5. Negative controls also passed: mixing with *another target's* caption collapses R@10 to 34.8, so the gain does not come from a leak.

This also changes the explanation for falling Recall. Long dialogue is not being cut off: the checkpoint's limit is 512 tokens and our longest query is 271 ([HF tokenizer config](https://huggingface.co/Salesforce/blip-itm-large-coco/raw/main/tokenizer_config.json)). Text drift matters instead. PlugIR's own paper warns that Hits can rise "by simply adding noise," and our noise test agrees: caption scores with random noise and **no dialogue at all reach H@10 84.1** at R@10 67.2, close to raw dialogue's 85.0 ([PlugIR](https://ar5iv.labs.arxiv.org/html/2406.03411)). That is why Hits@10 alone must never decide a comparison.

## A gain counts only if it beats the same-budget control

Three rules follow from what has already gone wrong. **A method that produces one list** shows 10 images, so compare it directly with its baseline on the same targets: the caption at round 0, PlugIR at later rounds. **Several separate lists** must be compared with the original at the same number of unique images shown. **Any claim against PlugIR** must use a PlugIR copy run in our own loop with the same LLM, answerer, retriever, tokenizer limit, 50K pool and targets. Published copies of PlugIR range from 69.8 to 91.5 Hits@10 at round 10 ([ImageScope](https://arxiv.org/html/2503.10166v1); [PlugIR](https://arxiv.org/html/2406.03411)), and tokenizer limit alone moved raw-dialogue R@10 by up to 7.9 points in our replay. Our saved GPT-3.5 PlugIR row stays as a reference, not the control.

| Row | What it is | Purpose |
|---|---|---|
| R1 | PlugIR published table | Context only |
| R2 | PlugIR's saved queries through our evaluator (74.3 / 91.5 / 0.767) | Proves the evaluator; replay |
| **R3** | **Open-model PlugIR, live** | **The fair control** |
| R4 | R3's exact dialogues, ranked with the caption mix | Tests retrieval alone: same questions, so a clean paired test |
| R5 | Mix ranking also feeds the candidates the questioner sees | Tests the full closed loop: questions can change |
| R6 | R5 plus the open-question prompt rule | Tests better questions |
| R7 | Caption plus random noise, sigma 0.02 | Shows how much Hits comes from churn alone |

R4 costs almost nothing once R3 exists, so report a ∈ {0.1, 0.2, 0.3, 0.5} there as a curve. **Write down a=0.3 as primary and a=0.5 as secondary before the live run starts.** No truly untouched caption remains, because all 2,064 were viewed in the table above. The new randomness comes from the new dialogues, and the report should say so.

Report fixed rounds 0, 1, 2, 3, 5 and 10, chosen in advance, with R@10, H@10, BRI, R@1 and R@100. Use paired bootstrap ranges, no early stopping, and a count of settings tried. I suggest this success rule: **the R@10 change at round 10 has a range above 0, and the H@10 range stays above −2**. Scaling the report-half ranges suggests about ±3.2 points on R@10 and ±1.7 on H@10 at 300 targets (my estimate). That can confirm a gain of about 7 points, but it cannot detect a 1-point effect. Keep the answerer's prompt and model the same in every row, and never fuse queries from different dialogues.

## Thirteen ideas, ranked by what they can teach us by Nov 30

The ranking weighs evidence strength, cost and whether the answer would change the project's plan. Expected gains from the notes are estimates, so I show the evidence type and not a forecast.

| Rank | Idea | Phase, owner | Effort | Evidence type |
|---|---|---|---|---|
| 1 | Open-model PlugIR control | Live, Arnav | 3–5 days, then compute | Prerequisite |
| 2 | Caption mix in the live loop | Live, Arnav | Minutes of code once #1 runs | Strong replay, no live yet |
| 3 | Finish ITM, then test depth and mixed queries | 2, Leo | Running now | No project result yet; published on other models |
| 4 | Prefer open questions | Live, Arnav | One prompt change | Replay and published, confounded |
| 5 | Handle "no" answers; rewrite answers as sentences | 1, Bilal | Minutes to 6 hours | Replay; rewrite untested |
| 6 | Independent image encoder as a second opinion | 2, Leo | Half a day | Untested on COCO |
| 7 | One generated image per query | 1, Bilal | Hours on a T4 | Mixed, no close match |
| 8 | Small learned blend of scores | 2, Leo | 1–2 hours | Only useful after #3 and #6 |
| 9 | Captions of candidate images | 1, Bilal | Hours | Weak, indirect |
| 10 | Pick questions that split the candidates | Live, Arnav | 1–2 days | Untested here |
| 11 | NNN with a proper outside bank | 1, Bilal | Under a day | Measured near zero, weak bank |
| 12 | Guarded small VLM scorer | 2, Leo | Hours, small subset | Warnings, large-model gains |
| 13 | Object and attribute checks | 1, Bilal | Hours to a day | Near zero |

### Live phase: find out whether the replay gain survives

**1. Open-model PlugIR control.** Build PlugIR's loop with an open LLM, BLIP-2 FlanT5-XL as answerer, and everything else fixed, because no later claim means anything without it. PlugIR's own ablation shows that reformulation and looking at current results do most of the work: BRI falls from 1.0006 to 0.8907 to 0.7829 to 0.7674 ([PlugIR](https://arxiv.org/html/2406.03411)). *Effort:* 3–5 days of porting. Earlier notes estimated about a day per 200 targets, and newer notes estimated several hours for 500, so time 20 targets before planning. *Measure:* the code should reproduce 74.3 / 91.5 on saved queries, then produce row R3. *Unknown:* a small model may be far weaker than GPT-3.5. Log how often its rewrite copies the caption, because if rewrites equal the caption the mix has nothing to add. The current local model repeated captions 79% of the time on one earlier prompt before a prompt fix (`search_strategies.py`).

**2. Caption mix in the live loop.** After each round, blend the query vector with the caption vector before searching. The caption is what the user typed first, so using it is fair. *Evidence:* the table above, plus a steady gain across rounds at a=0.3: R@10 76.0, 78.4, 80.1, 81.5, 82.7 at rounds 1, 2, 3, 5, 10, against PlugIR's 74.3, 75.5, 76.3, 76.8, 74.3 (my recomputation, replay). A trained BLIP text encoder in PlugIR's paper reaches 79.5 / 86.4 at round 10, so the untrained replay looks strong, though across different pipelines ([PlugIR](https://ar5iv.labs.arxiv.org/html/2406.03411)). I found no paper testing this mix on chat retrieval. *Effort:* a few lines; about 10 ms per round (estimate). *Measure:* R4 and R5 against R3. *Unknown:* the a=0.3 choice needs confirming live, as noted above. R5 could go either way, because a steadier ranking changes which questions get asked. A later untested option is to reserve a few of the 10 displayed slots for the unmixed query's top images, which might recover Hits lost at higher a. It still shows 10 images, so its control is direct.

**4. Prefer open questions.** Tell the LLM to ask "what, which, how many" and avoid yes/no. *Evidence:* adding one open answer improves the target's log-rank by 0.064 on average in replay, a yes by 0.013, while a no worsens it by 0.068 (`dialogue_round_methods.md`). Self-play with open questions reached 0.93 accuracy in 1.55 turns, against 0.78 in 3.81 for yes/no, though on small image sets ([Keh et al.](https://ar5iv.labs.arxiv.org/html/2311.08584)). A template of "who is doing what in what place" beat LLM questions on video, 67.9 against 62.2 R@1 ([Liang & Albanie](https://openaccess.thecvf.com/content/ICCV2023/papers/Liang_Simple_Baselines_for_Interactive_Video_Retrieval_with_Questions_and_Answers_ICCV_2023_paper.pdf)). *Effort:* one prompt line, no added compute. *Measure:* R6 against R5, plus H@10 at rounds 2 and 5. *Unknown:* question style and answer style are tangled in the replay data, so only the live test can separate them. **This is the idea most likely to reach Hits@10**, because it adds real information.

**10. Pick questions that split the candidates.** Prefer the question whose answer would divide the current top results evenly. Do not use the cheap version: question-to-image similarity variance scored 70.6–72.4, no better than random at 71.1–72.1 or the deliberately reversed proxy at 70.3–72.1. An oracle reached 81–86, so room exists in principle, but it also benefits from lucky noise. *Evidence:* entropy-based selection works in other tasks ([Uncertainty of Thoughts](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2b0e14abd8128e6bf98b6b0bec1cfcbf-Abstract.html); [White et al.](https://arxiv.org/abs/2110.09779)). No paper tests it on 50K-image retrieval. *Effort:* 1–2 days; 10–20 s per round with a local LLM (estimate). *Measure:* add as one more arm against R5 on the same targets. *Unknown:* fixed human questions are a weak offline test, so only a live test is informative. Attempt it only if R5 is finished by Nov 20.

### Phase 2: use a stronger scorer, and only at useful depths

**3. Finish ITM, then test depth and mixed queries.** ITM rereads the caption with each photo. Reordering inside the top 10 cannot change R@10, so it helps only by promoting targets from below rank 10. `rerank_experiment.py` is **still running with no results**: depth 100, 100 tune targets and 300 report targets, with a depth 20/50/100 sweep and blend weights read from the same scores. The depth ceilings are already known from all 2,064 captions: R@20 79.7, R@50 89.2, R@100 93.8, R@256 98.0. So depth 100 can rescue at most 22.7 points, and 6.2 points are out of reach.

*Published evidence, from other models and no forecast for ours:* FIBER on COCO rises from R@10 90.11 with ITC to 93.33, 94.35 and 94.47 at depths 20, 50 and 100, and depth 10 changes nothing ([FIBER](https://arxiv.org/pdf/2206.07643)). A third-party test gives BLIP-2 only +0.8 and X-VLM +2.7, and BLIP-2 fell slightly on Flickr ([FiCo-ITR](https://arxiv.org/pdf/2407.20114)). Blending can outperform either signal: FIBER's fusion score alone gets 91.03 and the sum gets 94.59.

*Effort:* the run is under way, so take real timing from its printed progress. *Measure:* the tune-chosen setting against the same 300 targets' first-search R@10, with wins and losses. *How to read it:* 300 targets gives roughly ±3.6 points (estimate), and 100 tune targets across 18 settings is a noisy choice, so a range that includes 0 will not rule ITM out. Decide before reading: if the tune-chosen setting's change is at least +2, or its range is above 0, rerun that setting on all 1,032 report targets. *Unknown:* this run tests captions at round 0 only. It says nothing about round 10, where the room is smaller: R@100 minus R@10 is 20.4 points for PlugIR, 14.6 at a=0.3 and 13.2 at a=0.5. If it passes the rule, test ITM on the final-round mixed list at depth 50, about 1 hour on a T4 (estimate), against the mix without ITM.

**6. Independent encoder as a second opinion.** A model trained on different data may make different mistakes, and it can reach targets outside BLIP's top 100. Good first choices are DFN5B ViT-H-14 or SigLIP 2, which have the strongest text-to-image rows among open models ([SigLIP 2](https://arxiv.org/pdf/2502.14786); [ELIP](https://arxiv.org/pdf/2502.15682)). *Evidence:* no paper measures a CLIP/SigLIP/BLIP ensemble on COCO R@10. The closest study, on person retrieval, is sensitive to weights ([Vu et al.](https://arxiv.org/pdf/2608.12843)). *Effort:* 10–25 minutes to encode 50K on a T4 (estimate), plus about 8 GB of photos (my arithmetic from the script's 16 MB per 100 images). Afterwards, reranking takes seconds. *Measure:* first check on 200 tune targets whether the new model ranks BLIP's rank-11–100 targets in its own top 10. If it does, blend standardized scores on the tune half, then compare with R@10 on the report half. *Unknown:* whether errors really differ; stop if they do not.

**8. Small learned blend.** A logistic model or weight grid over ITC, ITM and the second model's scores can learn how much to trust each. *Evidence:* ELIP's small learned head adds +4.2 to +4.8 R@10 on CLIP and SigLIP, but only +0.15 on COCO-trained BLIP-2, and it trains on 1–6M samples, far beyond Colab ([ELIP](https://arxiv.org/pdf/2502.15682)). *Effort:* seconds for a grid; 1–2 hours including features. *Measure:* against the best hand-set blend, report half only. *Unknown:* only about 115 of 500 tune targets would sit in ranks 11–100, so keep to a few parameters. BLIP scores on images it trained on look better than they should, so never tune on those. Skip this unless two signals look complementary.

**12. Guarded small VLM.** Ask a small vision model about a reduced pool, and use the answer as a small added score and never as a replacement. *Evidence:* yes/no scoring hurt on COCO while multi-candidate choice helped, but only with large models; small Gemma models fell below the first stage (E2B −1.8, E4B −9.1 hit@1) ([rerank report, arXiv](https://arxiv.org/html/2610.28435)). The same work's GitHub report gives a different baseline, 74.85 against 77.30, with the same direction ([GitHub](https://github.com/Ryenhails/rerank-as-decision)). Check before quoting either. *Effort:* depth 100 pointwise is about 11 hours on a T4 and not viable on the M4 (estimate). Grid scoring of ITM's top 27 takes 15–30 minutes on 500 captions (estimate). *Measure:* blend weight on tune targets, against ITM alone. *Unknown:* no depth-100 evidence on COCO exists; stop if the best weight approaches zero.

### Phase 1: replace text variants with information the caption lacks

**5. Handle "no" answers, then rewrite answers as sentences.** Vision-language models handle negation badly ([NegBench](https://arxiv.org/pdf/2501.09425)), so "is there a dog? no" can pull the search toward dogs. *Evidence, VisDial replay on all targets at round 10:* searching each turn as separate evidence gives R@10 72.2; dropping "no" gives 74.8, +3.68 [+1.94, +5.43] against caption alone; subtracting the question's score on "no" gives **76.5, +5.81 [+4.07, +7.56]**. H@10 stays low at 78–80, far below PlugIR's 91.5, so this is an add-on and not a replacement. Dropping "no" also narrows the human-versus-BLIP-2 answer gap from 2.3 points to 0.4. BLIP-2 disagrees with humans on 21.15% of yes/no questions and almost never says "I don't know," 0.31% against 7.45% (`dialogue_round_methods.md`). The notes' highest-upside untested idea is rewriting each answer as a short caption-like sentence. "Is the photo in color? yes" is not the kind of text BLIP was tuned on. *Effort:* drop and subtract are minutes; polarity-flip noise injection is 5–10 minutes; rewriting is 3–6 hours for all answers, or about 10 minutes for 500 targets' first 2 rounds (estimates). *Measure:* against caption alone on the report half in replay, then as an added arm against R5 live, where question, answer and query come from one dialogue. *Unknown:* subtraction may remove topic signal and not encode true negation; my answer-type labels come from an unaudited regular expression.

**7. One generated image per query.** Turn the caption into a picture with a fast generator and search with both the text and the picture, which brings in the generator's outside knowledge of how scenes look. *Evidence is split.* DAR's +6.43 Hits@10 for one image is measured at the end of dialogue against ChatIR, so it is not caption-only evidence ([DAR](https://arxiv.org/html/2501.15379v2)). GenIR's round-0 jump from 74.47 to 89.71 uses queries written by a model that sees the target ([GenIR](https://arxiv.org/html/2506.06220v2)). Warnings are direct: on category benchmarks, plain averaging scored 61.0 mAP below a 62.6 text baseline, and fixed 0.5 weighting scored 63.2, while the trained method scored 68.0 ([Khan et al.](https://arxiv.org/html/2509.00177)). BEiT-3 with DAR trails text-only in early rounds ([DMCL](https://arxiv.org/html/2601.20391v1)). *Effort:* time 20 images first. A T4 might need 0.6–1.7 hours for 2,064 (estimate); the only same-chip M4 figure, 44 s per image on an iPad, implies about 25 hours. *Measure:* run SD-Turbo, one step, on 500 tune-side captions; check image-only R@10; then test fixed and tuned fusion on report targets against the caption directly. A separate best-of-2 list must beat the original's top 20. *Unknown:* BLIP's image-to-image search quality has not been measured, and no paper tests a one-step generator on human VisDial captions with BLIP.

**9. Captions of candidate images.** Caption each top result with a different model, then compare that text with the query. *Evidence:* the closest test used BLIP-2 feedback from generated captions and raised Hits@1 from 0.543 to 0.562, but Hits@5 slipped from 0.794 to 0.792 ([Khaertdinov et al.](https://arxiv.org/html/2511.17255v1)). Caption consensus adds about +1 R@1 on top of ITM on BLIP-2 ([Vo et al., preprint](https://arxiv.org/html/2610.33798)). *Effort:* 1–6 hours on a T4 at worst, likely less after removing duplicate images (estimate). *Measure:* it must beat ITM, or ITM plus ITC, beyond the paired range, not merely beat 71.0. *Unknown:* a BLIP caption shares errors with BLIP. Use the captions only if every candidate gets one the same way.

**11. NNN with a proper outside bank.** NNN lowers "hub" images that match everything. Our test built its bank from 1,032 tune-half VisDial captions (`ranking_experiments.py`), whose target images are in the gallery, and the notes call that kind of bank optimistic. It is also small. So +0.6 [-0.5, +1.6] does not fully close the question. *Evidence:* the published BLIP gain is only +0.7 R@10 with a COCO bank ([NNN](https://arxiv.org/html/2410.24114)). *Effort:* under a day, mostly downloading COCO captions and checking image overlap. *Measure:* caption R@10 on the report half, and the same on PlugIR queries. *Unknown:* bank fit; the Flickr-bank row gained only +0.2 in the same paper. One test settles this, so do not tune further.

**13. Object and attribute checks.** Check candidates for the caption's colors and counts with a detector. *Evidence:* no paper reports a retrieval gain from this. The nearest BLIP-family result is flat, 92.67 to 92.65 ([Q-Pert](https://arxiv.org/html/2407.12346)). Only about 37% of our captions contain a color or exact number. *Effort:* hours to a day. *Measure:* first check whether targets at ranks 11–100 pass checks more often than the images above them, and report how often the true target gets penalized. *Unknown:* detectors count unreliably ([GenEval](https://arxiv.org/pdf/2310.11513)). Try this only with spare time.

### Stop list: these have enough evidence against them

**More text variants and max or mean merges** lost the same-budget control. **Plain pseudo-relevance feedback** gained +0.8 [-0.3, +1.8] on captions and −0.1 on PlugIR at R@10, and the closest paper is flat too ([Khaertdinov et al.](https://arxiv.org/html/2511.17255v1)). **Question-similarity variance** matched random. **Pointwise yes/no VLM scoring** hurts without calibration. **SCAN and IMRAM** are far weaker than our first stage ([FiCo-ITR](https://arxiv.org/pdf/2407.20114)). **Official COCO annotations** are unfair and appear unavailable, since every gallery image sits in `unlabeled2017`. Any signal must be computed the same way for all images.

**Do not report "PlugIR + separate turns" as a method.** It mixed VisDial human turns with PlugIR queries from a different dialogue, so no real system ever had that information. The same applies to **"PlugIR blend"** in the same results file, because it includes those turns. "Caption + separate turns" is valid, since its turns all belong to one dialogue. "PlugIR rolling average" is also valid, but the mix beats it: R +7.9, H −2.8 against R +9.4, H −1.4 on the report half.

## Schedule: a live pilot by Nov 16, a controlled result by Nov 30

Today is Tuesday, Nov 3. Thanksgiving is Nov 26, so **freeze experiments on Nov 24**.

| Window | Bilal (Phase 1) | Leo (Phase 2) | Arnav (Live) |
|---|---|---|---|
| **Nov 3–8** | Write up the failed text-variant control as a finding. Move the "no"-handling replay into the repo, since the pilot scripts sit in a temporary folder. Run noise injection. Time 20 SD-Turbo images. | Read ITM when it finishes and apply the rule set above. Add the caption-mix sweep and fixed-round reports to the evaluator. Count unique images across top-100 lists. | Port PlugIR to open models. Reproduce 74.3 / 91.5 on saved queries. Run a 20-target smoke test and log time and caption-copy rate. With the team, write down a=0.3 primary and a=0.5 secondary. |
| **Nov 9–16 (milestone)** | Answer rewrite on a subset. SD-Turbo pilot on 500 captions if timing allows. Decide on image fusion. | ITM on all report targets if the rule passes. Mixed-list ITM at depth 50 if so. Encode one independent model and run the error-overlap check. | Live pilot of R3 and R4 on 100–200 targets; R5 on as many as time allows. Label everything as a pilot. |
| **Nov 17–24 (freeze)** | Complete one follow-up that passed its gate (image fusion or candidate captions). Run NNN with a COCO bank if time remains. | Blend with the independent model if errors differ. Try the small learned blend only if two signals complement each other. Give Arnav one final scoring function. | R3–R7 on a fixed 300 targets. Add "no"-handling as an arm if it passed replay. Try question splitting only if R5 finished by Nov 20. |
| **Nov 25–30 (final)** | Phase 1 figures and negative-results table. | Phase 2 figures, depth curve and cost table. | Paired ranges, per-round curves and cost per target. Final report. |

The Nov 16 milestone should show three things, each labelled: the replay tables above, the ITM outcome if available, and a small live pilot with its limits stated. Two checkpoints can change the plan. If the replica cannot run 20 targets by Nov 8, cut candidate questions and drop all stretch arms, because R3–R5 are the project's main result. If the local model mostly copies captions by Nov 16, fix the rewrite prompt first and record the fix, because the mix cannot help until rewrites contain new facts.

## What we still do not know

The biggest open question is whether the replay gain transfers live. Saved PlugIR queries came from gpt-3.5-turbo, and replay cannot show how a steadier ranking changes later questions. The ITM outcome is unknown. Every runtime here is an estimate except those printed by our own runs. Where our targets came from is also not settled: sources disagree on whether VisDial's validation images come from COCO or Flickr, and how they were matched to `unlabeled2017` was not traced ([ChatIR repo](https://github.com/levymsn/ChatIR); [hyper.ai VisDial entry](https://hyper.ai/en/datasets/16993)). BLIP-2's 21.15% figure is disagreement with humans and not a true error rate. Simulated answerers may also not behave like real users, in either direction. Finally, several papers cited here are preprints, and NNN's and DMCL's exact setups differ from ours, so none of their numbers should appear in the final report as expected gains.

## Conclusion

The project's framing should change. Phase 1 assumed the missing ingredient was more ways to say the caption; the measurements suggest the caption was being lost as dialogue grew. That makes the new research question sharper and more original than the old one: how should a chat system balance what the user said first against what it learned later? No cited paper tests caption-anchored query mixing on this task, so even a smaller live gain would be a real contribution.

The Hits@10 result carries a second lesson. A method that shuffles its results can collect Hits without knowing more, so a stable method with flat Hits and much higher Recall is arguably the better system, even though it looks merely equal on PlugIR's headline metric. A live table that reports both metrics and the noise row lets the mentor see that difference directly. A negative result on any single idea would still be useful, because this control can show exactly why it failed.
