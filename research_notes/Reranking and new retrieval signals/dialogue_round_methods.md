# Using dialogue rounds to raise Recall@10 and Hits@10 in chat-based image retrieval, beyond PlugIR

Evidence labels used throughout:
- **[Measured here]** means I ran it on the project's saved data on 2026-11-03. It is a replay, not a live loop.
- **[Published]** means a number from a paper or repo that I read.
- **[Estimate]** means my own unmeasured estimate.
- "Preprint" means no peer-reviewed venue was shown on the page I read.

Pilot setup for all [Measured here] rows:
- Pinned BLIP revision `19502f1`, the repo's cached 50K image vectors, and the 2,064 matched targets.
- Parameters were chosen on a random dev half (n=1,032, seed 42). Confidence intervals (CIs) are paired bootstrap (5,000 resamples) on the test half (n=1,032). "All" means all 2,064 targets.
- The pilot reproduced the project's baselines to the decimal: raw dialogue R@10 59.4 / H@10 85.0; PlugIR 74.3 / 91.5, BRI 0.7674; PlugIR's round-5 peak 76.8.
- Scripts are `embed.py`, `analyze.py`, `stage2.py`, `validate.py` and `bri.py`, in `/private/tmp/claude-501/-Users-test-Desktop-Deep-Learning-Final-Project-IR-experiments/323eb19d-70bd-41c5-a4ad-6b67c2747363/scratchpad/pilot/`. That directory is temporary, so the formulas are repeated below.

## Why does R@10 fall with more dialogue while Hits@10 rises? Token limits, truncation, saturation, and fixes

### Takeaway
Hard truncation is not the cause in this checkpoint: the limit is 512 tokens and the longest query is 271. Hits@10 rises largely because it is a running maximum over a churning ranking, and pure noise reproduces the same pattern. R@10 falls because the zero-shot encoder drifts on long non-caption text. **The strongest finding here is that averaging the caption embedding with the current PlugIR query lifts round-10 R@10 from 74.3 to 84.4 [Measured here]. That costs one vector addition and survives negative controls.** H@10 drops only from 91.5 to 90.3, and a smaller caption weight keeps H@10 at 91.7.

### Cited Findings
**Tokenizer and truncation**
- `blip-itm-large-coco`'s `tokenizer_config.json` has `model_max_length: 512` — [HF tokenizer config](https://huggingface.co/Salesforce/blip-itm-large-coco/raw/main/tokenizer_config.json). Its `text_config` has `max_position_embeddings: 512`; the `max_length: 20` in that config is a generation setting, not a tokenizer limit — [HF config](https://huggingface.co/Salesforce/blip-itm-large-coco/raw/main/config.json).
- [Measured here] The pinned revision reports `model_max_length` 512 at runtime. The repo calls the processor with `truncation=True` and no `max_length` — `src/agentir/retrieval.py` line 68. No query is cut.

| Token length [Measured here] | Mean | p95 | Max | Over 35 tokens | Over 77 tokens | Over 512 tokens |
|---|---|---|---|---|---|---|
| Caption (round 0) | 14.5 | 23 | 53 | 0.5% | 0% | 0% |
| Raw dialogue, round 5 | 67.8 | 93 | 168 | 100% | 21.1% | 0% |
| Raw dialogue, round 10 | 121.6 | 167 | 271 | 100% | 99.9% | 0% |
| PlugIR, round 5 | 31.3 | 48 | 78 | 25.3% | 0.05% | 0% |
| PlugIR, round 10 | 45.9 | 73 | 130 | 74.0% | 3.8% | 0% |

- Other code uses tighter limits. BLIP's official retrieval model tokenizes with `max_length=35` — [salesforce/BLIP blip_retrieval.py](https://raw.githubusercontent.com/salesforce/BLIP/main/models/blip_retrieval.py). ChatIR's BLIP baseline uses `max_length=200` — [ChatIR baselines.py](https://raw.githubusercontent.com/levymsn/ChatIR/main/baselines.py).
- ChatIR says CLIP "becomes saturated at a certain point due to the 77 token limit" and gives no limit for BLIP — [Levy et al., "Chatting Makes Perfect," NeurIPS 2023](https://ar5iv.labs.arxiv.org/html/2305.20062). DIR-TIR likewise blames "input truncation artifacts" for CLIP only — [Zhen & Zeng, DIR-TIR, preprint 2025](https://arxiv.org/html/2511.14449).
- One paper mentions a "default 50-character limit in the official BLIP implementation" and raises it to 300 — [Yun, Schouten & Papadopoulos, "Sherlock Your Queries," preprint 2025](https://arxiv.org/html/2510.18659v1). This conflicts with the 35-token value in BLIP's code above, so do not repeat it without checking.

**Deliberately truncating helps, which shows length itself hurts [Measured here, all 2,064]**

| Query | No cut (512) | Cut to 77 | Cut to 35 |
|---|---|---|---|
| Raw dialogue, round 5, R@10 | 64.4 | 64.3 | 67.3 |
| Raw dialogue, round 10, R@10 | 59.4 | 62.5 | 67.3 |
| PlugIR, round 5, R@10 | 76.8 | 76.8 | 76.65 |
| PlugIR, round 10, R@10 | 74.3 | 74.5 | 76.4 |

**Published evidence that the fall comes from the zero-shot encoder, not from dialogue**
- PlugIR defines Recall@K as the target being in the top K in the current round, and Hits@K as the target appearing there at any round so far. It warns that "Hits@K scores can increase over consecutive rounds by simply adding noise to the similarity matrix." It also reports that retrievers reach their best R@10 on captions alone and that dialogue noise grows with length — [Lee et al., PlugIR, ACL 2024](https://ar5iv.labs.arxiv.org/html/2406.03411); [ACL Anthology](https://aclanthology.org/2024.acl-long.46.pdf).
- PlugIR Table 12 shows the contrast. A BLIP text encoder fine-tuned on dialogue (FT) rises steadily from R@10 71.5 to 79.5, while PlugIR goes 71.1, peaks at 76.8, and ends at 74.3 — [PlugIR](https://ar5iv.labs.arxiv.org/html/2406.03411).

**Churn and the noise test [Measured here]**

| Method | Enters top-10, mean per round | Leaves top-10, mean per round | Ever hit | In top-10 at round 10 | Caption hit, lost at round 10 | Caption miss, ever found | Caption miss, kept at round 10 |
|---|---|---|---|---|---|---|---|
| Raw concat | 3.3 | 4.5 | 85.0 | 59.4 | 19.8 | 13.9 | 8.0 |
| PlugIR | 4.6 | 4.3 | 91.5 | 74.3 | 11.3 | 20.3 | 14.5 |
| Current + caption | 3.1 | 1.7 | 90.3 | 84.4 | not computed | not computed | not computed |

Caption-only scores plus fresh Gaussian noise per round, with no dialogue at all, give:

| Noise sigma | Round-10 R@10 | Round-10 H@10 |
|---|---|---|
| 0.005 | 71.3 | 76.0 |
| 0.01 | 70.4 | 79.7 |
| 0.02 | 67.2 | 84.1 |

So sigma 0.02 nearly reaches raw dialogue's H@10 of 85.0 with zero new information.

**Fixes tested on saved queries [Measured here; R@10 and H@10 on all 2,064]**

Scores use cosine similarity and embeddings are L2-normalized. "Current" is the saved PlugIR query at that round.

| Method | R@10 r5 | R@10 r10 | H@10 r5 | H@10 r10 | BRI | Test-half R@10 r10 change vs PlugIR (95% CI) |
|---|---|---|---|---|---|---|
| PlugIR current query (reference) | 76.8 | 74.3 | 88.7 | 91.5 | 0.767 | n/a |
| normalize(current + 0.25·caption) | 80.1 | 80.8 | 88.5 | 91.7 | 0.770 | not computed (test R@10 80.4) |
| normalize(current + 0.5·caption) | 81.9 | 83.3 | 88.2 | 91.4 | 0.789 | not computed (test R@10 83.3) |
| **normalize(current + caption)** | 83.3 | **84.4** | 87.3 | 90.3 | 0.850 | **+10.37 (+8.24, +12.50)** |
| normalize(current + 2·caption) | 82.0 | 83.0 | 84.6 | 87.3 | n/a | not computed |
| Caption + mean(last 3 queries) | 82.8 | 84.7 | 85.1 | 88.6 | n/a | not computed |
| Caption + mean(queries 1..t) | 82.0 | 84.4 | 83.6 | 86.1 | n/a | +10.37 (+7.95, +12.69) |
| Mean(queries 0..t), per-round accumulation | 81.7 | 82.7 | 85.5 | 88.2 | n/a | +7.85 (+5.81, +9.88) |
| Mean(queries 1..t), no separate caption | 79.8 | 81.3 | 86.0 | 88.3 | n/a | not computed |
| Exponential moving average of scores, lambda 0.3 | 81.8 | 80.1 | 86.5 | 89.9 | n/a | +5.14 (+3.49, +6.78) |
| Mean(last 3 queries), rolling | 78.5 | 76.3 | 87.3 | 90.5 | n/a | +1.55 (+0.19, +2.91) |
| Keep best previous query, chosen by top-1 z-score | 77.6 | 77.7 | 83.1 | 84.9 | n/a | +3.39 (+0.97, +5.81) |
| Raw dialogue concat + caption | 75.3 | 77.0 | 80.5 | 83.2 | n/a | +3.20 (+0.10, +6.20) |
| Mean(raw concat 0..t) | 73.6 | 73.4 | 79.4 | 81.3 | n/a | −2.03 (−5.23, +1.16) |
| Caption + last 3 raw QAs, re-embedded | 65.7 | 63.6 | 83.1 | 88.3 | n/a | −11.34 (−14.73, −7.95) |

- R@1 at round 10 also rises from 45.1 (PlugIR) to 55.7 (current + caption). Cumulative H@1 falls from 71.2 to 67.2 [Measured here].
- **Validity checks [Measured here]:**
  - Using the repo's own `ranks_for_targets` gives the same result.
  - Adding the query to itself returns exactly PlugIR's curve.
  - Fusing the query with *another target's* caption collapses R@10 to 34.8, and fusing the caption with another target's query gives 37.5, so there is no leak through the fusion.
  - Dev and test agree (84.1 and 84.6).
- **Where the gain comes from [Measured here, round 10]:** both lists hit 59.8%, caption only 11.3%, PlugIR only 14.5%, neither 14.3%. The fused query keeps every both-hit case and captures most of the disjoint 25.9 points. It also rescues 1.8 points that neither list had. R@100 rises from 94.7 to 97.6.
- **Hubness does not explain it [Measured here]:** the share of top-10 slots taken by the most frequent 1% of retrieved images is similar across queries: caption 3.4%, PlugIR 3.8%, raw 4.5%, fused 3.3%.
- MAQIU's table reports MHR@10, the mean of Hit@10 and Recall@10, on the same style of data. Its round-10 values are 82.92 (PlugIR), 84.96 (MAQIU, trained, reconstructed dialogue) and 87.45 (MAQIU, original dialogue) — [Chen et al., MAQIU, preprint 2026](https://arxiv.org/html/2605.17365v1). Its PlugIR row matches this replay: (74.3+91.5)/2 = 82.9. The current + caption replay gives (84.4+90.3)/2 = 87.35 [Measured here] with no training.

### Inferences
- **R@10 falls for two reasons.** Later text moves the embedding away from caption-style input, and the first-stage ranking keeps reshuffling near rank 10. Cutting PlugIR's round-10 query to 35 tokens adds 2 points, while fusing with the caption adds 10. So anchoring seems to matter more than length alone.
- **Why this beats paraphrase fusion.** The earlier project plateau near 71 came from fusing paraphrases that add no new information. Here the rounds contain real new facts, while the caption keeps the query anchored. I have not tested this mechanism directly.
- **Hits and Recall trade off through churn.** Stable fusion lowers the "lottery" effect. Weight 0.25 gives the best dominance over PlugIR at round 10 (R@10 80.8, H@10 91.7), though BRI stays level at 0.770 vs 0.767. Weight 1 gives the best R@10 but worse BRI (0.850). Weight should be declared before the live test and reported as a curve.
- **Status: cheap on saved dialogues.** The core test took about 1–4 minutes on an M4 CPU with embeddings cached. Encoding 22,704 PlugIR queries took 264 s at 8 threads [Measured here].
- **Live-loop risk.** PlugIR's queries came from gpt-3.5-turbo. The project's small local Qwen has repeated captions 79% of the time on one prompt (`search_strategies.py` comment), so a local rewriter may gain less. Run current + caption inside the live loop to find out; it adds about 10 ms per round [Estimate from the encoding rate above].

### Gaps
- I found no paper that reports caption + reformulation embedding fusion on chat-based retrieval, so this rests only on my replay. It needs a live-loop check before being claimed as a result.
- No published analysis isolates the mechanism inside BLIP's encoder for long dialogue (position effects versus CLS-pooling saturation). The truncation table shows only an association.
- Weights were swept, and dev-based selection was applied only within the z-score family (`plug+capz`, best w=1.0). The 0.25 and 0.5 rows are descriptive.

## Multi-query per-round fusion: caption and each answer as separate evidence, Bayesian or product-of-experts combination, and negative evidence

### Takeaway
Per-QA score fusion gives real but smaller gains than fusing LLM-rewritten queries. Added naively it barely helps. **Handling "no" answers is the part that matters.** Embedding them additively hurts. Dropping them gives +3.7 points at round 10, and subtracting the question-only score gives +5.8 points versus caption only [Measured here]. Bayesian and product-of-experts forms reduce to this same weighted log-score sum. All of it is testable on saved dialogues.

### Cited Findings
**Formula tested:** `score(i, t) = z(caption) + w · Σ_{r≤t} z(QA_r)`, with z-scoring per query over all 50K images. The best weight is small: w=0.1 by dev mean R@10.

**Results at round 10 [Measured here; all 2,064; R@10 / H@10; CI is test-half R@10 change vs caption only]**

| Dialogue | Concat | Sum all QAs | Drop "no" | Subtract question score on "no" |
|---|---|---|---|---|
| VisDial human/human | 59.4 / 85.0 | 72.2 / 78.3 (+0.78; −1.16, +2.62) | 74.8 / 78.4 (+3.68; +1.94, +5.43) | **76.5 / 79.7 (+5.81; +4.07, +7.56)** |
| Human questions, BLIP-2 answers | 57.9 / 83.9 | 69.9 / 77.2 at w=0.1 | 74.4 / 77.4 (+3.68; +2.23, +5.23) | 75.9 / 79.2 (+5.33; +3.78, +7.07) |
| ChatGPT questions, BLIP-2 answers | 62.8 / 86.2 | 72.7 / 78.4 (+1.45; −0.19, +3.20) | 74.1 / 78.4 (+3.10; +1.36, +4.84) | 74.8 / 82.0 at half subtraction, w=0.2 (+3.97; +1.94, +6.01) |

Further VisDial variants at w=0.1 [Measured here]: dropping both "no" and "I don't know" gives 75.3 / 78.5. Subtracting the full QA embedding on "no" gives 76.0 / 79.5. Raw-cosine sum gives 73.3 / 77.9.

**Effect of one QA by answer type [Measured here on VisDial, w=0.2, 20,640 QAs]**

The answer type uses my regex labels: 24.8% yes, 29.3% no, 7.5% I-don't-know, 38.4% open.

| Answer type | Mean change in log target rank when added (negative is better) | Target rank improves | Target rank worsens |
|---|---|---|---|
| Open ("what color...? red") | −0.064 | 27.9% | 20.3% |
| Yes | −0.013 | 25.3% | 25.2% |
| I don't know | +0.058 | 17.4% | 31.1% |
| No | +0.068 | 16.7% | 30.6% |

Subtracting the question on a "no" has a mean change near zero for a single QA (+0.002 in log rank), compared with +0.068 for adding the QA. The improvement shows up mainly once many rounds accumulate.

**Literature on negation and negative feedback**
- CLIP-style models treat negation poorly: "this is not a photo of a {class}" still retrieves that class. This comes from a search summary that did not identify which paper said it, and ["Not Just What's There," preprint 2026](https://arxiv.org/html/2602.21035) is the likely source, unconfirmed. Learned fixes exist but need training, for example CoN-CLIP's matching accuracy of 99.70% vs 65.70% for CLIP on CC-Neg, which is matching rather than retrieval — [Singh et al., "Learn 'No' to Say 'Yes' Better," preprint 2024](https://arxiv.org/html/2403.20312v1).
- Original CLIP's joint "Retrieval and Negation" Top-1 on NegBench is 39.4 / 40.3 (with Qwen3-VL-8B and 32B as judges), against 51.7 / 53.1 for NegCLIP — [Sammani et al., "When Negation Is a Geometry Problem," preprint 2026](https://arxiv.org/html/2603.20554).
- A paper note reports that naive embedding subtraction behaves poorly because text embeddings share a bias — [secondary note on "Seeing What's Not There," ICLR 2026](https://en.papernotes.org/ICLR2026/multimodal_vlm/seeing_whats_not_there_negation_understanding_needs_more_than_training/). I did not read the primary paper. Another secondary note says a score correction helped negation accuracy but left retrieval recall unchanged — [note on "What CLIP Knows but Cannot Say," ECCV 2026](https://en.papernotes.org/ECCV2026/multimodal_vlm/what_clip_knows_but_cannot_say_recovering_negation_from_frozen_intermediate_feat/).
- In classic IR, language-model negative feedback tends to beat vector-space approaches, and multiple negative models are an effective heuristic. This is text retrieval on TREC data — [Wang, Fang & Zhai, SIGIR 2008](https://www.eecis.udel.edu/~hfang/pubs/sigir08.pdf) (abstract-level summary via [search record](https://experts.illinois.edu/en/publications/a-study-of-methods-for-negative-relevance-feedback/)).

**Bayesian combination**
- Keh et al.'s belief update is `P(y | x^t, q, r) ∝ P(r | x^t, y, q) · P(q | x^t, y) · P(y | x^t)`, with VQA supplying the answer likelihood — [Keh, Chiu & Fried, Findings of NAACL 2024](https://ar5iv.labs.arxiv.org/html/2311.08584); [ACL Anthology](https://aclanthology.org/2024.findings-naacl.276.pdf).

**Contrary evidence**
- A video interactive-retrieval paper rejected similarity and rank aggregation because they "performed poorly in initial experiments" and concatenated queries with [SEP] instead — [Liang & Albanie, "Simple Baselines," ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Liang_Simple_Baselines_for_Interactive_Video_Retrieval_with_Questions_and_Answers_ICCV_2023_paper.pdf). It gives no numbers for the rejected methods. It covers Recall@1 on video, so it may not transfer.

### Inferences
- **Product of experts is the same formula.** If each piece of evidence gives `p_r(i) ∝ exp(s_r(i)/τ_r)`, the product of experts ranks by `Σ s_r(i)/τ_r`. So the z-scored sum is already a tempered product-of-experts, with w as the inverse temperature. A separate "Bayesian" version only adds something once it uses per-answer likelihoods (see the answerer section).
- **Why bare per-QA fusion is weak.** "is the photo in color? yes" is not caption-like text. The 10-point reformulation gain versus the +0.8 from raw QA sum suggests rewriting each answer into a short declarative sentence before embedding, then summing. This is an untested idea with the highest upside in this family.
- **Treat the subtraction result carefully.** Subtracting a question's score may partly remove the generic "this topic" signal rather than encode true negation. It also relies on the small weight. Use a fixed w across conditions, and compare with drop-"no" as the safe baseline.
- **Status of each idea:**
  - Per-QA sum, drop-"no", subtract-question: **cheap on saved dialogues.** Encoding ran in minutes and the 90-configuration evaluation loop took about 3 minutes [Measured here]. Encoding 20,640 questions took 41 s. Encoding QAs took 396 s, probably inflated by the laptop sleeping mid-run.
  - Declarative rewrite + sum: **saved dialogues but needs a local LLM.** Roughly 3–6 hours for all 20,640 QAs at 0.5–1 s each, or about 10 minutes for 500 targets' first 2 rounds [Estimate].
  - Fusing the current reformulation + caption + negative-question subtraction: **requires the live loop**, because PlugIR's saved queries and VisDial QAs come from different dialogues. PlugIR's saved questions and answers were not in the project's replay files, so I tested no combined version. I did run PlugIR + VisDial QA scores (R@10 76.3–77.1) but this mixes dialogues and **should not be reported as a method**.

### Gaps
- I found no paper that tests per-answer score fusion or negative-answer subtraction on ChatIR-style retrieval. Evidence here is my replay plus indirect work.
- I did not verify the primary text of the ICLR 2026 and ECCV 2026 negation papers.
- The regex classifier for answer types has not been hand-audited. For example, "not really" counts as "no" and "maybe" counts as I-don't-know.

## Using answers to rerank the current top-k only: verification with BLIP ITM or a small VLM

### Takeaway
Limiting answer fusion to a top-k pool using ITC scores gives no measurable benefit over fusing across all images, so filtering only pays off if the verifier is better than ITC. BLIP's ITM head is the sensible first verifier because reranking must promote images from ranks 11+ into the top 10. Pointwise yes/no VLM verification has weak or negative zero-shot evidence. **I did not test ITM or VLM verification**, because the repo has image vectors only, with no image files on disk.

### Cited Findings
- [Measured here, ITC only, caption pool, VisDial answers, z-sum w=0.1] R@10 / H@10 at round 10: pool 20: 71.8 / 76.0. Pool 50: 72.0 / 78.0. Pool 100: 72.2 / 78.2. Pool 500: 72.2 / 78.3. No pool: 72.2 / 78.3.
- [Measured here] The room for reranking at round 10, as the share of targets in ranks 11–100 (R@100 minus R@10): caption 22.7 points, PlugIR 20.4, current + caption 13.2.
- BLIP's own COCO retrieval pipeline reranks the top k=256 with ITM after ITC, per the earlier notes — [BLIP, ICML 2022](https://ar5iv.labs.arxiv.org/html/2201.12086). This use is for captions, not QAs.
- Simple Baselines reranks top-K candidates with an image-text matching head, on video — [Liang & Albanie, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Liang_Simple_Baselines_for_Interactive_Video_Retrieval_with_Questions_and_Answers_ICCV_2023_paper.pdf).
- Pointwise yes/no VLM reranking fell below the first stage (hit@1 69.50 vs 74.85), while a single multi-candidate choice prompt rose to 76.76. This used Qwen3.8-27B, zero-shot, K=16, at 3.10 and 3.97 s per query — [Liu, Zhang & Xiao, "Multimodal Reranking Is a System One Decision," technical report](https://github.com/Ryenhails/rerank-as-decision). The model is far larger than the project's hardware allows, and the report is not peer-reviewed.
- UniRank scores with the difference of yes and no token confidences, passed through a sigmoid — [UniRank, preprint 2026](https://arxiv.org/html/2603.29897v1). PinPoint reranks the top-N with Qwen2.5-VL-7B by yes-minus-no logit difference, but I could not extract its numbers — [Mahadev et al., PinPoint, preprint 2026](https://arxiv.org/pdf/2603.04598).
- A verifier built on BLIP-2 or a similar model may be weak on negative phrasing. MERLIM reports BLIP-2 (FlanT5xl) relationship accuracy of 83.62% in affirmative form but 48.80% in negative form on its random set. InstructBLIP goes from 91.17% to 19.60%, and LLaVA-1.5 from 55.59% to 68.85% — [Villa et al., MERLIM, preprint](https://arxiv.org/html/2312.02219).

### Inferences
- **Reordering within the top 10 cannot change R@10.** A verifier only helps by promoting from ranks 11–100, or by pushing out a false top-10 image. Spend the budget on K around 50, not K=10.
- **A proposed ITM test (untested).** At round t, take the top 50 from current + caption and compute `ITM(rewritten answer sentence, image)` for each answered round. Add it to the ITC score with a small dev-tuned weight. Phrase answers affirmatively, and only verify "no" answers by checking the positive statement and penalizing a match.
- **Costs, all [Estimate]:**
  - The 256-d cache cannot feed ITM, which needs vision-tower tokens, so images must be fetched on Colab. Round-10-only ITM with the final query and K=50 is about 100K pairs, about 1 hour on a T4 including image encoding.
  - Verifying 10 answers per candidate is about 1M pairs, or several hours. Use a 500-target subset first (about 30 minutes).
  - A 2B VLM at 0.1–0.3 s per pair with K=20, 3 answers, 2,064 targets is about 124K pairs, or 3–10 GPU-hours. Try 200 targets first.
- **Status:** testable on saved dialogues, needs images but **not the live loop**. Inside a live loop it adds cost per round, so do it only at the final round, or only for answers from open questions.

### Gaps
- I found no paper that verifies dialogue answers against candidates in ChatIR-style retrieval and reports R@10 or Hits@10.
- No per-pair ITM timing is published that I could find. Run a 100-pair timing test first.
- I could not extract PinPoint's reranking numbers.

## Which questions best separate the top candidates: cheap proxies without a VQA model

### Takeaway
My offline test of question-candidate similarity variance found no usable signal: it landed in the same band as the deliberately reversed proxy. Measured differences by answer type support a simpler rule: **prefer open, attribute-style questions over yes/no ones**. The most promising proxy remains splitting candidate captions by predicted answer, but that needs an LLM or a caption-based test and has not been tested here.

### Cited Findings
**Offline proxy test [Measured here; VisDial, all 2,064; R@10 after B chosen QAs]**

At each step the proxy picks from the unused VisDial questions, seeing only the question text and the current top-20 or top-50 image vectors. Fusion is z-sum at w=0.2, which I fixed in advance and which is above the dev-best w=0.1. So absolute values here are not the best achievable.

| Selection | B=1 | B=2 | B=3 | B=5 |
|---|---|---|---|---|
| VisDial order | 72.09 | 72.00 | 70.98 | 70.54 |
| Random | 72.00 | 72.09 | 71.71 | 71.08 |
| Max variance over top-20 | 71.17 | 72.14 | 71.90 | 70.64 |
| Max variance over top-50 | 71.46 | 72.29 | 71.51 | 70.93 |
| Max posterior-weighted variance, top-20 | 72.09 | 72.43 | 71.66 | 70.98 |
| Min variance (reversed sanity check) | 72.14 | 71.56 | 71.61 | 70.30 |
| Oracle using the target (upper bound) | 81.20 | 84.74 | 85.90 | 84.79 |

The oracle is an upper bound only: it chooses using the target's rank and sees answers. It also includes lucky noise, as in the noise test above.

**Published methods with candidate-split logic**
- Uncertainty of Thoughts rewards questions that split the possibility set evenly, using entropy-based information gain from simulated answers. It reports an average 38.1% improvement in task success over direct prompting across medical diagnosis, troubleshooting and 20 Questions, with no image retrieval — [Hu et al., NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2b0e14abd8128e6bf98b6b0bec1cfcbf-Abstract.html). Code: zhiyuanhubj/UoT.
- White et al. turn candidate captions into polar questions, predict answer likelihoods with a learned classifier, and pick by expected information gain. The abstract reports better success in a guessing game with synthetic and human answerers, with no supervised question-answer data — [White et al., EMNLP 2021](https://arxiv.org/abs/2110.09779).
- Keh et al. found open-ended questions with presupposition handling outperform polar ones. In self-play, accuracy / turns were 0.93 / 1.55 (open, easy) vs 0.78 / 3.81 (polar, easy), and 0.83 / 2.46 vs 0.69 / 3.60 on hard. This is on small candidate sets of images, not 50K — [Keh, Chiu & Fried, Findings of NAACL 2024](https://ar5iv.labs.arxiv.org/html/2311.08584).
- Open LLMs often produce low-information questions, measured by expected information gain, and preference optimization can improve this — [Mazzaccara, Testoni & Bernardi, Findings of EMNLP 2024](https://arxiv.org/abs/2406.17453). The abstract gives no number.
- Simple heuristics can do well. In video retrieval, a template rule ("who is doing what in what place") reached R@1 67.9 vs a 43.3 BLIP baseline on MSR-VTT, and 74.2 vs 44.2 on MSVD. LLM question generation from the query alone reached 62.2 and 68.7 — [Liang & Albanie, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Liang_Simple_Baselines_for_Interactive_Video_Retrieval_with_Questions_and_Answers_ICCV_2023_paper.pdf).
- [Measured here] ChatIR's ChatGPT/BLIP-2 dialogue has 67.9% open answers, 25.8% "no" and 5.9% "yes". Human questions with BLIP-2 answers have 28.9% open, 42.0% "no" and 28.8% "yes". With the same fusion (z-sum, w=0.1), ChatGPT questions reach R@10 72.7 vs 69.9 at round 10. Question and answer styles are confounded here.

### Inferences
- **Why similarity variance probably fails.** `cos(question, image)` measures topical match, not what the answer would be. A question can vary across candidates without its answer doing so.
- **Cheap rule (no VQA, immediately usable):** tell the LLM to generate attribute or "what/which/how many" questions, and penalize polar ones unless no other question is available. Backing: the open-answer row above, plus Keh et al. Status: **live loop**; zero added compute.
- **Candidate-split algorithms a student could implement, ordered by cost. None has been tested here:**
  1. **Caption word split [Estimate: under 1 ms per question].** Take the top-20 candidate captions and the question's main noun. Let p be the fraction of captions containing it, optionally rank-weighted. Score with binary entropy H(p), and pick the highest. Only handles presence or absence.
  2. **LLM answer-prediction entropy [Estimate: 10–20 s per round with a local LLM].** Ask the local LLM to answer each of N questions from each candidate cluster's caption, 10 clusters at most, with "unknown" allowed. Score by the entropy of the answer distribution, excluding "unknown." Batching all N×clusters into one structured prompt reduces calls.
  3. **ITM statement split [Estimate: under 1 s per round on a T4 with cached features; requires images].** Rewrite each candidate question as a statement, compute ITM over the top-20, and score by the entropy of the thresholded split.
- **Status.** Variance proxies: **cheap**, already tested, about 3 minutes shared with the fusion run, stop here. Items 1–2 can be partly tested offline by ranking ChatGPT_BLIP2's saved questions, which needs caption text for candidates. PlugIR's `visdial_captions.json` was noted as a possible source in earlier notes; I did not open it. Measuring true benefit needs the **live loop**.
- **Caution on offline selection.** Choosing among 10 fixed human questions is a weak test, because humans did not write them to separate these candidates. It cannot rule out a proxy working with LLM-generated questions.

### Gaps
- No paper was found that uses caption-split selection on 50K-image retrieval with an R@10 or Hits@10 result. Ask-to-Retrieve is the closest, and earlier research already covered it.
- I found no published evaluation of question-candidate similarity variance. The test above is the only evidence, and I did not compute CIs for it. All non-oracle gaps are around 1 point or less, within rough sampling noise for this sample size.

## Answerer accuracy: BLIP-2 flan-t5 vs. small VLMs, measured errors, and down-weighting wrong answers

### Takeaway
I found no paper reporting answerer error rates in chat-retrieval simulation. As a substitute, I compared ChatIR's released BLIP-2 answers with VisDial human answers on the same 20,640 questions: **they disagree on 21.2% of yes/no questions, and BLIP-2 almost never says "I don't know" (0.31% vs 7.45%)**. The retrieval cost is modest (about 0.4–2.3 points at round 10). The most practical defense is dropping or down-weighting "no" answers and non-answers, since BLIP-2 overuses "no".

### Cited Findings
**Human vs. BLIP-2 on the same questions [Measured here; ChatIR's `Human_BLIP2.json` vs `VisDial_v1.0_queries_val.json`, aligned by question text, n=20,640]**
- Exact string match: 35.9%. On open answers: 1,003 / 7,934 = 12.6%. Exact match undercounts agreement, since synonyms and longer human answers count as misses.
- Among questions both answered with yes or no (n=11,038): 21.15% disagreement. Human yes → BLIP-2 no: 1,391 cases. Human no → BLIP-2 yes: 943 cases.
- BLIP-2 says "no" 42.0% of the time, against 29.3% for humans.
- Of 1,538 questions where the human said roughly "I don't know," BLIP-2 said "no" on 677 (44%), gave an open answer on 531 (35%), said "yes" on 314 (20%), and also said it did not know on only 16 (1%).
- BLIP-2 gave "yes" or "no" to 2,584 questions (12.5% of all) that humans answered with open text.
- Humans are not ground truth here. A human-vs-human baseline is unavailable, so 21% is a **disagreement rate, not an error rate**.
- Dialogues come from [ChatIR's released files](https://github.com/levymsn/ChatIR): `dialogues/Human_BLIP2.json`, `dialogues/ChatGPT_BLIP2.json`, and others.

**Effect on retrieval [Measured here; same questions, round 10, R@10 human vs BLIP-2 answers]**

| Method | Human answers | BLIP-2 answers | Gap |
|---|---|---|---|
| Concat | 59.4 | 57.9 | 1.5 |
| Sum all QAs, w=0.1 | 72.2 | 69.9 | 2.3 |
| Drop "no", w=0.1 | 74.8 | 74.4 | 0.4 |
| Subtract question on "no", w=0.1 | 76.5 | 75.9 | 0.6 |

H@10 for concat: 85.0 vs 83.9.

**Published evidence**
- ChatIR reports "a small domain gap between BLIP2 and Human answerer (but with similar trend)." Human answers average 25.29 unique tokens vs 8.24 for BLIP-2, and the authors say BLIP-2 results may underestimate true performance — [Levy et al., NeurIPS 2023](https://ar5iv.labs.arxiv.org/html/2305.20062).
- BLIP-2 zero-shot accuracy on VQAv2 (val / test-dev): ViT-g FlanT5XXL 65.2 / 65.0, ViT-L FlanT5XL 62.6 / 62.3. The extracted table layout was somewhat garbled, and the paper gives no value labeled for the exact PlugIR checkpoint — [Li et al., BLIP-2, arXiv](https://ar5iv.labs.arxiv.org/html/2301.12597) (ICML 2023 by my recollection; the fetched page lists arXiv only).
- VQA accuracy understates quality. Human judges scored BLIP-2 and PromptCap answers at 0.7552 on average, and the failure-mode analysis lists "multiple answers" at 34.25%, over- or under-specifying at 27.75%, and synonyms at 21.0%. Those categories come from cases flagged wrong by VQA accuracy but rated correct by humans — [Mañas, Krojer & Agrawal, preprint 2024](https://arxiv.org/html/2310.02567v2).
- MERLIM describes BLIP-2 as "less prone to hallucination," with higher precision and lower recall. On relationship questions in affirmative / negative form on its random set: BLIP-2 83.62% / 48.80%; LLaVA-1.5 55.59% / 68.85%; InstructBLIP 91.17% / 19.60%. Average object-recognition F1 for BLIP-2 is 40.55% — [Villa et al., MERLIM, preprint](https://arxiv.org/html/2312.02219).
- Simulators can match or beat humans in some tasks. Keh et al. show higher self-play accuracy than human accuracy (0.93 vs 0.83 on easy), and suggest VQA models catch tiny details. For relevance, they approximate "no answer" as the average of VQA "no" probabilities over yes/no questions from the question's subjects; in self-play BLIP answers "No Answer" when at least half of those get "no" — [Keh, Chiu & Fried, Findings of NAACL 2024](https://ar5iv.labs.arxiv.org/html/2311.08584).
- In a 50-video user study, heuristic R@1 was 66.0 with a VideoQA answerer, 60.0 with a captioner + LLM, and 69.0 with human answers. Average answer time: 0.1 s, 8.0 s and 5.7 s respectively — [Liang & Albanie, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Liang_Simple_Baselines_for_Interactive_Video_Retrieval_with_Questions_and_Answers_ICCV_2023_paper.pdf).
- DIR-TIR uses Qwen2.5-VL-7B as the simulated user; no answer accuracy was found on the page — [Zhen & Zeng, preprint 2025](https://arxiv.org/html/2511.14449).
- Small VLMs: Moondream2 has about 2B parameters. Its card reports TextVQA 76.3, CountBenchQA 86.4 and others, with no VQAv2 score — [Moondream2 model card](https://huggingface.co/vikhyatk/moondream2). SmolVLM's paper gives no VQAv2 comparison in what I saw — [SmolVLM, preprint 2025](https://arxiv.org/pdf/2504.05299).

**Handling wrong answers**
- Noise-tolerant product search adds a per-question error term `h(e)` with weight β to the question objective. With 10% wrong answers it outperformed the best matching baselines after 3 questions, and with 20% wrong answers after 6 — [Zou & Kanoulas, CIKM 2019](https://ar5iv.labs.arxiv.org/html/1908.11733). This is product search, not images.
- For VLM calibration, sampling-based confidence generally beats likelihood-based, but with no clear winner. The authors propose Avg BLEU, which combines both — [Eisenschlos et al., Findings of ACL 2024](https://arxiv.org/abs/2406.00980).
- A search summary reports that Self-Prompting had the lowest calibration error on BLIP models while mean token probability was best for LLaVA-1.5. It did not identify the paper, and I did not confirm the claim; ["Selective 'Selective Prediction'," preprint 2024](https://arxiv.org/pdf/2402.15610) is one candidate source. Treat this as a lead only.

### Inferences
- **Keep BLIP-2 flan-t5-xl for comparability, and pair it with a guard.** PlugIR used it (per earlier notes), and no evidence shows a small VLM is more accurate at this. Use a small VLM only as a robustness check.
- **Non-answer handling should not rely on BLIP-2 saying "I don't know."** It almost never does. Practical options, cheapest first:
  1. **Drop "no" answers or score them by subtraction** in fusion, with no confidence needed. Offline this narrowed the human-vs-BLIP-2 gap from 2.3 to 0.4–0.6 points. Status: **cheap on saved dialogues, done.**
  2. **Yes/no confidence weight.** Use `conf = |P(yes) − P(no)|` from BLIP-2's first-token probabilities, normalized over those two tokens, and multiply `w` by conf. Only target images need to be loaded: 2,064 images, about 20K answers, about 30–60 minutes on a T4 [Estimate]. Status: **no live loop needed, but requires target images and re-running BLIP-2 on saved questions.**
  3. **Answerability gate.** Ask "Can this be seen in the image? yes or no" first, and if "no" treat the round as non-informative. This doubles answerer calls. Unverified. Status: **same as 2.**
  4. **Consistency check.** Ask twice with different wording and discard disagreements. This doubles answerer calls. Unverified.
- **Noise-injection test (cheap).** Flip polarity on 10%, 20% and 30% of yes/no answers in VisDial, encode, and plot R@10 and H@10. About 5–10 minutes of encoding [Estimate]. This gives the error-to-retrieval curve the literature lacks.
- **Realism note.** A zero-shot simulated answerer sees the target directly and answers tersely. A strong score under this answerer may not transfer to real users, in either direction.

### Gaps
- I found no study reporting BLIP-2 or VLM error rates inside a chat-retrieval simulation, nor one injecting a controlled answer error rate and reporting Hits@10.
- I found no head-to-head on VQAv2 for BLIP-2 flan-t5-xl vs Moondream2, SmolVLM or Qwen2.5-VL, and no evidence on their abstention behavior.
- I found no evidence of BLIP-2 first-token confidence calibration specifically on yes/no questions.

## Fair per-round evaluation pitfalls when comparing to PlugIR's published or replay curves

### Takeaway
Compare fixed-round R@10, H@10 and BRI curves on the same 2,064 targets and 50K pool, and state whether results come from replay or a closed loop. **A post-hoc fused replay of PlugIR's queries is not the same as a live method.** Hits@10 alone should never decide a comparison, because noise alone gets close to raw dialogue's Hits@10.

### Cited Findings
- **Published vs replay.** PlugIR's Table 12 R@10 and H@10 match this project's replay exactly at nearly every round. Clean Hits@10 is reported as 91.5 in Table 12 and 91.81 in Table 4 of the same paper; this replay gives 91.47. BRI: 0.7674 in the paper, 0.7674 here — [PlugIR](https://ar5iv.labs.arxiv.org/html/2406.03411); [Measured here].
- **Published fine-tuned reference.** FT reaches R@10 79.5 and H@10 86.4 at round 10 in Table 12. Table 4 lists clean FT Hits@10 at 87.98, so the same paper differs between tables here too. For the zero-shot baseline, ZS Hits@10 of 84.98 matches this replay — [PlugIR](https://ar5iv.labs.arxiv.org/html/2406.03411); [Measured here].
- **Hits inflation.** See the noise test in the first section: noise sigma 0.02 gives R@10 67.2 and H@10 84.1 [Measured here]; PlugIR warns of the same effect — [PlugIR](https://ar5iv.labs.arxiv.org/html/2406.03411).
- **Trade-off visible only with several metrics.** Current + caption has R@10 84.4, H@10 90.3, BRI 0.850. PlugIR has 74.3, 91.5, 0.767 [Measured here]. Which is "better" depends on the metric.
- **Other papers use other metrics.** MAQIU's table reports MHR@10, the mean of Hit@10 and Recall@10, not either alone. Its zero-shot original-dialogue value of 72.19 at round 10 equals (59.4+85.0)/2 — [MAQIU, preprint 2026](https://arxiv.org/html/2605.17365v1). ChatIR's metric is hit rate up to each round, and chats stop once the target reaches the top-k — [Levy et al., NeurIPS 2023](https://ar5iv.labs.arxiv.org/html/2305.20062); [ChatIR eval.py](https://raw.githubusercontent.com/levymsn/ChatIR/main/eval.py).
- **Tokenizer limits differ.** Our 512, ChatIR's 200, and BLIP's own 35 [sources in the first section]. On raw dialogue this alone changes round-10 R@10 by up to 7.9 points [Measured here].
- **Dialogue order differs across ChatIR files.** `Human_BLIP2.json` has the same questions as VisDial, but in a different order in all 2,064 dialogues [Measured here]. Per-round human vs BLIP-2 comparisons are therefore invalid before round 10. Only round 10 uses the same question set.
- **Answer-source and questioner differences.** PlugIR used gpt-3.5-turbo and BLIP-2 flan-t5-xl with greedy decoding, per earlier notes. MAQIU's results also differ by dialogue source: at round 10 its original-dialogue value is 87.45 and its reconstructed value is 84.96 — [MAQIU](https://arxiv.org/html/2605.17365v1).

### Inferences
**Checklist for the final report**
1. **Label each curve:** closed-loop live, or replay. A fused replay does not change the questions asked, so it cannot show how better rankings would change later questions. The live effect could go either way.
2. **Compare at fixed rounds, and declare them in advance.** Report rounds 0, 1, 2, 3, 5 and 10. PlugIR's 76.8 peak at round 5 is only a fair comparator if your method also reports round 5. Never pick each method's best round after seeing labels.
3. **Report all of R@10, H@10, BRI, plus R@1 and R@100** with a noise-floor row (caption + noise) to show how much Hits comes from churn alone. A row using sigma 0.02 is an easy reference.
4. **Use paired tests on the same targets,** with bootstrap CIs on deltas. For 2,064 targets, a rough unpaired standard error on R@10 is about 1 point [Estimate]. Treat gaps under about 1.5 points as noise unless paired CIs say otherwise.
5. **Fix hyperparameters on a dev split,** or declare them in advance. Reuse the same split across all methods, and report the number of configurations tried. The pilot tried about 90.
6. **Do not cross dialogues.** Fusing PlugIR queries with VisDial QAs looks fine numerically (H@10 up to 92.1) but no system ever produced that information set.
7. **Match the pipeline when claiming to beat PlugIR:** same 50K pool, 2,064 targets, BLIP checkpoint and revision, tokenizer limit, and answerer. Run PlugIR-style concat or reformulation inside your own live loop with your own LLM as the real baseline, and cite the published curve as secondary. A local LLM could be weaker than gpt-3.5-turbo; do not credit or blame the method for that.
8. **No early stopping** when reporting R@10 per round. Stopping is compatible with cumulative Hits but leaves later R@10 undefined.
9. **Do not compare MHR@10 with R@10 or H@10.** Convert first where both exist.

**Suggested order for the Nov 16 and Nov 30 deadlines [my judgment]**
1. **Today, under 10 minutes, saved queries:** add current + w·caption to `run_evaluation.py` using `vector_output`, and reproduce the table above.
2. **By Nov 16, live loop on 200–500 targets:** caption, LLM questioner, BLIP-2 answerer, reformulation. Report plain reformulation vs w ∈ {0.25, 1} caption fusion. A 500-target, 10-round run is 5,000 question-answer pairs, so plan for several hours on a T4 and local LLM [Estimate]. Use the prompt rule favoring open questions as a separate arm if time allows.
3. **By Nov 16, saved dialogues:** noise injection, then declarative rewrite + sum on a subset.
4. **By Nov 30, if the live gain holds:** add negative handling (drop "no" as the default), caption-split question selection, and final-round ITM rerank at K=50. Add a BLIP-2 confidence weight only if time remains.

### Gaps
- I found no standard or published protocol for comparing post-hoc fused replay against closed-loop interactive retrieval.
- I did not verify the exact PlugIR live-run compute time on a T4 with a local LLM. The figures above are estimates.
- Whether a closed-loop system using fused rankings for candidate selection does better or worse than this replay is unknown until the live loop runs.
