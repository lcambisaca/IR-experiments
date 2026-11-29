# Reranking the top 50–100 candidates in text-to-image retrieval: scorers, depths, costs

Project setting: BLIP `Salesforce/blip-itm-large-coco`, ITC cosine (256-d) first stage, 50K candidate images, 2,064 VisDial captions. Caption-only R@10 71.1, R@100 93.8.

**Conventions.** "Measured" means a value printed in the cited source. "Estimate" means my own calculation or judgment, and it is always labelled. "Preprint" means arXiv only, or I could not confirm a peer-reviewed venue. All published COCO numbers use the 5K Karpathy gallery, about 10× smaller than this project's, so absolute values do not transfer. Only deltas and shapes of curves are useful.

**Local measurement (from `results/paraphrase/per_example.csv`, column `original_rank`, n = 2,064).** This histogram sets the ceiling for every method below.

| Target rank | Queries | % | Cumulative R@k |
|---|---|---|---|
| 1 | 864 | 41.9 | R@1 41.9 |
| 2–5 | 452 | 21.9 | R@5 63.8 |
| 6–10 | 152 | 7.4 | R@10 71.1 |
| 11–20 | 177 | 8.6 | R@20 79.7 |
| 21–30 | 95 | 4.6 | R@30 84.3 |
| 31–50 | 102 | 4.9 | R@50 89.2 |
| 51–100 | 95 | 4.6 | R@100 93.8 |
| 101–128 | 24 | 1.2 | R@128 95.0 |
| 129–256 | 61 | 3.0 | R@256 98.0 |
| >256 | 42 | 2.0 | |

So 469 targets (22.7 points) sit in ranks 11–100: 8.6 points in 11–20, 9.5 in 21–50, 4.6 in 51–100. Going from k = 100 to k = 256 would add 4.2 points of reachable targets at 2.56× the pair count.

## Q1. Measured ITC-only vs ITC+ITM on COCO, gain vs k, and seconds per pair

### Takeaway
Measured ablations do exist, though not for BLIP-1 on COCO. FIBER gives the only full k-sweep on COCO (R@10 90.11 ITC → 93.33 at k=20 → 94.35 at k=50 → 94.47 at k=100), and FiCo-ITR gives third-party dual vs dual+fusion numbers (+0.8 R@10 for BLIP-2, +2.7 for X-VLM). My estimate for this project is +3 to +7 R@10 from BLIP ITM at k = 100. That makes ITM the first experiment to run, at about 30–50 min on a T4 for all 2,064 queries (estimate).

### Cited Findings

**FIBER k-sweep: the best direct evidence on depth.** Dou et al., "Coarse-to-Fine Vision-Language Pre-training with Fusion in the Backbone," NeurIPS 2022 per my recollection of the venue (not confirmed in the PDF), Table 4, COCO text→image (IR). All values measured — [arXiv 2206.07643](https://arxiv.org/pdf/2206.07643)

| Configuration | IR@1 | IR@5 | IR@10 |
|---|---|---|---|
| FIBER-ITC (dual encoder) | 58.01 | 83.45 | 90.11 |
| FIBER-ITM (fusion encoder alone, all pairs) | 59.03 | 84.04 | 91.03 |
| Rerank-10 | 68.71 | 87.69 | 90.09 |
| Rerank-20 | 69.32 | 89.52 | 93.33 |
| Rerank-50 | 69.58 | 90.41 | 94.35 |
| Rerank-100 | 69.63 | 90.54 | 94.47 |
| ITC+ITM ensemble (summed, all pairs) | 69.73 | 90.66 | 94.59 |

- Rerank-10 leaves R@10 unchanged (90.09 vs 90.11), which empirically confirms the project's premise. The same paper shows Flickr30K IR@10 at 98.48 (ITC), 98.48 (k=10), 99.14 (k=20), 99.37 (k=50), 99.34 (k=100) — [arXiv 2206.07643](https://arxiv.org/pdf/2206.07643)
- The fusion encoder alone over all pairs (91.03) is far below ITC+ITM by summed scores (94.59), and the paper describes summing as bringing "huge improvements." The two signals are complementary even within one model — [arXiv 2206.07643](https://arxiv.org/pdf/2206.07643)
- FIBER is a fusion-in-the-backbone model, not an appended cross-encoder like BLIP's, so its gain may not transfer to BLIP in size.

**ALBEF k-sweep (Flickr30K only, average recall).** Li et al., "Align before Fuse," NeurIPS 2021, Table 6. Image retrieval: s_itc 90.95; k=16 93.64; k=128 93.99; k=256 93.95. Text retrieval: 97.30; 98.60; 98.57; 98.57. The paper concludes that ranking "is not sensitive to changes in k." The earlier notes flagged this ablation as unverified; it is now verified, but it is Flickr rather than COCO — [arXiv 2107.07651](https://arxiv.org/pdf/2107.07651)

**Third-party dual vs dual+fusion on COCO.** Williams-Lekuona & Cosma, "FiCo-ITR," arXiv 2407.20114 (preprint status as I read it; venue not confirmed), Table 2, text→image, measured. Its fusion step uses k = 256 for COCO — [arXiv 2407.20114](https://arxiv.org/pdf/2407.20114)

| Model | R@1 | R@5 | R@10 |
|---|---|---|---|
| BLIP-2 no-fusion | 63.5 | 86.1 | 91.8 |
| BLIP-2 with fusion rerank | 68.2 | 87.2 | 92.6 |
| X-VLM no-fusion | 54.4 | 81.5 | 88.8 |
| X-VLM with fusion rerank | 63.0 | 85.7 | 91.5 |

- On Flickr30K, BLIP-2's R@10 *falls* with fusion, 99.1 → 98.9, while R@1 rises 85.7 → 89.7. A fusion rerank is not guaranteed to raise R@10 — [arXiv 2407.20114](https://arxiv.org/pdf/2407.20114)

**BLIP-family measurements.**
- ReFIT, Reddy et al., arXiv 2305.11744 (preprint; page says "Under Review"), Table 5, MSRVTT text→**video** (1K): BLIP_ITC R@10 69.0, R@100 92.1; BLIP_ITM rerank over top-125 R@10 74.6, R@100 92.3; ReFIT 74.7 / 92.9. This is the closest analogue to this project, with an almost identical baseline curve (69/92 vs 71/94), though on video — [arXiv HTML](https://arxiv.org/html/2305.11744v2). One search summary labelled these columns R@1/R@5, while the fetched page labels them R@10/R@100. I use the page, whose labels are also the more plausible for these values.
- Vo, Shoer & Penamakuri, "Whispers from the Neighbors," arXiv 2610.33798 (preprint), BLIP-2 ViT-g fine-tuned on COCO, 2,500-image eval split (the 2,500 size is implied by the split rather than stated), T2I R@1: ITC 70.57; ITM rerank of top-16 73.74 (+3.2). R@5 and R@10 are not reported — [GitHub](https://github.com/nhatkhangcs/clip_consensus); [arXiv HTML](https://arxiv.org/html/2610.33798)
- BLIP-1 published with ITM: ViT-L R@1/5/10 65.1 / 86.3 / 91.8 ([BEiT-3 Table 5](https://arxiv.org/pdf/2208.10442)). NNN reports "BLIP ft. COCO" embedding-only image R@1 at 62.68 ([Chowdhury et al., EMNLP 2024](https://aclanthology.org/2024.emnlp-main.1257.pdf)). The difference (about +2.4 R@1) crosses papers, and I did not confirm NNN's BLIP variant, so it is only indicative.
- BLIP-2 uses k = 128 ([arXiv 2301.12597](https://arxiv.org/pdf/2301.12597)). A BLIP COCO config sets `k_test: 256` ([HF mirror](https://huggingface.co/spaces/sophiaaez/BLIPsinki2/blob/ed6162bcfa27b45f9cdbfcdf58c16620bb31ffb5/configs/retrieval_coco.yaml)).

**How LAVIS actually combines scores.** `compute_sim_matrix` takes `sims.topk(k=k_test)`, computes `score = model.itm_head(...)[:, 1]`, and writes `score + topk_sim` into the top-k cells; all other cells stay at −100 — [LAVIS source](https://raw.githubusercontent.com/salesforce/LAVIS/main/lavis/models/albef_models/__init__.py)

**Measured compute.**
- FiCo-ITR Table 6, A100 80GiB, k = 128, no custom batching: fusion rerank at 1K images / 5K texts took BLIP-2 2,376.89 s and X-VLM 370.48 s; at 10K/50K, 24,314.27 s and 3,707.37 s. Encoding 1K/5K took BLIP-2 93.27 s, X-VLM 12.42 s, BEiT-3 56.76 s, SCAN 6.47 s — [arXiv 2407.20114](https://arxiv.org/pdf/2407.20114)
- Stored fusion features per 1M/5M: BLIP-2 4,240.25 GiB, X-VLM 1,126.82 GiB — [arXiv 2407.20114](https://arxiv.org/pdf/2407.20114)
- Text pipeline for scale (Contriever + reranker): retrieve and rerank K=100 took 400 ms on GPU and 1,580 ms on CPU — [ReFIT](https://arxiv.org/html/2305.11744v2)
- OpenCLIP ViT-L-14-336 has the same 577-token count as BLIP ViT-L/16 at 384 px (my arithmetic). It encodes 76 images/s on a Titan RTX — [Jina benchmark](https://clip-as-service.jina.ai/user-guides/benchmark/)

### Inferences
- **Seconds per pair (estimate).** If FiCo's 2,376.89 s covers both directions (5K×128 + 1K×128 = 768K pairs), that is about 3.1 ms/pair for BLIP-2 and 0.48 ms/pair for X-VLM on an A100. If it covers only 1K×128, BLIP-2 is 18.6 ms/pair. The table does not say which, so treat 3–19 ms as the A100 bracket. For BLIP-1 ITM on a T4 I estimate 3–10 ms/pair for the BERT cross-attention pass once image tokens exist, and about 15–25 ms per image for the ViT (40–60 images/s, scaled down from the Titan RTX proxy). On M4 MPS I assume 2–4× slower than T4. On CPU I assume about 100–300 ms/pair with image encoding included. None of these were measured, so run a 100-pair timing test first.
- **Avoid storing image tokens.** 50K × 577 × 1024 fp16 is about 59 GB (also in the earlier notes). Instead, invert the pairs: group by unique image, run the ViT once per image, cross-attend all queries that retrieved it, and discard the tokens. ViT forwards become U unique images (U ≤ 50K) rather than 206,400.

| BLIP ITM at depth 100 (estimate) | Pairs | T4 | M4 16GB |
|---|---|---|---|
| 500 queries | 50,000 | 10–20 min | 30–60 min |
| 2,064 queries | 206,400 | 30–50 min | 2–3 h |

- **Expected gain for this project (estimate).** Published rescue rates, as a share of all R@10 misses: BLIP-2 9.8% (0.8/8.2), ReFIT 18% (5.6/31.0), X-VLM 24% (2.7/11.2), FIBER 44% (4.36/9.89). With 28.9 points of misses, these give +2.8, +5.2, +6.9 and +12.7. BLIP-1 has a BLIP-style appended cross-encoder and a weak ITC at this gallery size, so I expect +3 to +7 (R@10 about 74–78). Domain shift lowers my confidence: targets come from VisDial's Flickr-sourced split, and the gallery is 10× larger.
- **Depth (estimate).** FIBER at 5K saturates by k = 50, with 74% of the k=100 gain at k = 20 and 97% at k = 50. A 50K gallery packs about 10× more distractors into the same score range, and this project's curve is much flatter (R@20 only 79.7), so saturation should come later. Sweep k = 20, 50, 100 from one k = 100 scoring run (it costs nothing extra because the k=20 and k=50 results come from truncation), then test k = 256 on 500 queries.
- **Do not trust LAVIS's raw sum.** The ITM logit has a much larger range than the cosine, so `logit + cosine` is close to ITM-only (my reasoning from the code, not measured). FIBER's complementarity suggests trying a z-score blend with a tuned weight.
- **Statistical power (estimate).** Assuming about 10% of queries change R@10 status under the reranker, the paired SE of the difference is about 1.4 pts at n = 500 and 0.7 pts at n = 2,064. A 500-query subset can only detect gains of about 3 points or more. Use McNemar or a paired bootstrap.

### Gaps
- I found no published ITC-only vs ITC+ITM table for BLIP-1 on COCO, no LAVIS issue reporting one, and no k-sweep for BLIP-1. A search summary attributed a "BLIP ITC-only RSUM 489.588" figure to a systematic review, but I could not trace it to a primary page, so I do not rely on it.
- No published seconds-per-pair for BLIP ITM on a T4, CPU or MPS.

## Q2. Other cross-encoders and late-interaction scorers

### Takeaway
No fine-tuned alternative clearly beats running the ITM head already in the checkpoint at this project's budget. BLIP-2 ITM (+0.8 published R@10 over its own strong ITC) is the most credible upgrade and costs more. BEiT-3 is a strong dual encoder rather than a reranker. SCAN-style models are far weaker. I found no patch-word MaxSim numbers on COCO, so that option is an unproven experiment.

### Cited Findings

**COCO 5K text→image, measured.**

| Model | Type | R@1 | R@5 | R@10 | Source |
|---|---|---|---|---|---|
| BLIP-2 ViT-g (ITC+ITM, k=128) | dual + fusion | 68.3 | 87.7 | 92.6 | [BLIP-2](https://arxiv.org/pdf/2301.12597) |
| BLIP-2 ViT-L | dual + fusion | 66.3 | 86.5 | 91.8 | [BLIP-2](https://arxiv.org/pdf/2301.12597) |
| BEiT-3 (authors) | dual only | 67.2 | 87.7 | 92.8 | [BEiT-3](https://arxiv.org/pdf/2208.10442) |
| BEiT-3 (third-party) | dual only | 61.3 | 84.6 | 90.7 | [FiCo-ITR](https://arxiv.org/pdf/2407.20114) |
| BLIP ViT-L | dual + fusion | 65.1 | 86.3 | 91.8 | [BEiT-3 Table 5](https://arxiv.org/pdf/2208.10442) |
| X²-VLM large | dual + fusion | 67.7 | — | — | [X²-VLM](https://arxiv.org/pdf/2211.12402) |
| X-VLM | dual + fusion | 63.1 | 85.7 | 91.6 | [FIBER Table 4](https://arxiv.org/pdf/2206.07643) |
| ALBEF | dual + fusion | 60.7 | 84.3 | 90.5 | [BEiT-3 Table 5](https://arxiv.org/pdf/2208.10442) |
| VinVL (fusion only) | fusion | 58.8 | 83.5 | 90.3 | [BEiT-3 Table 5](https://arxiv.org/pdf/2208.10442) |
| SCAN | region–word | 33.7 | 62.8 | 75.2 | [FiCo-ITR](https://arxiv.org/pdf/2407.20114) |
| IMRAM | region–word | 39.5 | 68.8 | 79.8 | [FiCo-ITR](https://arxiv.org/pdf/2407.20114) |

- **Conflict on BEiT-3.** The authors report 67.2 R@1. FiCo-ITR reproduces 61.3, and NNN reports 63.83 for "BEiT-3 Large ft. COCO" ([NNN](https://aclanthology.org/2024.emnlp-main.1257.pdf)). The authors' figure may reflect a larger model, which I did not confirm. Plan on the lower numbers.
- BEiT-3 encoding needed 8.12 GiB per 1K/5K for intermediate embeddings in FiCo's run and did not finish at 10K/50K with original code, even with 80 GiB of GPU memory — [FiCo-ITR](https://arxiv.org/pdf/2407.20114)
- SCAN cross-attention is cheap in FiCo's table (17.51 s at 1K/5K), but its accuracy is far below this project's first stage on comparable data — [FiCo-ITR](https://arxiv.org/pdf/2407.20114)
- ELIP-B reranks BLIP-2 at k = 20. The authors state that raising k gave "no significant performance boost," with recall@20 above 95% on 5K — [ELIP](https://arxiv.org/pdf/2502.15682)

**Late interaction.**
- ColPali (ICLR 2025) tested a ColSigLIP late-interaction variant as a negative result, noting that SigLIP's objective does not directly optimize individual patch and token embeddings. This comes from a search summary; I did not read the section in full — [ColPali](https://proceedings.iclr.cc/paper_files/paper/2025/file/99e9e141aafc314f76b0ca3dd66898b3-Paper-Conference.pdf)
- Token-to-patch MaxSim exists for motion retrieval (not COCO) — [arXiv 2603.09930](https://arxiv.org/html/2603.09930). Video-ColBERT (CVPR 2025) applies token-wise interaction on CLIP/SigLIP backbones for video — [CVF](https://openaccess.thecvf.com/content/CVPR2025/papers/Reddy_Video-ColBERT_Contextualized_Late_Interaction_for_Text-to-Video_Retrieval_CVPR_2025_paper.pdf). MulCLIP (preprint) adds a word-patch objective during fine-tuning, evaluated mainly on the long-text DOCCI set — [arXiv 2512.07128](https://arxiv.org/pdf/2512.07128)
- Visual patches may not align with words, which can make plain MaxSim suboptimal, at least for document images — [ColMate](https://arxiv.org/pdf/2511.00903)
- Caption-consensus late fusion on BLIP-2 adds +0.9 to +1.1 T2I R@1 on top of ITM rerank (73.74 → 74.83), with frozen encoders and weights tuned on held-out data. It needs captions for gallery images, real or generated. Generated Qwen2.5-VL-3B captions added +2.11 for SigLIP — [GitHub](https://github.com/nhatkhangcs/clip_consensus); [arXiv](https://arxiv.org/html/2610.33798)

### Inferences
- **Patch-word MaxSim on BLIP tokens (untested idea).** BLIP's vision and text tokens are available before the cross-attention stage, but its ITC loss trains only the projected CLS tokens (my understanding of the architecture), so its patch tokens have no trained alignment with words. Together with ColPali's negative ColSigLIP result, this suggests a low prior. At depth 100 it is cheap (dot products once tokens exist, roughly seconds per 1,000 pairs on a GPU), so it is worth at most a 1-hour test on 500 queries, used as a feature instead of a replacement.
- **BLIP-2 ITM cost (estimate).** Its Q-Former is cheaper than a 12-layer cross-encoder per pair, but ViT-g encoding is slow: FiCo's 93 s per 1K/5K is about 7× X-VLM's. Roughly 1–2 h on a T4 for 2,064 queries at depth 100, 15–30 min for 500. On an M4 16GB, ViT-g is likely to be memory-tight, so use a T4.
- **Priority:** BLIP ITM, then BLIP-2 ITM or an independent encoder (Q3). Skip SCAN, IMRAM and BEiT-3 as rerankers.

### Gaps
- Checkpoint availability could not be verified this session because `huggingface.co` failed DNS from the fetch tool. From memory and unverified: `Blip2ForImageTextRetrieval` with `Salesforce/blip2-itm-vit-g`, LAVIS `blip2_image_text_matching`, BEiT-3 in `microsoft/unilm`. Confirm before planning around them.
- I found no TCL or VST COCO retrieval numbers in the sources I read, and no COCO retrieval evaluation of ColPali-style late interaction on natural images.

## Q3. Reranking the pool with independently trained encoders

### Takeaway
I found no paper that measures a CLIP/SigLIP/BLIP score ensemble on COCO R@10, so this remains a well-motivated hypothesis rather than a measured result. It is still the best cost-to-information experiment after ITM, because encoding all 50K images takes minutes, and a standalone encoder also gives a second first-stage list that can reach targets outside BLIP's top 100.

### Cited Findings

**Standalone strength on COCO 5K, text→image, zero-shot (same-paper comparisons).**

| Model | R@1 | R@5 | R@10 | Source |
|---|---|---|---|---|
| OpenAI CLIP-L/14 | 36.5 | 61.0 | 71.1 | [EVA-CLIP Table 4](https://arxiv.org/pdf/2303.15389) |
| OpenCLIP-L/14 | 46.1 | 70.7 | 79.4 | [EVA-CLIP](https://arxiv.org/pdf/2303.15389) |
| EVA-02-CLIP-L/14 | 47.5 | 71.2 | 79.7 | [EVA-CLIP](https://arxiv.org/pdf/2303.15389) |
| OpenCLIP-H/14 | 49.5 | 73.4 | 81.5 | [EVA-CLIP](https://arxiv.org/pdf/2303.15389) |
| OpenCLIP-G/14 | 51.4 | 74.9 | 83.0 | [EVA-CLIP](https://arxiv.org/pdf/2303.15389) |
| EVA-02-CLIP-E/14 variants | 50.8–51.1 | 74.7–75.0 | 82.5–82.7 | [EVA-CLIP](https://arxiv.org/pdf/2303.15389) |
| SigLIP (ViT-SO400M) | 54.21 | 76.78 | 84.24 | [ELIP Table 2](https://arxiv.org/pdf/2502.15682) |
| SigLIP-2 (ViT-G) | 56.87 | 78.79 | 85.49 | [ELIP Table 2](https://arxiv.org/pdf/2502.15682) |
| BLIP-2 (COCO fine-tuned, with ITM) | 68.25 | 87.72 | 92.63 | [ELIP Table 2](https://arxiv.org/pdf/2502.15682) |

- R@1-only rows from the SigLIP 2 paper, COCO T→I: DFN H/14 63.1; DFN L/14 59.6; MetaCLIP H/14 57.5; SigLIP 2 So/16 at 384 px 56.0; SigLIP 2 So/14 at 384 px 55.8; SigLIP 2 B/16 at 256 px 53.2; SigLIP B/16 at 256 px 47.4 — [SigLIP 2](https://arxiv.org/pdf/2502.14786). DFN is the strongest open zero-shot text→image row in that table.
- A secondary summary reported SigLIP2 COCO T→I as 78.3 → 81.7. In the paper's table those are **Flickr** T→I values. The COCO T→I values for B/16 at 256 px are 47.4 → 53.2 — [SigLIP 2](https://arxiv.org/pdf/2502.14786)
- COCO text→image R@5 under CLIP_benchmark: ViT-H-14 laion2b_s32b_b79k 0.734, ViT-g-14 laion2b_s12b_b42k 0.724, ViT-L-14 laion2b_s32b_b82k 0.711, ViT-L-14 openai 0.610 — [Jina](https://clip-as-service.jina.ai/user-guides/benchmark/); H-14's 73.4% agrees with [LAION](https://laion.ai/blog/large-openclip/)

**Throughput, measured on a Titan RTX (24 GB).** ViT-L-14 about 147 images/s and 1,069 texts/s, 2.03 GB VRAM. ViT-H-14 91 and 642, 3.26 GB. ViT-g-14 69 and 639, 4.00 GB. ViT-L-14-336 76 images/s — [Jina](https://clip-as-service.jina.ai/user-guides/benchmark/)

**Closest ensemble evidence, none of it on COCO:**
- Vu et al., "Heterogeneous Vision-Language Ensemble with Disagreement-Aware Reranking," arXiv 2608.12843 (preprint), person anomaly retrieval. mAP / R@1 / R@5 / R@10: Voyage+Qwen 90.25 / 84.07 / 97.47 / 98.58; adding BGE-VL 90.90 / 85.08 / 97.72 / 98.68; adding DFN5B 90.38 / 84.22 / 97.62 / 98.73. A small change in weight schedule (0.9:0.92 → 0.88:0.9) moved mAP by +1.29, so the ensemble is weight-sensitive. Routing the 15.1% of queries where ensemble members disagree to a VLM rerank of the top 10 added almost nothing (90.90 → 90.92 mAP, R@1 85.08 → 85.13). The VLM used is a closed Gemini model. Authors argue direct score averaging can be unreliable across scales and use RRF for the VLM merge — [arXiv](https://arxiv.org/pdf/2608.12843)
- Vote-in-Context, Eltahir et al., arXiv 2511.01617 (preprint), MSR-VTT t2v R@1 fusion: RRF 78.3, CombSUM 84.4, CombMNZ 85.3, VLM fuser 87.1. ActivityNet reverses this (RRF 96.8 vs VLM 96.0). So RRF can lose substantially to score fusion, but not always — [arXiv](https://arxiv.org/html/2511.01617)
- Interactive retrieval systems use this in practice. VISIONE (VBS 2024) late-fuses OpenCLIP ViT-L/14 with other extractors via RRF with a top-5 boost, but reports no ensemble vs single recall — [VISIONE](https://iris.cnr.it/bitstream/20.500.14243/485001/1/2024_VBS2024_VISIONE_V_431.pdf). Fusionista2.0 moved to two CLIP variants, also without recall figures — [arXiv](https://arxiv.org/html/2511.12255v2)
- Adobe Express linear fusion converged at about 2/3 CLIP, 1/3 first-round ranker, tuned via online A/B tests (search-summary level only) — [arXiv 2408.14698](https://arxiv.org/pdf/2408.14698)
- RidgeRank (preprint, visual documents): z-score both lists per query and blend, with the closed-form weight w* = (c_s − ρ·c_b) / ((c_b + c_s)(1 − ρ)), where c are correlations with relevance and ρ is the correlation between the two scores. Estimating from a different corpus avoids using labels from the corpus being ranked — [arXiv](https://arxiv.org/html/2609.34192v1)

**Cheap non-ensemble alternative.** Nearest Neighbor Normalization (Chowdhury et al., EMNLP 2024) adjusts scores using caption reference sets. BLIP ft. COCO image R@1 62.68 → 64.44 (+1.8); SigLIP 47.15 → 50.24; CLIP 30.43 → 37.53. SigLIP R@10 80.58 → 82.7 (appendix; I inferred the column order from Table 1, CIs about ±0.5). The bias computation takes 10.59 s exhaustive or 0.16 s with Faiss for BLIP ft. COCO on one V100 — [ACL Anthology](https://aclanthology.org/2024.emnlp-main.1257.pdf). Earlier notes cover hubness in general, but NNN changes which items enter the top 100 and is also usable as a reranking feature.

### Inferences
- **Precompute everything, not just top-100 (key point).** Depth 100 across 2,064 queries is up to 206,400 pairs. The unique image count is unknown, but it may approach a large share of 50K. At the Titan RTX rates above, all 50K images take about 6 min (ViT-L-14), 9 min (H-14), 12 min (g-14), plus I/O. Assuming a T4 is 0.5–0.8× a Titan RTX (estimate), that is about 8–25 min. Full-gallery encoding therefore costs little more than a top-100-only pass, and the result is reusable (50K × 1024-d fp16 is about 100 MB). It also allows union pools that can recover targets from BLIP's missing 6.2 points. Measure U first with one line of code.
- **Runtime for encoder ensembles, depth 100 (estimate).** After image embeddings exist, reranking is a matrix product taking seconds.

| Task | T4 | M4 16GB (MPS) |
|---|---|---|
| Encode 50K images, one ViT-L/H-class model | 10–25 min | 30–70 min |
| Encode 2,064 captions | under 10 s | under 30 s |
| Rerank 500 or 2,064 queries at depth 100 | seconds | seconds |

- **Expected effect (estimate; low confidence).** BLIP's rescue potential depends on how independent the errors are. Those new models are weaker alone on COCO, but they were trained on different data (LAION, DFN-filtered, WebLI), which should give different errors. My guess is +1 to +4 R@10 over ITC alone, and less on top of ITM. Measure error independence directly: compare per-query target ranks between BLIP and the new model on 200 queries, and look at Spearman correlation on the 469 rank 11–100 targets. Rescue is plausible only if the new model frequently ranks these targets in its own top 10.
- **Fusion recipe (my recommendation).** Per-query z-score over the pool, f = (1 − w)·z(BLIP) + w·z(new). Sweep w ∈ {0, 0.1 … 0.5} on a dev subset. Compare RRF as a robust baseline, with k=60 since the earlier notes already found fused rank lists land near 71% (those variants share one encoder, so that is not evidence against independent encoders). Start from w ≈ 0.3. RidgeRank's closed form can set w without a grid search.
- **Choice of models (estimate).** First DFN5B-CLIP-ViT-H-14 or SigLIP 2 (both have the strongest T→I rows above, and they differ most from BLIP in training data). Second OpenCLIP ViT-H or bigG (cheap, well supported). Skip OpenAI CLIP-L/14 (weak: R@10 71.1 on 5K). Skip EVA-CLIP unless time allows, because it adds little over OpenCLIP. BLIP-2's ITC is both strong and COCO-trained, but that makes it less independent from BLIP.

### Gaps
- No measured COCO R@10 for an independent-encoder ensemble, no published best weights on COCO, and no direct test of error independence between BLIP and CLIP-family models.
- The CLIP_benchmark raw CSV path I tried returned 404, so I could not extract a comprehensive table of models. bigG R@5 comes from EVA-CLIP's table only.
- Measured T4 and M4 throughput for these encoders was not found. Titan RTX is the nearest measured hardware.

## Q4. Zero-shot VLM scoring on deeper pools

### Takeaway
No source tests zero-shot VLM reranking at depth 100 on COCO. Evidence from adjacent settings is consistent: pointwise yes/no hurts or underperforms, listwise choice is better, and the smallest models fall below the first stage. At this budget, use a VLM only as a guarded, blended signal after ITM on a reduced pool, not as a depth-100 scorer.

### Cited Findings

**"Multimodal Reranking Is a System One Decision," arXiv 2610.28435 (preprint; authors not listed in the extracted page; model names such as Qwen3.8 and JEV-27B-VL not independently verified).** MMEB-V2 MSCOCO text→image, hit@1, top-16 of Qwen3-VL-Embedding-2B, reranker replaces first-stage order; measured — [arXiv](https://arxiv.org/html/2610.28435)

| Reranker | MSCOCO t2i | Change vs first stage |
|---|---|---|
| First stage | 77.30 | — |
| Qwen3-VL-Reranker-2B (dedicated) | 79.80 | +2.5 |
| Qwen3-VL-Reranker-8B (dedicated) | 82.20 | +4.9 |
| Qwen3.8-27B, choice | 80.00 | +2.7 |
| Qwen3.8-27B, yes/no | 73.10 | −4.2 |
| JEV-27B-VL, choice | 80.20 | +2.9 |
| JEV-27B-VL, yes/no | 75.70 | −1.6 |
| Gemma 4 E2B, choice | 75.50 | −1.8 |
| Gemma 4 E4B, choice | 68.20 | −9.1 |
| Gemma 4 12B, choice | 79.00 | +1.7 |
| Gemma 4 31B, choice | 80.10 | +2.8 |

- Time on one H200, 100 queries: choice readouts need 1 model call per 16 candidates, Gemma E2B 0.47 s/query, 12B 0.55 s, Qwen3.8-27B 3.97 s. Pointwise dedicated rerankers need 16 calls: 2B 2.75 s, 8B 3.67 s, or 1.68 s and 2.61 s when batched — [arXiv](https://arxiv.org/html/2610.28435)
- These results are about R@1 at depth 16, where the correct image already tends to be near the top. They do not show R@10 rescue from deep ranks.

**LightOn, "One Adapter, Both Modalities" (HF blog, 16 July 2026; not peer reviewed).** ViDoRe V3 visual documents, top-100 rerank, NDCG@10, first stage 55.60. Pointwise vs listwise: 0.8B 48.20 / 58.25; 2B 59.87 / 62.66; 4B 59.80 / 64.69. Note that the smallest pointwise model falls below the first stage. These models are trained, not zero-shot — [HF blog](https://huggingface.co/blog/lightonai/lighton-rerank)
- Depth, 2B listwise: 100 → 49 windows, 62.66; 20 → 9 windows, 61.62 (85% of lift); 10 → 4 windows, 59.67 (58% of lift) — [HF blog](https://huggingface.co/blog/lightonai/lighton-rerank)
- Wall time per query at depth 100: 0.8B pointwise 6.5 s; 2B pointwise 14.1 s; 2B listwise 45.7 s; 4B listwise 77.4 s. Per window, 921.8 ms for 2B. Authors estimate batching cuts listwise time 4–8× — [HF blog](https://huggingface.co/blog/lightonai/lighton-rerank)

**Grids and windows.**
- SQUARE (Wu et al., arXiv 2509.26330, preprint): CIRCO mAP@5 without rerank 30.89; 3×3 37.97; 5×5 31.06 (composed retrieval, not caption retrieval). I confirmed this only from a search summary — [arXiv](https://arxiv.org/pdf/2509.26330)
- Vote-in-Context found performance mostly drops at 30 grids or 30 captions in one prompt, and treats 8B as a minimum scale — [arXiv](https://arxiv.org/html/2511.01617)
- RankLLM sliding windows: last M items reranked, slide by N toward the top, default M=20, N=10 at top-100; one pass finalizes the top M−N, and a full sort takes about k/(M−N) passes — [RankLLM summary](https://www.themoonlight.io/review/rankllm-a-python-package-for-reranking-with-llms). RankZephyr shows effectiveness growing with window size from 2/1 up to 20/10 (text) — [arXiv 2312.02724](https://arxiv.org/pdf/2312.02724)
- LamRA (CVPR 2025): at top-5, listwise does not consistently beat pointwise and costs more — [supplement](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Liu_LamRA_Large_Multimodal_CVPR_2025_supplemental.pdf)

**Blending rather than replacing.**
- RidgeRank, Yang & Zhao, arXiv 2609.34192 (preprint), visual documents: with a full cross-encoder, ranking by its score alone loses 1.5 points on average and up to 4.3 across 24 subsets; median optimal w is 0.80. For its compressed readout, dropping the blend costs 2.7 points (72.3 → 69.6) — [arXiv](https://arxiv.org/html/2609.34192v1)
- SCOUT, arXiv 2609.19483 (preprint), person retrieval with Qwen3-VL-30B: yes/no was poorly calibrated, with many candidates receiving high "yes" probabilities. Splitting the query into aspects (appearance, action, scene), combining by geometric mean, then adding to the holistic score gave about +1.2 mAP@10 — [arXiv](https://arxiv.org/pdf/2609.19483)
- MM-Embed's zero-shot damage (72.0 → 68.0) and these results fit together: the harm comes largely from replacement with poorly calibrated scores. This connection is my reading; MM-Embed itself did not test blending.

**Small-VLM speed.**
- Contra Collective blog (June 2026, 4-bit, medians of 30 runs, two-sentence prompt; not peer reviewed): Moondream 2 on M4 Pro MLX: encode 95 ms, 78 tok/s, 0.7 s total. Qwen2.5-VL 3B on M5 Pro MLX: encode 130 ms, 720 tok/s prefill, 62 tok/s decode, 0.9 s total. Neither is a base M4 16 GB — [blog](https://contracollective.com/blog/local-vision-llm-apple-silicon-mlx-qwen-vl-moondream-2026)
- A vLLM forum thread reports that image preprocessing adds substantial latency to Qwen2.5-VL (anecdotal) — [vLLM forum](https://discuss.vllm.ai/t/why-is-inference-for-qwen-2-5-vl-so-slow-when-we-send-an-image/1438)
- A separate informal test had Qwen2.5-VL 3B identify 5 of 7 chess pieces and SmolVLM 2 of 7 (a weak signal for fine discrimination) — [Trelis](https://trelis.substack.com/p/top-vision-models-2025)

### Inferences

**Call counts and runtime at depth 100 (all estimates).**

| Strategy | VLM calls/query | 500 queries, T4 | 2,064 queries, T4 | M4 16GB, 2,064 |
|---|---|---|---|---|
| Pointwise yes/no, all 100 | 100 | ~3 h | ~11 h | ~60 h, not viable |
| Sliding 3×3 windows, M=9, N=5, one pass | ~20 | ~1.5–3 h | ~6–11 h | ~25–50 h |
| Tournament of 9s, 12 groups, then 2 rounds | ~15 | ~1–2 h | ~4–9 h | ~20–40 h |
| ITM to top-27, 3 grids, then final 3×3 | 4 | ~15–30 min | ~1–2.5 h | ~6–12 h |

These assume 0.2 s per single-image call and 0.5–1 s per grid call on a T4, and 1 s or more per pointwise call on an M4. Colab sessions are also time-limited, so long runs must checkpoint.

- **Tournament logic for R@10.** A knockout that keeps only group winners can eliminate correct targets whenever a similar image wins, and a target must survive 2 or 3 rounds. Keep the top 3 per grid, not the top 1, and use the outputs as blended evidence rather than as a hard filter.
- **Guard rule using the local histogram.** Freezing BLIP's top 5 protects 63.8 points of R@10 from any VLM harm. Only slots 6–10 are open, putting 7.4 points at risk while targeting 22.7. A blended reranker with a tuned weight should be compared against this simple guard.
- **Blend formula (recommendation).** Per-query z(ITM or ITC) + w·z(log P(yes)), with w tuned on dev. If the VLM's best tuned w comes out close to zero, drop it. Note that RidgeRank's w = 0.80 is for a strong trained cross-encoder, so a zero-shot small VLM should start much lower (w ≈ 0.1–0.3).
- **Model ranking for this budget.** Qwen2.5-VL 3B is the only small candidate with decent speed and some evidence (generated captions helped in the Whispers paper, though that is a different use). Moondream 2 is faster and untested for ranking. SmolVLM's tile resolution and capability concerns lower my expectation. Gemma 4 E2B/E4B fell below the first stage on COCO t2i, so small Gemma is a warning. A 3×3 grid at 448 px gives only ~150 px tiles, which makes COCO's fine distinctions harder; use each model's largest practical input size.
- **Better spend (recommendation).** Generate one short VLM caption per candidate only for the reduced pool and match it to the query with a text model. That turns a VLM into a precomputable feature rather than a per-query call, and caption-consensus evidence is positive. Unique images need captioning only once.

### Gaps
- No evidence at depth 100 on COCO for zero-shot VLMs, whether pointwise, listwise, sliding, or tournament.
- No COCO results found for Qwen2.5-VL, Gemma 3, Moondream, SmolVLM, or PaliGemma as rerankers. Gemma 4 numbers are the nearest small-model evidence.
- No measured T4 latency for those models.
- No paper measures blending vs replacing for a VLM on COCO. Tests in this area are from visual documents and person retrieval.

## Q5. Light learned rerankers trainable on Colab

### Takeaway
ELIP is the best measured evidence that a small learned head helps at k=100 on COCO (+4.2 to +4.8 R@10 for weak CLIP/SigLIP bases), but only +0.15 on a COCO-fine-tuned BLIP-2, and it trains on far more data than Colab permits. For this project, a small gradient-boosted or logistic blend over scores is the safer choice. It should be trained on captions outside the 2,064 test targets, with a strictly held-out test set.

### Cited Findings
- **ELIP, Zhan, Liu, Han, Xie & Zisserman, arXiv 2502.15682 (treated here as a preprint; venue not confirmed).** A small MLP maps the text feature to prompt vectors inserted into the image encoder. Top-k is rerun through the image encoder per query — [arXiv](https://arxiv.org/pdf/2502.15682)

| Base → ELIP, COCO 5K | k | R@1 | R@5 | R@10 | ΔR@10 |
|---|---|---|---|---|---|
| CLIP → ELIP-C | 100 | 40.16 → 45.61 | 65.95 → 71.08 | 75.62 → 80.43 | +4.81 |
| SigLIP → ELIP-S | 100 | 54.21 → 61.03 | 76.78 → 82.62 | 84.24 → 88.70 | +4.46 |
| SigLIP-2 → ELIP-S-2 | 100 | 56.87 → 62.91 | 78.79 → 83.86 | 85.49 → 89.70 | +4.21 |
| BLIP-2 → ELIP-B | 20 | 68.25 → 68.41 | 87.72 → 87.88 | 92.63 → 92.78 | +0.15 |

- ELIP-C ablation, COCO R@10: CLIP 75.6; CC3M, no hard mining 76.1; CC3M with hard mining 77.5; DataCompDR with hard mining 79.5; plus multiple prompts 80.4. Training data and hard-negative mining account for most of the gain — [arXiv](https://arxiv.org/pdf/2502.15682)
- ELIP training scale: 6M samples for ELIP-C/S, 1M for ELIP-B, batch sizes 40/10/12, on two A6000 or A40 GPUs — [arXiv](https://arxiv.org/pdf/2502.15682)
- ELIP appendix baselines, CLIP on Flickr (R@10 93.00 base): cross-attention pooling 93.52; late-fusion MLP 93.66; dense-token MLP 94.54; ELIP-C 94.68. Query-expansion averaging 92.88; random image crops 92.98. A cross-attention pooling head alone adds little — [arXiv](https://arxiv.org/pdf/2502.15682)
- OPI at SemEval 2023 used LambdaMART over CLIP-derived features (per-image score, differences from group mean and max, image–word similarities). It is the nearest use of gradient-boosted trees, but its task is visual word sense disambiguation, not COCO — [arXiv 2304.07127](https://arxiv.org/pdf/2304.07127)
- ReFIT (BLIP_ITC + distillation of reranker scores into the query vector) matches ITM rerank at R@10 (74.7 vs 74.6) and beats it at R@100 (92.9 vs 92.3, p<0.1) on MSRVTT. It adds only a small gradient step per query, and it can recover items outside the initial top-k — [arXiv HTML](https://arxiv.org/html/2305.11744v2)
- Results that argue for caution: RankCLIP's ranking-based objective shows only small COCO changes, about +0.1 to +0.8 (search-summary level) — [RankCLIP, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_RANKCLIP_Ranking-Consistent_Language-Image_Pretraining_ICCV_2025_paper.pdf)

**Data provenance for leakage rules.**
- VisDial v1.0 training images come from COCO train2014 and val2014 (123,287 images) — [VisDial](https://visualdialog.org/data). The 2,064 val images come from a further COCO-like set collected from Flickr — [arXiv 1902.00579](https://arxiv.org/pdf/1902.00579)
- In this project's manifest, gallery and target paths are `unlabeled2017/…` (for example, `unlabeled2017/000000185565.jpg`), from `assets/protocol/manifest_50k.json` and `results/paraphrase/per_example.csv`. ChatIR describes the pool as 50K COCO images unseen in VisDial training — [ar5iv ChatIR](https://ar5iv.labs.arxiv.org/html/2305.20062)

### Inferences

**Recommended learned options (estimates).**

| Option | Training data | Training time, T4 | Inference | Expected ΔR@10 vs best hand blend |
|---|---|---|---|---|
| Logistic / weight grid over z-scores | 500 dev queries or VisDial train | seconds | trivial | baseline |
| LightGBM LambdaMART over ~10–20 features | 20K–50K VisDial train captions | under 1 h, mainly generating features | trivial | +0–1.5 |
| ReFIT-style query refinement (no learned head) | none | none | one extra search | +0–2 over ITM at R@100, ~0 at R@10 |
| ELIP-style prompt MLP on BLIP | ≥1M pairs, hard mining | 10 h or more, likely not viable | ViT rerun per pair | small, because BLIP is already COCO-tuned |
| Small cross-attention head over BLIP tokens | 100K+ pairs | 1–3 h | like ITM | low prior; ITM already fills this role |

- **Features to try.** ITC cosine, ITM logit, ITM − ITC rank delta, per-query z-scores of each, independent model scores, rank in each list, reciprocal ranks, query-level features (top-1 score, top-1 minus top-10 gap, caption length), candidate hubness (how often an image appears in other queries' top-100, computed from training queries only).
- **Build training pools on VisDial train captions, not random pairs.** Rank each train caption against a pool not containing test images, keep cases where the target falls in ranks 11–100, and train with hard negatives from the same retrieved list. The ELIP ablation shows hard mining matters most. Ranks must come from the same first stage, so a model trained on BLIP ITC's own train images will see too-easy scores. See the third rule below.

**Leakage and overfitting rules (my recommendations).**
1. **Lock a split now.** Hash the example IDs and take a fixed 500-query dev set from the 2,064 for all tuning: weights, k, feature choices, prompts. Report final results once on the other 1,564, and report the full 2,064 only for parameter-free methods. Report the number of configurations tried.
2. **Never use the test target's identity, per-example ranks, or `per_example.csv` values as a training input.** Do not select features based on them. The rank histogram above is fine for choosing k, because it says nothing about individual query outcomes, but it should still be disclosed. Selecting k on the full set is minor leakage; prefer dev.
3. **BLIP scores on COCO train images are optimistic.** The checkpoint was fine-tuned on COCO captions (Karpathy train, by my understanding of the training setup), and VisDial train images overlap COCO train2014+val2014. Train-split ITC/ITM scores will therefore be separated better than on `unlabeled2017`. Train the blender only on images unseen by BLIP (Karpathy val/test, or a dev subset) or use cross-fitting. Otherwise it will overweight ITM or ITC.
4. **Check the pool and training images for near-duplicates.** Different filenames do not guarantee different photos. Hash or use CLIP similarity > 0.98 between training images and the 50K pool, and drop matches.
5. **Do not use pool statistics that see test queries.** NNN or DBNorm reference queries and hubness counts must come from training captions, not the 2,064. Computing them from gallery images alone is fine.
6. **Do not use other captions of the target for tuning.** The VisDial dialogs of a target, later rounds, and paraphrases of test captions all carry information about that target. Paraphrases are fine at inference only.
7. **Expect dataset shift.** VisDial val captions are from a Flickr-sourced split, and train captions are COCO-sourced. A model tuned on COCO can degrade, so validate on the dev split rather than trusting training curves.
8. **Keep complexity low.** With 500 dev queries (only ~115 of them with targets in ranks 11–100, by the histogram's 22.7%), a dev-trained model should have no more than a few parameters. Larger models must train on external data and use dev only to choose among them.

**Suggested experiment order (all estimates, T4 unless noted).**
1. Timing test, then BLIP ITM at depth 100 on 500 dev queries: sweep k = 20/50/100, score combination, z-blend weights (15–30 min).
2. Compute U, the unique image count. Encode 50K with one independent model such as DFN or SigLIP 2, evaluate alone and in a blend, then try union pools (30–60 min).
3. Add NNN on BLIP scores using training captions as references (minutes).
4. Fit a small learned blend if at least two signals look complementary (1–2 h including features).
5. Only then a guarded VLM test, on 200–500 queries of ITM's top-27 (1–3 h). Stop if blended w tends to 0.
6. Run the single best configuration once on the locked 1,564 test queries.

### Gaps
- I found no published GBDT or MLP score-fusion reranker for COCO text-to-image, and no direct overfitting study for small rerank heads on VisDial.
- The VisDial data page itself does not state the source of val images; the Flickr origin comes from a secondary paper describing the dataset. Whether all 2,064 targets are in `unlabeled2017` by original source or were mapped later (the project calls them "matched") should be checked in the repo's protocol files.
- ELIP's per-pair inference time was not extracted. No sources gave measured Colab training times.
