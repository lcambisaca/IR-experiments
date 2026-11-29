# Aggregating multi-query image retrieval results and reranking without labels (fusion, reranking, QPP, hubness)

Project setting for reference: BLIP `blip-itm-large-coco` ITC embeddings (256-d, cosine) over 50K COCO images, 2,064 VisDial targets, R@10. Six query variants (original + 5 LLM paraphrases). Oracle union of the six top-10 lists contains the target 77.4% of the time, against 71.1% for the original query alone. Label-free methods tried so far (mean embedding, RRF k=60, max top-1 cosine, top-10 agreement) all land around 70–71%. Candidate pool for reranking: at most 60 per query, so at most about 124K query-candidate pairs in total. There are fewer unique images than that, because the lists overlap.

## Rank/score fusion (CombSUM, CombMNZ, CombMAX, RRF, normalization, weighting): when it helps and when it hurts

### Takeaway
The classic result is that fusion helps when the input runs are about equally good and fairly independent. Paraphrases of one caption, embedded by one model, are highly correlated and most are worse than the original, so CombSUM, RRF and mean-embedding mostly average the original with weaker versions of itself. That fits the ~70–71% plateau. Fusion of LLM query variants has been shown to beat single queries for lexical text retrieval, where variants add vocabulary. A dense encoder already handles paraphrase, so the gap between the union and the best single list mostly has to be closed by a stronger scorer (a cross-encoder or VLM), not by re-weighting the same cosine scores.

### Cited Findings
- **Fox & Shaw, "Combination of Multiple Searches," TREC-2 (NIST SP 500-215), 1994.** Introduced CombMAX, CombMIN, CombSUM, CombANZ and CombMNZ. CombSUM is "the summation of the set of similarity values, or, equivalently, the numerical mean". CombMNZ gives "higher weights to documents retrieved by multiple retrieval methods". The CombSUM run beat the best single run on 46 of 50 topics, and the TREC-3 follow-up found that summing similarities beat selecting a single similarity value (that is, CombSUM beat CombMAX) — [TREC-2 paper](https://trec.nist.gov/pubs/trec2/papers/txt/23.txt); [NIST mirror](https://www-nlpir.nist.gov/projects/irlib/pubs/sp500215/sp500215_text/23_246.txt)
- **Lee (UMass, SIGIR 1997, "Analyses of multiple evidence combination").** Reports that CombMNZ gives the best effectiveness of the Fox & Shaw functions when combining min-max normalized scores — [UMass CIIR PDF](https://ciir-publications.cs.umass.edu/pub/web/getpdf.php?id=63)
- Standard min-max normalized CombSUM: "Normalize scores to [0,1]; for each doc, sum relevance scores given to it by each system (use 0 if unretrieved); rank documents by score" — [Northeastern IR course handout](https://www.khoury.northeastern.edu/home/jaa/IS4200.12S/Handouts/metasearch.pdf)
- **Cormack, Clarke & Büttcher, "Reciprocal Rank Fusion outperforms Condorcet and Individual Rank Learning Methods," SIGIR 2009, pp. 758–759.** RRF score = Σ 1/(k + rank), with k = 60. It needs no score normalization or training. It beat Condorcet Fuse in all cases, beat CombMNZ in all but one, and beat the best individual run in every experiment except TREC 9, where the best run had a human in the loop. The authors attribute this to RRF "better able to harness diversity within individual rankings" — [PDF](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf); [ACM/Webis entry](https://ir.webis.de/anthology/2009.sigirconf_conference-2009.146/)
  - Important context: Cormack et al. fused *different systems* (TREC runs and learning-to-rank runs), whose errors are fairly independent. Variants embedded by the same encoder are not independent in that way.
- **Benham, Mackenzie, Moffat & Culpepper, "Boosting Search Performance Using Query Variations," ACM TOIS 2019 (arXiv 1811.06147).** Fusing human query variations (UQV100) improves effectiveness. Weighting 70% on the fused-variant list and 30% on the user's original query gave a better risk-reward trade-off than equal weighting. In other words, *weighted* fusion that favours the original query reduces the chance of hurting individual queries — [arXiv](https://arxiv.org/pdf/1811.06147); [ar5iv](https://ar5iv.labs.arxiv.org/html/1811.06147)
- **Benham & Culpepper, "Risk-Reward Trade-offs in Rank Fusion," ADCS 2017.** Studies how fusion can lower some queries' effectiveness while raising the mean. I did not read the full text — [ADCS 2017 volume](https://ir.webis.de/anthology/volumes/2017.adcs_conference-2017)
- **Breuer, "Data Fusion of Synthetic Query Variants With Generative Large Language Models," SIGIR-AP 2024 (arXiv 2411.03881).** Fusing LLM-generated query variants is "significantly better than baselines with single queries" and also beats pseudo-relevance feedback on four TREC newswire collections. LLMs produce better variants when given more topic context. This is lexical/sparse retrieval, and the abstract gives no effect sizes — [arXiv](https://arxiv.org/abs/2411.03881)

### Inferences
- **Mean-of-embeddings is (almost) CombSUM.** Embeddings are L2-normalized, so cos(mean(q_i), d) is proportional to mean_i cos(q_i, d). Mean-embedding retrieval is therefore CombSUM of raw cosines over the whole gallery, re-ranked by a constant factor. That explains why mean-embedding and score-sum results look the same. Pooling the top-10s and sorting by mean score (mentor's suggestion B) is CombSUM restricted to the pool, and should land close to mean-embedding, since a candidate missing from a list just gets its true cosine back, which is cheap to compute.
- **Pooling and sorting by max score (mentor's suggestion A) is CombMAX.** Fox & Shaw found CombMAX worse than CombSUM. With paraphrases, CombMAX also lets any single "lucky" off-topic paraphrase promote its own false positives. Expect it at or below the original.
- **Why fusion fails here.** Fusion helps when (a) the runs have similar quality and (b) their errors are uncorrelated (Cormack's "diversity"). Here the original query is probably the best single variant on average, and the paraphrases add mostly correlated noise. The extra 6.3 points in the union come from cases where one paraphrase gets the target into its own top-10, often at rank 8–10. In those cases the other five lists do not support the target, so any consensus method (RRF, CombSUM, CombMNZ, agreement) pushes it down. That is a structural reason why consensus cannot pick up "minority wins".
- **Cheap things worth trying:** (1) Weighted fusion that favours the original (Benham-style, e.g. w_orig = 0.5–0.7), tuned on a held-out split. (2) z-score normalization of each variant's cosines (computed over its top-100 or the full gallery) before CombSUM, so variants with inflated score scales do not dominate. (3) Expect at most about ±1 point from these. The 77.4% union ceiling cannot be reached by any function of the six cosine lists alone, because the cosine scores themselves rank the target below the false positives.

### Gaps
- I found no study that fuses *paraphrases* for dense (or cross-modal) retrieval with effect sizes. The evidence above is for sparse/BM25 text retrieval.
- I did not read the full Cormack 2009 tables or Lee 1997 numbers, only the abstract and snippets.
- I did not find a primary "RAG-Fusion" analysis with controlled numbers. Most RAG-Fusion material is blog posts, so it is omitted.

## Cross-encoder reranking with BLIP's ITM head

### Takeaway
This is the most directly applicable and best-supported option. BLIP's own published COCO retrieval numbers *already use* ITC top-k → ITM reranking (k = 256 for COCO), so the pipeline here (ITC cosine only) does not use the model as its authors evaluate it. Reranking the pooled ≤60 candidates with `BlipForImageTextRetrieval(use_itm_head=True)` is the natural "VLM scores each candidate" baseline. It can be run per variant, and the ITM scores across variants can then be fused or max-pooled.

### Cited Findings
- **Li, Li, Xiong & Hoi, "BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation," ICML 2022 (arXiv 2201.12086).** For retrieval inference, BLIP follows ALBEF: it "first select[s] k candidates based on the image-text feature similarity" and then reranks them by pairwise ITM score. "We set k=256 for COCO and k=128 for Flickr30K." This is done "to enable faster inference speed" — [arXiv](https://arxiv.org/abs/2201.12086); [ar5iv full text](https://ar5iv.labs.arxiv.org/html/2201.12086)
- BLIP's fine-tuned COCO 5K text→image results with this ITC + ITM pipeline (Table 5): ViT-B (129M) R@1/5/10 = 64.3 / 85.7 / 91.5; ViT-L = 65.1 / 86.3 / 91.8 — [ar5iv](https://ar5iv.labs.arxiv.org/html/2201.12086)
- The BLIP paper reports no ITC-only vs ITC + ITM ablation and no inference timings — [ar5iv](https://ar5iv.labs.arxiv.org/html/2201.12086)

### Inferences
- **Compute estimate (my estimate, not measured in any source).** The ITM head runs the BERT-base text encoder with cross-attention over ViT-L image tokens (577 tokens at 384 px). Image features can be cached once per unique candidate image (at most 60 per query, fewer after de-duplication across variants), and they may already be computed if gallery embeddings were extracted from the vision tower. The per-pair cost is then a 12-layer BERT-base forward with cross-attention: roughly tens of ms on M4 MPS, a few ms batched on a Colab T4. For around 124K pairs (all 6 variants × 60 candidates × 2,064 queries; scoring only the original caption against the pool cuts this 6×, to about 21K pairs), expect roughly 0.5–2 h on MPS and well under an hour on a T4. Caching ViT-L features for 50K images costs about 50K × 577 × 1024 fp16 ≈ 59 GB, which is too much to cache everything. Instead, compute vision features on the fly per pooled candidate, or only for the union of pooled candidates.
- **Recommended protocol.** Pool the union of the six top-10s. Score each candidate with ITM(original caption, image), and optionally ITM(variant_i, image) for all i, then take the mean (CombSUM over ITM probabilities). Sort. Because the pool contains the target in 77.4% of cases, ITM's job is ranking 60 items rather than recall from 50K. The R@10 ceiling is 77.4%.
- **Possible failure mode.** VisDial captions in this setup may be noisier or more conversational than COCO captions. ITM was fine-tuned on COCO captions, so the original caption is likely the best ITM input.

### Gaps
- No source found that quotes ITC-only vs ITC + ITM R@k for BLIP on COCO. The ALBEF paper (Li et al., NeurIPS 2021) may have this ablation, but I did not verify it.
- No published per-pair ITM latency on CPU or MPS was found. The figures above are estimates and should be measured with a 100-pair timing test.

## MLLM/VLM rerankers: pointwise yes/no vs listwise/grid selection

### Takeaway
The evidence is mixed and leans against zero-shot pointwise VLM reranking for plain caption→image retrieval. MM-Embed found that zero-shot LLaVA-Next yes/no reranking *hurt* MSCOCO text→image (72.0 → 68.0 with 7B, 69.7 with 34B). Fine-tuned LMM rerankers (LamRA, Qwen2-VL 2B/7B) do help. Listwise "choose one of N" prompting (labelled separate images or a 3×3 grid) appears stronger than per-candidate yes/no, but the evidence comes from large models, mostly on other benchmarks. With a 16 GB Mac or a free T4, a 2–3B VLM is feasible, but its zero-shot accuracy on fine-grained COCO distinctions is unproven and probably below BLIP ITM.

### Cited Findings
- **MM-Embed — Lin et al., "MM-Embed: Universal Multimodal Retrieval with Multimodal LLMs," ICLR 2025 (arXiv 2411.02571).**
  - Zero-shot reranking prompts LLaVA-Next (Mistral-7B) on the top-10 retrieved candidates. The prompt is `<cimg>\nCaption:<qtxt>\nDoes the above daily-life image match the caption? True or False`, and the score is P("True") from a softmax over the True/False logits — [arXiv HTML](https://arxiv.org/html/2411.02571); [ICLR PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/6d5d6afa9957cfc9142ba60e78a467e9-Paper-Conference.pdf)
  - Table 7 (dev, reranking the top-10 from a CLIP-based retriever): MSCOCO text→image 72.0 → **68.0 (7B)** / **69.7 (34B)**. VisualNews 44.2 → 38.8 / 42.5. Fashion200K 17.8 → 14.7 / 15.6. The paper states that reranking "degrades accuracy in tasks 1–5 which involve single-modal queries" — [arXiv HTML](https://arxiv.org/html/2411.02571)
  - It helps substantially on composed image retrieval. On CIRCO mAP@5: MM-Embed 32.3 → 39.9, BLIP_FF 26.6 → 36.1, E5-V 19.1 → 31.0 — [arXiv HTML](https://arxiv.org/html/2411.02571)
- **LamRA — Liu et al., "LamRA: Large Multimodal Model as Your Advanced Retrieval Assistant," CVPR 2025 (arXiv 2412.01720).**
  - Uses a Qwen2-VL backbone with LoRA. A reranker is trained jointly for pointwise and listwise modes on hard negatives from its retriever. Listwise mode takes the query plus 2–5 candidates and outputs the index of the best one — [arXiv HTML](https://arxiv.org/html/2412.01720v1); [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_LamRA_Large_Multimodal_Model_as_Your_Advanced_Retrieval_Assistant_CVPR_2025_paper.html)
  - Reported gains from reranking: MSCOCO text→image R@5 (M-BEIR) 81.5 → 85.2. Zero-shot Flickr30K R@1 82.8 → 88.1 (the extracted table alignment is slightly uncertain). M-BEIR average: Qwen2-VL-2B 51.6 → 58.3, 7B 56.6 → 63.7 — [arXiv HTML](https://arxiv.org/html/2412.01720v1)
  - Ablation with top-5 reranked: pointwise R@1 33.2 at 0.041 s/query, listwise 33.1 at 0.057 s/query (8×A100, batch 32). Listwise is limited by context length — [arXiv HTML](https://arxiv.org/html/2412.01720v1)
  - Applicability: the LamRA reranker is *fine-tuned*. The gains do not carry over to off-the-shelf Qwen2-VL.
- **SQUARE (arXiv 2509.26330).** Puts the top-ranked candidates into a single labelled image grid with visual marks and asks an MLLM to reason jointly. A 3×3 grid gave the best mAP, an average +5.35% over no reranking (the domain is composed/zero-shot image retrieval) — [arXiv PDF](https://arxiv.org/pdf/2509.26330)
- **"Multimodal Reranking Is a System One Decision" (GitHub technical report, Ryenhails/rerank-as-decision).** Zero-shot listwise "choice" prompting: the top 16 candidates are given as separate labelled images (A–P), and the label next-token probabilities are read from a single prefill. On MMEB-V2 image (hit@1, first stage 74.85), choice readout scored 76.76 while per-candidate yes/no scored **69.50, below the first stage**. Small Gemma choice models (E2B/E4B) scored 64.7 / 62.0, well below the first stage. Caution: this is a non-peer-reviewed repository whose model names (e.g., "Qwen3.8-27B", "JEV-27B-VL") I could not verify — [GitHub](https://github.com/Ryenhails/rerank-as-decision)
- **CoTRR (arXiv 2509.14746).** Chain-of-thought listwise reranking of CLIP top-K images with comparative reasoning across candidates — [arXiv HTML](https://arxiv.org/html/2509.14746)
- **"MLLM Is a Strong Reranker" (arXiv 2407.21439).** Fine-tuned MLLM reranking for multimodal RAG, evaluated on Flickr30K and MS-COCO. I did not verify its gains — [arXiv](https://arxiv.org/pdf/2407.21439)
- **jina-reranker-m0.** An open multimodal reranker on a Qwen2-VL-2B-class backbone that supports text→image reranking, but its reported benchmarks are visual-document ones (ViDoRe), not COCO — [Jina](https://jina.ai/models/jina-reranker-m0/)

### Inferences
- **Mosaic/grid suggestion.** The supporting evidence (SQUARE 3×3, choice-style listwise) all uses large VLMs and grids of about 9–16. A 60-image mosaic is far beyond any evidence found, and small VLMs downscale grid tiles heavily: each tile of a 3×3 grid at 448 px is about 150 px. A practical variant is a two-stage tournament: BLIP ITM reduces 60 candidates to the top 9, then a VLM picks the best from a 3×3 grid, and that pick is promoted to rank 1. This only changes R@1-type metrics, though. For R@10, a VLM re-ordering the top 10 does nothing, so the VLM must act on ranks 11–60.
- **Pointwise small VLM (Qwen2-VL-2B / Qwen2.5-VL-3B, yes/no P("Yes")).** About 124K pairs on a T4 at roughly 0.1–0.3 s per pair (my estimate) comes to about 3–10 GPU-hours. That is feasible over a few Colab sessions, but MM-Embed's result suggests it may not beat a COCO-fine-tuned ITM head. Recommendation: run it on a 200-query subset first.
- The BLIP ITM head is effectively a small, in-domain, COCO-fine-tuned pointwise reranker, so it should be tried before any general VLM.

### Gaps
- No zero-shot COCO text→image numbers for Qwen2-VL-2B/7B, LLaVA or InstructBLIP pointwise reranking were found (other than MM-Embed's LLaVA-Next result).
- No direct study of accuracy vs grid size beyond SQUARE's statement that 3×3 was best.
- VLM2Vec and GENIUS were not examined. They are embedding/generative retrievers rather than rerankers.

## Pseudo-relevance feedback (Rocchio, α-QE, k-reciprocal, diffusion)

### Takeaway
PRF/QE is standard in image-to-image instance retrieval. For text→image it amounts to "move the query toward its top-k image embeddings", which can help when the top results are mostly correct but drifts when they are wrong. Since the original caption puts the target in the top 10 only 71% of the time and the top 1 is often a near-miss, gains are uncertain. PRF is cheap enough to test in minutes.

### Cited Findings
- From the fusion literature: Breuer (SIGIR-AP 2024) found that LLM query-variant fusion outperforms PRF on TREC newswire — [arXiv](https://arxiv.org/abs/2411.03881)
- For cross-modal QPP and PRF, PQPP notes that query-variant and feedback methods have rarely been evaluated in text→image retrieval (see the QPP section) — [arXiv](https://arxiv.org/html/2406.04746v2)

### Inferences
- **Methods to try (no cost concern; all are vector operations on 256-d embeddings).**
  - Rocchio / AQE: q' = normalize(α·q_text + (1−α)·mean(top-k image embeddings)), with k ∈ {1, 3, 5} and α ∈ {0.5, 0.7, 0.9}.
  - α-QE weights each neighbour by cos^α.
  - Cross-modal caveat: the BLIP ITC text and image embeddings sit in different regions of the joint space (the modality gap). Mixing a text vector with image vectors changes the score scale, so re-normalize, or use image→image similarity for the expansion term: score(d) = λ·cos(q, d) + (1−λ)·mean_j cos(img_j, d).
  - k-reciprocal and diffusion reranking need a kNN graph over the 50K images. Image–image kNN on 50K × 256-d is trivial on CPU.
- Applying PRF *per variant* and then fusing could add diversity. That is speculative.

### Gaps
- I ran out of search budget before retrieving primary sources for α-QE (Radenović, Tolias & Chum, "Fine-tuning CNN Image Retrieval with No Human Annotation," TPAMI 2019, arXiv 1711.02512), k-reciprocal re-ranking (Zhong et al., CVPR 2017, arXiv 1701.08398) and diffusion (Iscen et al., CVPR 2017). The citations are from memory, so no numbers are given and they should be verified.
- No text→image PRF results on COCO were found.

## Query performance prediction (choosing the best variant without labels)

### Takeaway
Label-free QPP for text→image retrieval is weak and barely studied. The one benchmark (PQPP) found that only *supervised* predictors worked consistently, with Pearson correlations of about 0.47–0.50 for P@10. Simple score features (top-1 cosine, gap, agreement) are known in text IR to correlate only modestly with per-query effectiveness. This is consistent with the observation here that picking a variant by top-1 cosine or by agreement is no better than the original.

### Cited Findings
- **Poesina, Costache, Chifu, Mothe & Ionescu, "PQPP: A Joint Benchmark for Text-to-Image Prompt and Query Performance Prediction," CVPR 2025 (arXiv 2406.04746).**
  - About 10K queries, with retrieval by CLIP ViT-B and BLIP-2 ViT-L.
  - The post-retrieval predictors evaluated are supervised. A fine-tuned CLIP reached Pearson/Kendall 0.473/0.299 (CLIP, P@10) and 0.498/0.358 (BLIP-2, P@10), but only 0.166–0.200 for reciprocal rank. A correlation-CNN reached 0.159–0.270 for P@10.
  - The pre-retrieval fine-tuned BERT reached 0.451–0.511.
  - Simple linguistic features (#words, #synsets) had |r| < 0.18. The authors conclude that only supervised predictors worked consistently.
  - Classic Clarity, NQC and WIG were *not* evaluated for text→image retrieval.
  - Sources: [arXiv HTML](https://arxiv.org/html/2406.04746v2); [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Poesina_PQPP_A_Joint_Benchmark_for_Text-to-Image_Prompt_and_Query_Performance_CVPR_2025_paper.html)
- **iQPP (Poesina et al., SIGIR 2023).** A QPP benchmark for image-query (query-by-example) retrieval, which adapts text predictors to images — [arXiv](https://arxiv.org/pdf/2302.10126); [ACM DOI](https://dx.doi.org/10.1145/3539618.3591901)
- **ADG-QPP (Machine Learning journal, 2024).** An unsupervised QPP for dense retrievers that measures how stable a query's ranking is when its *embedding* is perturbed — [Springer](https://link.springer.com/article/10.1007/s10994-024-06659-z)

### Inferences
- PQPP's best predictor reaches r ≈ 0.5 on P@10 and only about 0.2 on RR. Predicting which of six similar paraphrases is best for a *single-target* task is harder still, because the differences between variants are small and the outcome is close to binary (target in top 10 or not). Selection by QPP is therefore unlikely to capture much of the 6.3-point union gap.
- **One idea worth one experiment.** ADG-style perturbation stability (add Gaussian noise to the query embedding and measure Jaccard overlap of the top 10) is a dense-specific predictor that has not yet been tried here. It is cheap. Use it as a per-variant weight in weighted CombSUM rather than as a hard selector.
- Alternatively, an ITM-based predictor: the variant whose top-1 has the highest ITM probability. This turns a cross-encoder into a QPP signal.

### Gaps
- No paper found that evaluates NQC, WIG, clarity or score-gap predictors for CLIP/BLIP text→image retrieval with reported correlations.
- No study found on selecting among LLM paraphrases with QPP for dense retrieval.

## Hubness reduction / similarity normalization (IS, QB-Norm/DIS, CSLS)

### Takeaway
QB-Norm (a querybank-based inverted softmax with a "dynamic" safeguard) is training-free and gave +4.5 R@1 for CLIP ViT-B/32 on MSCOCO 5K text→image. It is cheap with 50K images: a querybank of a few thousand captions, which could include the paraphrases themselves or COCO training captions. It is directly applicable, and it addresses the tendency of some gallery images to appear in many top-10s. That tendency also biases agreement-based fusion, which rewards hub images that every variant retrieves.

### Cited Findings
- **Bogolin, Croitoru, Jin, Liu & Albanie, "Cross Modal Retrieval with Querybank Normalisation," CVPR 2022, pp. 5194–5205 (arXiv 2112.12777).** Joint embeddings suffer from hubness. QB-Norm renormalizes query-gallery similarities using a bank of training queries, with no retraining and no access to concurrent test queries — [CVF](https://openaccess.thecvf.com/content/CVPR2022/html/Bogolin_Cross_Modal_Retrieval_With_Querybank_Normalisation_CVPR_2022_paper.html); [arXiv HTML](https://arxiv.org/html/2112.12777v3)
  - MSCOCO 5K text→image R@1: CLIP ViT-B/32 30.3 → **34.8 (+4.5)**; MMT-OSCAR 52.2 → 53.9 (+1.7) (Table 10) — [arXiv HTML](https://arxiv.org/html/2112.12777v3)
  - Comparison of normalizers (MSR-VTT text→video R@1, baseline 14.9). In-domain querybank: GC 15.8, CSLS 16.8, IS 17.1, DIS 17.0. Far-domain querybank: IS **drops to 11.6** and CSLS to 13.4, while DIS holds at 14.9. Adversarial querybank: IS 12.3, DIS 14.9. DIS has the best geometric mean (15.8) — [arXiv HTML](https://arxiv.org/html/2112.12777v3)
  - Dynamic Inverted Softmax applies the inverted softmax only when the query's top-1 gallery item is in an "activation set" of hubs identified by the querybank. It uses k = 1 and β = 20. Performance rises with querybank size and saturates at a few thousand queries. A 5K querybank was used for the comparisons and 60K in Table 1. A training-set querybank performs comparably to a test-set one — [arXiv HTML](https://arxiv.org/html/2112.12777v3); [CVPR supplemental](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Bogolin_Cross_Modal_Retrieval_CVPR_2022_supplemental.pdf)
  - Code: [project page](https://vladbogo.github.io/QB-Norm/), GitHub `ioanacroi/qb-norm` — per [search result](https://openaccess.thecvf.com/content/CVPR2022/html/Bogolin_Cross_Modal_Retrieval_With_Querybank_Normalisation_CVPR_2022_paper.html)

### Inferences
- **Cost.** A querybank of 5K–10K COCO-train captions encoded with BLIP ITC, times 50K gallery images, gives a 5K × 50K similarity matrix (one matmul). It runs in seconds on an M4.
- **Choice of querybank.** Use in-domain captions (COCO train captions, or the VisDial/LLM paraphrases of *other* targets). Avoid far-domain banks, where plain IS hurts. Use DIS rather than plain IS.
- QB-Norm can be applied to each variant's scores *before* fusion. That may make CombSUM/RRF work better, because hub images that all variants retrieve would no longer be falsely rewarded by consensus.
- The +4.5 gain was for CLIP ViT-B/32 with a weak baseline. Gains for stronger models were smaller (+1.7 for MMT-OSCAR), so expect about +1–2 points R@10 for BLIP. That estimate is unverified for R@10.

### Gaps
- No QB-Norm numbers specifically for BLIP or for R@10 on COCO were found.
- DBNorm and other later hubness methods were not examined because the search budget ran out.

---
### Cross-cutting recommendation (inference, ranked by expected value per compute)
1. **BLIP ITM rerank of the pooled union (≤60 candidates), scored with the original caption.** This is the published BLIP protocol. It needs about 21K pairs (original only) to 124K pairs (all variants), roughly 1 hour on MPS or a T4. It is the only option with strong in-domain evidence, and it can approach the 77.4% union ceiling.
2. **QB-Norm/DIS on the ITC cosines before any fusion.** It takes seconds, and the evidence shows +1.7 to +4.5 R@1 on COCO for other models.
3. **Weighted fusion that favours the original** (Benham 70/30), plus z-normalization. This is cheap but has limited upside.
4. **A VLM (Qwen2-VL-2B / Qwen2.5-VL-3B) only as a final top-9 or top-16 listwise "choice" step after ITM.** Zero-shot pointwise yes/no reranking hurt COCO text→image in MM-Embed. Grids above 3×3 have no supporting evidence.
