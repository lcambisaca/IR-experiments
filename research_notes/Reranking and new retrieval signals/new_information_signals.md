# New information signals for text-to-image retrieval beyond text rewriting

Labels used throughout:
- **[Paper]**: a value reported by the cited paper.
- **[Local]**: computed for these notes from this repo's files (`assets/protocol/*.json`, `results/paraphrase/per_example.csv`).
- **[Estimate]**: my arithmetic or judgment. It was not measured.

No retrieval experiment was run for these notes. Every expected gain below is an estimate to test, not a result.

Paper values were extracted with a page-reading tool, so check any table against the paper before quoting it in a report. This matters most for the tables flagged in the Gaps sections.

## What the baseline allows, and how to rank the signals

### Takeaway
No signal found has strong evidence of a large caption-only (round 0) gain on a setup like ours. Hubness correction is the cheapest test, but the BLIP evidence points to about +0.7 R@10. Generated images have the best chance of adding real outside information, and they also carry the highest runtime risk and the weakest caption-only evidence.

### Cited Findings
- **[Local]** Original-caption rank distribution, all 2,064 queries:

| Target rank | Queries | Share |
|---|---|---|
| 1 | 864 | 41.9% |
| 2–5 | 452 | 21.9% |
| 6–10 | 152 | 7.4% |
| 11–20 | 177 | 8.6% |
| 21–50 | 197 | 9.5% |
| 51–100 | 95 | 4.6% |
| 101–1,000 | 124 | 6.0% |
| >1,000 | 3 | 0.1% |

- **[Local]** Cumulative recall: R@1 41.9, R@5 63.8, R@10 71.1, R@20 79.7, R@50 89.2, R@100 93.8. Source: `results/paraphrase/per_example.csv`.
- **[Local]** Captions average 11.8 words (median 11, p90 16). 24.7% contain a basic color word, 14.9% an exact number, 22.1% a number or quantity word such as "group" or "many", and 36.7% a color or exact number. These come from a simple keyword match, so they are approximate.
- **[Local]** All 2,064 targets are unique and all are in the manifest. All 50,000 manifest paths begin with `unlabeled2017/`. No JPEGs or `unlabeled2017` folder exist in the project tree, only saved vectors.

### Inferences
**Limits on any rerank [Estimate, arithmetic from the local data]:**
- A top-100 rerank can rescue at most 469 queries (22.7 points, ranks 11–100). It can never rescue the 127 queries (6.2%) ranked below 100.
- A top-20 rerank is capped at R@10 = 79.7, so it can add at most 8.6 points.
- Reordering alone can therefore beat the Qwen3 oracle's 79–81 in principle. The hard part is telling these targets apart from the distractors above them.

**Statistical power [Estimate]:**
- The unpaired standard error of R@10 is about 1.0 point at n=2,064 and about 2.0 points at n=500.
- A true gain of +0.7 cannot be seen on 500 captions without pairing.
- Run score-only methods on all 2,064 captions, and report a paired bootstrap CI plus win/loss counts (queries newly inside the top 10 versus newly outside it).

**Recommended order [Estimate]:**

| Priority | Signal | Expected R@10 change | Compute | New information? | Main risk |
|---|---|---|---|---|---|
| 1 | NNN or QB-Norm with a COCO train-caption bank | +0.3 to +2 | Minutes, including bank encoding | Some: population of outside queries | Bank leakage; small gain |
| 2 | PRF: Rocchio and α-QE | −0.5 to +0.5 | Seconds | Almost none | Query drift |
| 3 | SD-Turbo image query, one per caption, fixed fusion | −1 to +5 (wide) | Hours on T4; possibly a day or more on M4 | Yes: generator's visual prior | Hallucination; BLIP image-to-image weakness |
| 4 | BLIP ITM rerank, as the benchmark any rerank must beat | Unknown on ITC top-100; see Captions section | Low to moderate; requires JPEGs | Yes: cross-attention | Needs images |
| 5 | Captions of top candidates | 0 to +3 | Hours; requires JPEGs | Some, if the captioner is independent | Correlated with BLIP |
| 6 | Object and attribute verification | 0 to +1 | Hours to about a day | Some, on about a third of captions | Detector noise; little evidence |
| — | Official COCO metadata | Not applicable | — | Not fairly available | Leakage |

Priorities 1 and 2 are a one-session test. Run PRF even though I expect little: a null result is cheap, and it settles a question the earlier notes left open.

**Which control to use:**
- A method producing one ranked list is compared with **R@10 = 71.1 directly**, because both show the same 10 images. This applies to PRF, hubness correction, single-query fusion and all reranks.
- Best-of-N across separate lists is compared with **the original's recall at the same number of unique images shown**, on the same queries.
- Fusion weights and other hyperparameters are tuned by 2-fold cross-fitting on the 2,064 captions, or fixed in advance. Report only the held-out results.

**Corrections to earlier notes:**
1. `aggregation_reranking.md` suggests a querybank "could include the paraphrases themselves". **Do not do this.** The rewrites derive from test queries, so this breaks the querybank rule (see the hubness section).
2. `query_variation.md` calls DAR's 0.7/0.3 "turn-0 weights". The paper specifies them for the first two dialogue turns and does not say whether they apply at turn 0.
3. `query_variation.md` estimates SD-Turbo or SDXL-Turbo at "a few seconds per image" and "2–6 hours" on an M4. I found no M4 Mac measurement for this. The only same-chip data point is about 44 s per image, on an iPad.
4. `query_variation.md` expects "≥ +5 points" from generated images. This looks optimistic for a fast generator with human captions and untrained fusion.

### Gaps
- The priority table's gains are judgment calls, because no paper tests these signals with our model, gallery and captions.

## Generated-image queries at round 0 (caption only)

### Takeaway
No paper tests one-step or few-step open generators on human VisDial captions with BLIP. The available caption-only numbers come from simulated queries (GenIR), trained fusion (DMCL, Khan et al.) or a much smaller gallery (Flickr30K). Treat +1 to +5 R@10 as a hypothesis, and expect possible harm from untrained fusion.

### Cited Findings
**DAR**
- Long et al., "Diffusion Augmented Retrieval: A Training-Free Approach to Interactive Text-to-Image Retrieval", SIGIR 2025. **[Paper]** The text gives no turn-0 Hits@10 value. It says only that first-turn performance is comparable to state-of-the-art fine-tuned models, and Figure 3 plots the curve — [arXiv 2501.15379](https://arxiv.org/html/2501.15379v2).
- **[Paper]** The algorithm's loop starts at t=1, so turn 0 is not described as a retrieval step. Weights are 0.7/0.3 text/visual for the first two turns and 0.5/0.5 from turn 3, with 3 images per turn — [arXiv 2501.15379](https://arxiv.org/html/2501.15379v2).
- **[Paper]** End-of-dialogue Hits@10 gains over ChatIR on FLAN_BLIP2: SD3 +7.61, SD 2.1 +6.37, one image +6.43. These are not round-0 values. Generation takes about 5 s per query on an RTX 4090, and reformulation about 0.5 s — [arXiv 2501.15379](https://arxiv.org/html/2501.15379v2).

**GenIR**
- Yang et al., "GenIR: Generative Visual Feedback for Mental Image Retrieval" (2025; arXiv and a NeurIPS 2025 proceedings PDF). **[Paper]** Round 0 MSCOCO Hits@10: ChatIR text 60.56, GenIR text 74.47, GenIR generated image 89.71 — [arXiv 2506.06220](https://arxiv.org/html/2506.06220v2).
- **[Paper]** Queries are written by Gemma3 from the target image, and the paper never mentions VisDial. Retrieval uses BLIP-2 at 256 dimensions. The default generator is Infinity at 1024×1024 — [arXiv 2506.06220](https://arxiv.org/html/2506.06220v2).
- **[Paper]** Five generators were tested (Infinity, Lumina-Image-2.0, SD 3.5, FLUX.1, HiDream-I1), and Infinity and Lumina performed best. Cost is about 20 s per image on an A6000. The paper's cost ratio is inconsistent: 3.0× in a table, about 8× in the text — [arXiv 2506.06220](https://arxiv.org/html/2506.06220v2).
- **[Paper]** Failure types: images barely change across rounds, hallucinated content, and wrong retrieval-critical details such as a bench rendered as a chair. Visual feedback uniquely succeeds in 22.3% of cases where verbal feedback fails — [arXiv 2506.06220](https://arxiv.org/html/2506.06220v2).

**DMCL**
- Zhang et al., "Eliminating Hallucination in Diffusion-Augmented Interactive Text-to-Image Retrieval", SIGIR 2026. **[Paper]** On VisDial, DMCL beats ChatIR_DAR by 4.90 at round 0 and 7.37 at round 10. This compares a trained method with DAR, so it is not an untrained gain over text — [arXiv 2601.20391](https://arxiv.org/html/2601.20391v1).
- **[Paper]** **Failure report:** BEiT-3_DAR underperforms text-only BEiT-3 in early rounds. The "around 40%" inconsistency figure comes from AI judges that the authors call error-prone, and they caution against over-reading the ratios. The generator is SD 3.5 — [arXiv 2601.20391](https://arxiv.org/html/2601.20391v1).

**Khan et al. (the closest to true no-dialogue evidence)**
- Khan, Stojnić, Laskar, Elhoseiny, Tolias, "Category-level Text-to-Image Retrieval Improved: Bridging the Domain Gap with Diffusion Models and Vision Encoders", arXiv preprint 2025. **[Paper]** SD-Turbo, SD 2.1 and FLUX are all tested, but only as SD alone or all three combined. No per-generator table exists, so SD-Turbo's solo gain is unknown — [arXiv 2509.00177](https://arxiv.org/html/2509.00177).
- **[Paper]** Flickr30K caption retrieval, R@1/R@5/R@10: CLIP 64.9/87.3/92.0 versus their method 69.9/90.0/94.4. MetaCLIP 73.4/92.3/95.8 versus their method 74.8/93.1/96.3 — [arXiv 2509.00177](https://arxiv.org/html/2509.00177).
- **[Paper]** Mean mAP across 15 category benchmarks by image count, SD alone: k=1 67.1, k=2 67.6, k=3 67.8, k=4 67.9, k=5 68.0. All three generators: 68.4 to 69.0 — [arXiv 2509.00177](https://arxiv.org/html/2509.00177).
- **[Paper]** **Key warning from the ablation (5 SD images, text baseline 62.6):** average aggregation 61.0, fixed λ=0.5 63.2, full trained method 68.0. Most of the gain needs the trained components — [arXiv 2509.00177](https://arxiv.org/html/2509.00177).
- **[Paper]** Encoder choice matters. On class-name queries, image-only mAP is DINOv2 53.7 versus CLIP 41.4, and text plus image is 61.0 versus 56.4. Generated-image queries trail real-image queries by 11.6% — [arXiv 2509.00177](https://arxiv.org/html/2509.00177).
- **[Paper]** Failure reports: generated images can miss key cues such as a hammerhead shark's head, and the method can fall below the text baseline when image queries land near negatives. Runtime is not reported — [arXiv 2509.00177](https://arxiv.org/html/2509.00177).

**Generator properties and runtime**
- SD-Turbo is designed for single-step synthesis, with `num_inference_steps=1` and `guidance_scale=0.0` — [SD-Turbo model card mirror](https://huggingface.co/plmkoij/sd-turbo). SDXL-Turbo is trained for 512×512 — [Diffusers docs](https://huggingface.co/docs/diffusers/using-diffusers/sdxl_turbo).
- **Forum-reported, weak evidence:** SDXL-Turbo, iPad Pro M4 16GB: 2 min 55 s for four 512×512 images, or about 44 s each. M3 Max 36GB: 59 s for the same batch, or about 15 s each — [MacRumors thread](https://forums.macrumors.com/threads/ipad-pro-m4-10-core-16gb-much-faster-than-9-core-8gb-for-sd.2426657).
- **Anecdote, weak evidence:** FLUX schnell, 2 steps, about 30 s on an M4 Max through mflux, resolution unstated — [Reddit mirror](https://redlib.ssps.io/r/FluxAI/comments/1kyv79p/can_anyone_verify_what_is_the_expected_speed_for).

### Inferences
**What the papers mean for us [Estimate]:**
- GenIR's +15 points likely overstates our gain. A VLM that sees the target writes query text, and our captions are short human text with a stronger BLIP baseline (71.1 versus 60.56 for its ChatIR row).
- Khan et al.'s +2.4 R@10 uses a trained aggregator, a tuned λ, DINOv2 and a 1K-image gallery. A fixed 0.7/0.3 mix with BLIP vectors could land near zero.
- A 22.3% complementarity figure does not imply a fused gain. To exploit it, fusion must know when to trust the image, which is the role of DMCL's and Khan's trained parts.
- BLIP's 256-dimensional ITC space was trained for text-image contrast, so image-to-image performance is an open question. Measure image-only R@10 as a diagnostic.

**Recommended design:**
- Prompt: the raw caption, with no LLM step.
- Generator: SD-Turbo, 1 step, 512×512, fixed seed.
- Encoder: the pinned BLIP revision in the same eval mode as the cache. Generated images must pass through the same preprocessing as the saved vectors.
- Pilot: the 500-caption subset first.
- Conditions: image-only; fusion with fixed w=0.7; w chosen by cross-fitting; and 3 images per caption on a subset, as the only test of more seeds.

**Measurement:**
- Fusion produces one list, so compare it with R@10 = 71.1 directly.
- Report "new image" evidence too: among rescued queries, how many had original rank 11–20, 21–100 and >100. Rescues from >100 cannot come from looking slightly deeper.
- If used as a separate list in best-of-2, the control is the original's R@20 on the same queries (79.7 on all 2,064, about +8.6 points). This is the bar the text variants failed.

**Runtime [Estimate]:**
- At the iPad figure of 44 s, 500 captions take about 6 hours and 2,064 about 25 hours. A Mac with active cooling may be meaningfully faster, so time 20 images before planning.
- T4: I found no SD-Turbo measurement. My unmeasured expectation is 1–3 s per image, or 0.6–1.7 hours for 2,064. Colab session limits still apply.
- FLUX schnell is a poor first test: it is slow on Macs, and diffusers MPS support for a newer FLUX variant is reported as unstable — [Lilting guide](https://lilting.ch/en/articles/flux2-klein-apple-silicon).

### Gaps
- No caption-only result found for SD-Turbo alone, SDXL-Turbo, SD 1.5 or FLUX schnell on VisDial or COCO. GenIR's "FLUX.1" variant was not identified.
- DAR's turn-0 value exists only in a figure, and DMCL's absolute values likewise. Neither could be read from the text.
- No base M4 Mac or T4 timing was found for any of these generators.
- Khan et al.'s Flickr30K run: the paper's text does not say whether the aggregator was trained for that experiment.

## Pseudo-relevance feedback in embedding space

### Takeaway
The most directly relevant paper found **no meaningful PRF gain** on the same cross-modal task: its COCO rows are flat or slightly lower, and its Flickr30k rows change by at most 0.5 points. Large α-QE and k-reciprocal gains come from settings with many relevant items, or with re-ID distances, which do not match ours. Run PRF because it takes seconds, but expect about zero.

### Cited Findings
- Khaertdinov, Popa, Tintarev, "A Little More Like This: Text-to-Image Retrieval with Vision-Language Models Using Relevance Feedback", arXiv 2025, [listed at WACV 2026](https://wacv.thecvf.com/virtual/2026/poster/305). **[Paper]** Rocchio variant with α=0.8, β=0.1, γ=0.1, τ=0.05, K=5 — [arXiv 2511.17255](https://arxiv.org/html/2511.17255v1).
- **[Paper]** Two-turn results on COCO (5K test gallery), Hits@1/Hits@5/MRR@5 — [arXiv 2511.17255](https://arxiv.org/html/2511.17255v1):

| Backbone | No feedback | PRF |
|---|---|---|
| CLIP-B/32 | 0.295/0.542/0.385 | 0.295/0.541/0.385 |
| CLIP-L/14 | 0.347/0.594/0.439 | 0.347/0.593/0.437 |
| BLIP-2 | 0.543/0.794/0.639 | 0.541/0.791/0.636 |

- **[Paper]** The authors say PRF fails to gather useful feedback from retrieved image embeddings, and they point to the modality gap and the use of global embeddings only. The paper does not prove these causes — [arXiv 2511.17255](https://arxiv.org/html/2511.17255v1).
- Radenović, Tolias, Chum, "Fine-tuning CNN Image Retrieval with No Human Annotation" (TPAMI 2019 per earlier notes). **[Paper]** α-QE weights neighbors by similarity^α, with α=3 and nQE=50. α=0 reduces to average QE — [ar5iv 1711.02512](https://ar5iv.labs.arxiv.org/html/1711.02512).
- **[Paper]** VGG-GeM mAP without and with α-QE: Oxford5k 87.9→91.9, Oxford105k 83.3→89.6, Paris6k 87.7→91.9, Paris106k 81.3→87.6. These benchmarks average 52 (Oxford) and 163 (Paris) relevant images per query — [ar5iv 1711.02512](https://ar5iv.labs.arxiv.org/html/1711.02512).
- Zhong et al., "Re-ranking Person Re-identification with k-reciprocal Encoding" (CVPR 2017). **[Paper]** Market-1501 IDE(R) rank-1/mAP: 72.54/46.00→74.85/59.87. **CUHK03 single-shot: small or no gains**; the authors say it "does no harm". Parameters: k1=20, k2=6, λ=0.3, or k1=7, k2=3, λ=0.85 for single-shot — [ar5iv 1701.08398](https://ar5iv.labs.arxiv.org/html/1701.08398).
- **[Paper]** k-reciprocal needs gallery-to-gallery distances, O(N²) offline, then O(N) per query plus O(N log N) ranking — [ar5iv 1701.08398](https://ar5iv.labs.arxiv.org/html/1701.08398).
- Iscen, Tolias, Avrithis, Furon, Chum, "Efficient Diffusion on Region Manifolds", CVPR 2017. Query times are well below a second, and diffusion is run on regional descriptors — [CVF](https://openaccess.thecvf.com/content_cvpr_2017/html/Iscen_Efficient_Diffusion_on_CVPR_2017_paper.html). Third-party review, unverified: INSTRE mAP 89.6 regional versus 80.5 global — [Liner review](https://liner.com/review/efficient-diffusion-on-region-manifolds-recovering-small-objects-with-compact).
- Trans-media feedback (using a text result's image as the next query, and the reverse) is an old idea, documented in Xerox's ImageCLEF work. No comparable numbers were retrieved — [XRCE at ImageCLEFphoto 2007](https://europe.naverlabs.com/research/publications/xrce-s-participation-to-imageclefphoto-2007/).

### Inferences
**When PRF hurts on our setup [Estimate]:**
- There is exactly one relevant image in 50K. α-QE's gains come from averaging many relevant neighbors, which we do not have. CUHK03 single-shot is the closest structural analog, and it showed about no gain.
- For the 36.2% of queries with the target outside the top 5, K=5 feedback contains only distractors, so the query moves toward the wrong images. This is the drift that the paper's GRF also shows from round 3.
- When the target is already in the top few results, PRF mostly reinforces what is already correct.
- PRF draws on no outside information; it only re-weights image vectors already behind the original list.

**Measurement:**
- Each variant yields one list, so compare with R@10 = 71.1.
- Grid: Rocchio α∈{0.7, 0.8, 0.9} and K∈{1, 3, 5}; α-QE exponent 3 and nQE∈{5, 10, 50}; 2-fold selection.
- Report queries gained and lost, split by original rank.

**Runtime [Estimate]:**
- PRF: seconds on CPU with one matrix multiply (2,064×50K×256).
- The 50K×50K kNN graph: minutes at most on the M4. Saved image vectors are enough.
- Neighbor-overlap and diffusion: minutes. Treat them as lower priority than Rocchio because there is no cross-modal evidence for them.

### Gaps
- No text-to-image result found for k-reciprocal or kNN-graph diffusion with BLIP or CLIP.
- Oxford and Paris numbers for diffusion were not retrieved from the paper.
- AQE (α=0) numbers appear only in a figure in Radenović et al.

## Hubness correction with saved vectors

### Takeaway
NNN on BLIP on COCO gained about +1.8 R@1 and +0.7 R@10, much less than CLIP's gains. With a well-matched bank and our larger gallery, I estimate +0.3 to +2 R@10. It is the cheapest test, and leakage is the main thing that can invalidate it.

### Cited Findings
**NNN**
- Chowdhury, Wang, Shenoy, Kiela, Schwettmann, Thrush, "Nearest Neighbor Normalization Improves Multimodal Retrieval", EMNLP 2024, pp. 22571–22582 — [ACL Anthology](https://aclanthology.org/2024.emnlp-main.1257/). **[Paper]** Bias b(r) = α·(mean of the top-k reference-query scores for r), and the corrected score is s(q,r) − b(r) — [arXiv 2410.24114](https://arxiv.org/html/2410.24114).
- **[Paper]** Image retrieval uses training captions as the reference, 20% of training data in the main experiments. Tuning uses a held-out training subset the same size as the test set, with α∈{0.25…1.5}, k∈{1…512}, optimizing R@1 — [arXiv 2410.24114](https://arxiv.org/html/2410.24114).
- **[Paper]** COCO image retrieval, Table A10 (5K gallery; recall % with 95% CI) — [arXiv 2410.24114](https://arxiv.org/html/2410.24114):

| Model | Method | R@1 | R@5 | R@10 |
|---|---|---|---|---|
| BLIP | Original | 62.72 ± 0.6 | 85.16 ± 0.44 | 91.32 ± 0.35 |
| BLIP | NNN, Flickr reference | 63.1 ± 0.6 | 85.28 ± 0.44 | 91.52 ± 0.35 |
| BLIP | NNN, COCO reference | 64.49 ± 0.59 | 86.33 ± 0.43 | 92.02 ± 0.34 |
| BLIP ft. Flickr | Original | 56.47 ± 0.61 | 81.18 ± 0.48 | 88.45 ± 0.4 |
| BLIP ft. Flickr | NNN, COCO reference | 60.03 ± 0.61 | 83.11 ± 0.46 | 89.66 ± 0.38 |

- **[Paper]** COCO R@1, Table 1, Original/DBNorm/NNN Flickr reference/NNN COCO reference: CLIP 30.43/37.82/33.45/37.53; BLIP ft. COCO 62.68/64.00/62.82/64.44. DBNorm tuning takes 100× the compute — [arXiv 2410.24114](https://arxiv.org/html/2410.24114).
- **[Paper]** A smaller reference costs little: CLIP COCO R@1 is 37.74 (full), 37.48 (50%), 37.53 (20%), 37.43 (10%). With Faiss, bias computation takes 0.13–0.41 s versus 21–31 s exhaustive on GPU, with at most 0.2% accuracy loss — [arXiv 2410.24114](https://arxiv.org/html/2410.24114).
- **[Paper]** **Limit:** for BLIP's cross-attention image-text matching version, R@1 goes only from 66.16 to 66.24, which the authors call not significant. Fine-tuned BEiT-3 rows lose up to 0.3 — [arXiv 2410.24114](https://arxiv.org/html/2410.24114). The package is [`nnn-retrieval`](https://pypi.org/project/nnn-retrieval/).

**QB-Norm**
- Bogolin, Croitoru, Jin, Liu, Albanie, "Cross Modal Retrieval with Querybank Normalisation", CVPR 2022, pp. 5194–5205. **[Paper]** MSCOCO 5K R@1/R@5/R@10: CLIP ViT-B/32 30.3/56.1/67.1 → 34.8/59.9/70.4; MMT-OSCAR 52.2/80.2/88.0 → 53.9/80.5/88.1. Settings: β=20, k=1 — [arXiv 2112.12777](https://arxiv.org/html/2112.12777v3).
- **[Paper]** QB-Norm works without concurrent access to test queries, and training-set querybanks are used — [arXiv 2112.12777](https://arxiv.org/html/2112.12777v3). Earlier notes also recorded that with a far-domain bank on MSR-VTT, IS falls from a 14.9 baseline to 11.6 while DIS holds at 14.9. This was not re-checked here.

**DBNorm**
- Wang, Jian, Xue, "Balance Act: Mitigating Hubness in Cross-Modal Retrieval with Query and Gallery Banks", EMNLP 2023, pp. 10542–10567 — [ACL Anthology](https://aclanthology.org/2023.emnlp-main.652). **[Paper]** MSCOCO 5K R@1/R@5/R@10 — [arXiv 2310.11612](https://arxiv.org/html/2310.11612v1):

| Backbone | Baseline | IS | DIS (QB-Norm) | DBNorm (DualDIS) |
|---|---|---|---|---|
| CLIP | 30.31/54.74/66.12 | 35.15/60.71/71.20 | 35.16/60.70/71.19 | 37.92/63.35/73.37 |
| Oscar | 52.50/80.03/87.96 | 52.77/80.03/87.99 | 53.47/80.02/87.69 | 53.91/80.57/88.10 |

- **[Paper]** Banks use 20% of training data, and the test gallery is not used to build them. Note that QB-Norm *lowers* Oscar's R@10 by 0.27 here — [arXiv 2310.11612](https://arxiv.org/html/2310.11612v1).

### Inferences
**Are BLIP gains expected? [Estimate]**
- Yes, but small. The pattern across papers is that un-fine-tuned CLIP gains +3 to +7 R@10, while fine-tuned models range from about −0.3 to +2 (for example BLIP +0.7, ALBEF ft. COCO +1.18, ALBEF ft. Flickr +1.99 with a COCO reference, and QB-Norm on Oscar −0.27). Our checkpoint's name indicates a COCO-trained model, so it belongs with the second group, nearest the BLIP row.
- Possible upside: our gallery is 10× larger, and our baseline R@10 is 20 points lower than BLIP's in Table A10, which leaves more queries near the cutoff.
- Possible downside: NNN's Flickr-reference row gains only +0.2 R@10, so a poorly matched bank nearly removes the gain. VisDial val captions may differ in style from COCO train captions.
- Which BLIP checkpoint and head NNN used is unstated, and the tables label it inconsistently: Table A10's "BLIP" row matches Table 1's "BLIP ft. COCO" apart from rounding, so treat them as the same model. Its 62.72 baseline suggests embedding scores rather than ITM, but this is my reading.

**Method choice:**
- **CSLS is one point on NNN's grid (my derivation).** CSLS = 2s − r(q) − r(g). r(q) is constant within a query's ranking, so ranking by CSLS equals ranking by s − 0.5·r(g), which is NNN with α=0.5.
- Test NNN and DIS. IS and DIS are nearly identical on CLIP with an in-domain bank, and DIS is the safer of the two on far-domain banks.
- Skip DBNorm first: its gallery bank uses training-set images we have not encoded, and on BLIP it did not clearly beat NNN's COCO reference (64.00 versus 64.44 and 59.72 versus 59.70 R@1).

**Querybank rules (my synthesis; the papers state only the training-bank practice):**
1. **Fair:** COCO train captions, for example a random 10–20K. Their images should not be in the gallery; verify this by image ID.
2. **Not fair:** any of the 2,064 test captions, or the 10,320 Qwen rewrites or the strategy variants derived from them. Their targets are in the gallery, so a bank containing them would change the scores of exactly those images using test knowledge.
3. **Not fair without disclosure:** cross-fold VisDial val captions. Their targets are also in the gallery and are known non-targets for held-out queries, so demoting them gives a small unearned boost. If used, report it as a separate, optimistic sensitivity run.
4. **Hyperparameters:** tune on captions from the training side or by 2-fold cross-fitting, never on the full test set. Select on R@10 rather than NNN's R@1, and state the change.
5. **Pool:** all 50K gallery vectors may be used to compute the bias, since this needs no test query.

**Measurement:**
- One list, so compare with R@10 = 71.1. All 2,064 captions, paired bootstrap, gains and losses by original rank.
- Log hub statistics too (the k-occurrence skew over the bank), since gains should track them.
- Expected signature: gains concentrated at original ranks 11–20, with hub images dropping out of many top-10 lists.

**Runtime [Estimate]:**
- Bank encoding, 10–20K captions: minutes on the M4. Bank×gallery scores: minutes at most on CPU in batches.
- Each α/k evaluation: under a second once the bias is cached. Memory: chunk the scores, since 20K×50K float32 is 4 GB.

### Gaps
- No BLIP-specific hubness number exists for a 50K gallery, nor for VisDial captions.
- The bank pilot was not run. The COCO annotation download needed for a fair bank was denied in this session, so effects on our setup are untested.
- Disjointness of COCO train and unlabeled2017 image IDs was not verified.

## Captions of candidates as a rerank signal

### Takeaway
I found no paper that directly tests caption-then-text-text rerank on top of BLIP. The closest evidence (GRF on BLIP-2) shows a small gain at the very top and no gain at Hits@5. Direct visual reranking with MLLMs shows much larger gains, but from a weaker base and on a smaller gallery. Any caption signal should be compared with BLIP's own ITM head.

### Cited Findings
- Khaertdinov et al. **[Paper]** GRF captions the candidate images instead of rewriting the query: LLaVA-1.5-7B, 8-bit, under 10 words, with Rocchio over the top-K captions. MRR@5 peaks at 4–5 items — [arXiv 2511.17255](https://arxiv.org/html/2511.17255v1).
- **[Paper]** COCO Hits@1/Hits@5/MRR@5, no feedback → GRF: BLIP-2 0.543/0.794/0.639 → 0.562/0.792/0.649; CLIP-L/14 0.347/0.594/0.439 → 0.373/0.596/0.457; CLIP-B/32 0.295/0.542/0.385 → 0.330/0.561/0.417. So the gain shrinks as the backbone improves, and Hits@5 on BLIP-2 falls by 0.2 points — [arXiv 2511.17255](https://arxiv.org/html/2511.17255v1).
- **[Paper]** GRF declines from the third round from query drift. Caption generation cost is not reported; the authors note only that captions can be precomputed — [arXiv 2511.17255](https://arxiv.org/html/2511.17255v1).
- Chen, Xu, Qi, Guo, "MLLM Is a Strong Reranker", arXiv preprint 2024. **[Paper]** MS-COCO, top-K reranking from CLIP-L/14-336 (K unstated), R@1/R@5/R@10: base 57.18/83.24/91.90; LLaVA-13B 71.10/92.02/95.96; Qwen-VL-Chat with caption-aware tuning 76.62/93.56/96.26 — [arXiv 2407.21439](https://arxiv.org/html/2407.21439). This asks an MLLM about the image directly, and does not use text-text matching.
- Wu, Luo, Fang, Wang, Ouyang, "Cap4Video: What Can Auxiliary Captions Do for Text-Video Retrieval?", CVPR 2023. A zero-shot caption-query branch complements query-video matching, and the full method reports MSR-VTT 51.4% and other state-of-the-art values. It is a video result and a jointly designed method, so the branch's separate gain was not retrieved — [arXiv 2301.00184](https://arxiv.org/abs/2301.00184v3).
- Li et al., BLIP (2022). The standard scheme reranks k=256 ITC candidates on COCO with the ITM head — [arXiv 2201.12086](https://arxiv.org/pdf/2201.12086). NNN's tables show BLIP 62.72 R@1 and an ITM version at 66.16, about +3.4 — [arXiv 2410.24114](https://arxiv.org/html/2410.24114). The checkpoints may differ, so this is only suggestive.

### Inferences
**Does it help beyond BLIP? [Estimate]:**
- Expected R@10 change for text-text rerank alone: 0 to +3. Short captions lose detail, and a BLIP caption shares a backbone with the scorer. An independent captioner should add more; test a different model family.
- The MLLM numbers likely overstate what is possible for us. They start from a lower CLIP base and rerank a 5K gallery, and LLaVA-13B or Qwen-VL are heavy for 16GB unified memory or a T4 at this scale.
- `blip-itm-large-coco` includes the ITM head, so ITM on the top-100 is the natural benchmark. A caption signal is only interesting if it improves on ITM, or on an ITM-plus-ITC fusion, by more than the paired CI.

**Measurement:**
- Rerank the original top-100 with text-text score fused with ITC (weight cross-fitted), and compare with R@10 = 71.1.
- Report also ITM alone and ITC+ITM+caption, to show unique contribution. Report a query-level breakdown for original ranks 11–100.

**Runtime and prerequisite [Estimate]:**
- **JPEGs are needed**, and the project has only vectors. Fetch only the union of the 2,064 queries' top-100 candidates. That union should be well below the 206,400-pair worst case, and caption each unique image once.
- Captioning at 10–50 images/s on a T4 (unmeasured): up to 1–6 hours at the worst case, and likely much less after deduplication. On an M4, assume several times slower.
- Sentence-embedding comparison: minutes on CPU. A cross-encoder on 206,400 pairs: tens of minutes on CPU, unmeasured.

### Gaps
- No paper found for caption-then-text-text rerank on BLIP. No T4 or M4 timings were found for BLIP or other captioners.
- Table 10 of Chen et al. has suspicious identical Flickr rows for two InternVL models, likely an extraction error or a typo in the paper, so check the PDF.

## Object or attribute verification signals

### Takeaway
I found no paper reporting a retrieval gain from detector verification of candidates. The best evidence on a BLIP-family model is close to zero (Q-Pert: R@10 92.67→92.65). Only about 37% of our captions contain a color or exact number, which limits the addressable share. Keep this at low priority.

### Cited Findings
- Sogi, Shibata, Terao, "Object-Aware Query Perturbation for Cross-Modal Image-Text Retrieval", ECCV 2024. **[Paper]** BLIP2 COCO 5K R@1/R@5/R@10: 68.25/87.74/92.67; with Q-Pert (CO-DETR boxes) 68.35/87.72/92.65; with Q-Pert (Entities boxes) 68.34/87.76/92.63. Small-object subset R@1: 59.87 → 60.09–60.17 — [arXiv 2407.12346](https://arxiv.org/html/2407.12346). This feeds detections into the model and is not candidate verification, so it is indirect.
- **[Paper]** Detection can be done in advance for text-to-image. Added visual-side cost: 128→187 ms on an RTX 8000 and 321→413 ms on a 1080Ti — [arXiv 2407.12346](https://arxiv.org/html/2407.12346).
- GenEval (arXiv 2310.11513) evaluates generated images using a detector for presence and count, and CLIP on crops for color. It reports that detectors yield excess low-confidence boxes when several same-type objects appear, which makes counting unreliable — [arXiv 2310.11513](https://arxiv.org/pdf/2310.11513).
- LogicRank (Deiseroth, Schramowski, Shindo, Dhami, Kersting; arXiv 2022) reports that CLIP cannot consistently rerank generated samples and proposes logic-based reranking. No numbers were retrieved, and the abstract page does not describe a detector variant — [arXiv 2208.13518](https://arxiv.org/abs/2208.13518).
- **Speeds:** YOLO-World-L: 52.0 FPS on a V100, per its authors, who also describe transformer detectors such as Grounding DINO as often under 3 FPS — [Roboflow summary](https://blog.roboflow.com/what-is-yolo-world/). Grounding DINO 1.6 Edge: 15.1 FPS at 640×640 on A100 hardware, per DINO-X — [arXiv 2411.14347](https://arxiv.org/pdf/2411.14347).

### Inferences
**Addressable share [Local + Estimate]:**
- 36.7% of captions contain a color or exact number. Generic nouns are more common, but BLIP already models those well, and a wrong hard filter deletes true targets.
- Use verification as a soft penalty rather than a filter, and only when detector confidence is high.
- Counts are the riskiest signal, given GenEval's finding. For color, use a CLIP or BLIP crop check rather than a detector label.
- Scene-graph matching adds a parser and a relation model on top of these error sources, and I found no evidence it would repay that cost here.

**Cost for 100 candidates per query [Estimate, worst case without deduplication]:**
- 206,400 detections. YOLO-World-L at 52 FPS: about 66 minutes, or about 2 s per query, at V100-class speed.
- A transformer detector at 3 FPS: about 19 hours, or about 33 s per query.
- A T4 will differ, and images are required. OWLv2: no speed data found. Deduplicating images and using a fixed offline vocabulary would reduce this substantially.

**Measurement:**
- Rerank the top-100, compare with R@10 = 71.1, using cross-fitted weights.
- Report the subset containing checkable attributes separately, and the rate at which verification wrongly penalizes the true target. That rate is the main safety number.
- A cheap go/no-go: run on the 469 queries at ranks 11–100 with a sample of candidates. If true targets do not pass checks clearly more often than the distractors above them, stop.

### Gaps
- No retrieval gain found for YOLO-World, GroundingDINO, OWLv2 or scene-graph verification on captions. No OWLv2 latency or T4 benchmark found.
- GenEval's authors and venue were not checked on the source page.

## Per-image metadata and leakage

### Takeaway
Official COCO annotations appear unusable here: every gallery file, including every target, sits in `unlabeled2017`, which to my knowledge has no captions or object annotations. Using human annotations would not be a fair retrieval signal even if they existed. They could serve only as a separately labeled oracle bound. Machine-derived metadata applied to all candidates is fair.

### Cited Findings
- **[Local]** All 50,000 manifest paths and all 2,064 targets are under `unlabeled2017/`.
- ChatIR's dialogues are "based on the VisDial1.0 validation images", with "Images are taken from COCO" — [ChatIR repo](https://github.com/levymsn/ChatIR). **Conflict:** other sources say the 2,064 val images come from Flickr, with 123,287 COCO images used for train — [hyper.ai VisDial entry](https://hyper.ai/en/datasets/16993). Both can hold if the val images are also in COCO's unlabeled set, which is a Flickr-sourced split as far as I recall, but I did not verify this. Our `baseline_matched.json` file name suggests such a mapping was made.
- Dialogue rounds beyond the caption come from human VisDial Q&A about the target — [ChatIR repo](https://github.com/levymsn/ChatIR).

### Inferences
**Leakage risks, in order of severity (my analysis):**
1. **Target-only metadata is a direct answer leak.** VisDial captions and dialogues exist only for the 2,064 targets. Any feature whose presence depends on them reveals the target among 50K images, even if its text content is never compared. Matching a caption against "its own" human caption would be exact-match retrieval.
2. **Unequal coverage leaks even without text.** If any annotation source covers only some gallery images, a missing-value pattern can correlate with target status. Every signal must be computed the same way for all images, or at least for all candidates. Check this before use by comparing coverage on targets and non-targets.
3. **Human annotations answer the verification question for free.** Even with uniform coverage, ground-truth objects remove the detector and caption errors that a real system has. Results would not transfer and would not be comparable to ChatIR, PlugIR or DAR.
4. **Later-round dialogue is out of scope at round 0.** It would be information from the human about the target, changing the task.

**Fair use:**
- Fair: captions or detections generated by a model that sees all candidates in the same way, with no test-specific tuning.
- Fair: COCO train captions as a querybank, and COCO train annotations for fitting a model, if those images are not in the gallery.
- Fair only as a labeled upper bound: "oracle detector" analysis on images with real annotations. This would need a labeled gallery, which is a different experiment from ours.

**Measurement and cost:**
- There is no R@10 claim to make with official metadata. For machine-derived metadata, apply the rules in the caption and detector sections.
- A coverage audit is trivial: a set comparison of image IDs against annotation files, in seconds, once the files are available.

### Gaps
- I could not confirm from the official page that `unlabeled2017` has no captions or instance annotations, because the fetched COCO home page did not expose the download section. Check [cocodataset.org](https://cocodataset.org/) and compare IDs against the annotation files. The planned local check did not run because the download was denied.
- How the VisDial val images were matched to `unlabeled2017` files was not traced, so the provenance question above stays open.
