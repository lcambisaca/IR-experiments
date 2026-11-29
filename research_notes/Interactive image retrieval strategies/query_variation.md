# Query Variation, Expansion and Decomposition for Text-to-Image (and Dense) Retrieval

Setup these notes target: BLIP ITM-large-COCO (256-d, cosine) over 50K COCO images, 2,064 VisDial captions as queries, Recall@10. Current numbers: original caption 71.1%; best-of-6 oracle (original + 5 Qwen3-4B paraphrases) 77.4%; a single paraphrase 69.0%. Goal: raise the ceiling toward 85%.

Note on comparing numbers: ChatIR, PlugIR, DAR and GenIR all use the same 2,064-dialogue VisDial/COCO protocol (50K search space) and report **Hits@10**. With a single target image per query, Hits@10 is the same as our Recall@10, so their numbers can be compared directly with ours, as long as the encoder is the same.

Research ran with about 16 tool calls. Items marked "(not re-verified this session)" come from well-known papers whose exact figures I did not re-fetch.

---

## 1. Multi-query generation, diversity, and how many variants

### Takeaway
LLM multi-query rewriting does help dense/RAG retrieval, but the literature suggests a small number of *strategy-diverse* rewrites (around 2–5) works better than many near-paraphrases. Diversity comes from **different rewriting strategies** (expand, simplify, refocus, decompose), not from sampling temperature. This matches our observation: plain paraphrases (Jaccard ~0.55) add ~6 points of oracle headroom but no single-query gain.

### Cited Findings
- **DMQR-RAG** (Diverse Multi-Query Rewriting, arXiv 2411.13154, Nov 2024) uses four distinct rewriting strategies, each working at a different "information level", plus adaptive strategy selection. Dynamic selection cut the average number of rewrites by nearly 40% (to about 2.5) while still improving retrieval and answer quality. Both 1 rewrite and 4 rewrites can hurt: too few relevant documents, or too much noise. — [DMQR-RAG](https://arxiv.org/abs/2411.13154v1)
- **RaFe** (arXiv 2405.14431, 2024): QA quality peaks at about 4–5 rewrites, but ranking precision is near its best at 2–3. The authors recommend 2–3 rewrites as the practical trade-off. — [RaFe](https://arxiv.org/pdf/2405.14431)
- **RAG-Fusion** (Z. Rackauckas, IJNLC 13(1), Feb 2024, arXiv 2402.03367) has the LLM generate several reformulations, run a vector search for each, and merge the lists with Reciprocal Rank Fusion, score = Σ 1/(rank + k). Evaluation was manual only, with no quantitative retrieval metrics. Failure mode: answers drifted off-topic when generated queries were not close enough to the original. — [RAG-Fusion](https://arxiv.org/abs/2402.03367v1)
- **GQE / "Bridging Information Asymmetry in Text-video Retrieval"** (Bai, Xiao, He, Wang, Zhang, Brox, Shou; ICLR 2025, arXiv 2408.07249). At test time an LLM generates "semantically diverse queries", and a selection module keeps a subset that **maximizes distance between selected queries in embedding space** while staying relevant. This reduces cost and improves accuracy (SOTA on MSR-VTT, MSVD, LSMDC, VATEX). The abstract gives no numbers; I could not extract the ablation tables. — [arXiv abs](https://arxiv.org/abs/2408.07249); [summary](https://themoonlight.io/es/review/gqe-generalized-query-expansion-for-enhanced-text-video-retrieval)
- TREC AVS 2025 video-search systems (participant notebooks):
  - AFRL generated **100 LLM reformulations** per topic and averaged their text embeddings into one pooled query. — [AFRL TREC AVS](https://trec.nist.gov/pubs/trec34/papers/AFRL.avs.pdf)
  - CERTH-ITI generated rephrasings "at different levels of textual detail", scored them with several VLMs, and combined them by weighted score aggregation. — [CERTH-ITI](https://trec.nist.gov/pubs/trec34/papers/CERTH-ITI.avs.vqa.pdf)
  - Neither isolates the gain from averaging.
- **LangChain MultiQueryRetriever**: by default the LLM writes 3 alternative phrasings, each is retrieved, and the union of unique documents is returned. This is a union/recall-oriented pattern, not a fusion score. (Not re-verified this session.)
- A 2026 study (arXiv 2603.13301) finds that prompt-only LLM rewriting can help or hurt dense retrieval depending on the domain. — [arXiv 2603.13301](https://arxiv.org/abs/2603.13301)

### Inferences
- Our oracle gap (77.4 vs 71.1) is the "union" ceiling. Production methods turn it into real gains through fusion: RRF, max-score, or mean of embeddings. We should report **both** the oracle best-of-N and a realizable fusion (RRF over the 6 lists; mean-embedding; max-sim per image), so the ceiling is not mistaken for achievable accuracy.
- To raise the ceiling, add **structurally different** variants (refocus, decompose, detail-swap, generated image) rather than more paraphrases. Paraphrases with Jaccard 0.55 are probably close neighbours in BLIP space. Measure diversity in **BLIP embedding cosine** and **top-10 list overlap** between variants, not just word Jaccard. Low top-10 overlap is what raises the oracle.
- A GQE-style greedy max-min-distance selection over, say, 15 generated variants to keep 5 is cheap: only text encodes are needed. It is testable directly.
- Diminishing returns are likely past about 5–8 variants for fusion. For the *oracle*, recall can only go up with N, so report oracle-vs-N curves with a matched random baseline. Even random noise variants raise an oracle, so the curve needs a reference.

### Gaps
- No paper found that reports best-of-N **oracle** recall as a function of N and diversity for text-to-image retrieval. GenIR's hybrid oracle (Section 2) is the closest.
- GQE ablation numbers (diverse vs random selection, number of queries) could not be extracted (PDF not parseable).

---

## 2. Generative expansion: HyDE / Query2doc and "imagine-then-retrieve" with diffusion

### Takeaway
For text-to-image retrieval on exactly our benchmark (VisDial/COCO 50K, BLIP-family encoders), **generating images from the text and doing image-to-image (or fused) retrieval is the strongest-evidenced single lever**. DAR gives +4 to +9 Hits@10 points with BLIP. GenIR shows generated-image queries far above text queries on COCO at turn 0, plus large complementarity: visual succeeds in 22% of verbal failures, giving a 93.4% hybrid oracle. This is the best candidate to push the best-of-N ceiling toward 85%.

### Cited Findings
- **HyDE** — Gao, Ma, Lin, Callan, "Precise Zero-Shot Dense Retrieval without Relevance Labels", ACL 2023, arXiv 2212.10496.
  - Method: an LLM writes a hypothetical answer document, the document is embedded, and nearest neighbours are retrieved.
  - TREC DL19: nDCG@10 61.3 (vs supervised Contriever-ft 62.1); Recall@1k 88.0 vs 83.6. DL20: nDCG@10 57.9 vs 63.2.
  - — [arXiv](https://arxiv.org/pdf/2212.10496); [numbers via review](https://liner.com/review/precise-zeroshot-dense-retrieval-without-relevance-labels)
- **Query2doc** — Liang Wang, Nan Yang, Furu Wei, EMNLP 2023, arXiv 2303.07678. Few-shot LLM pseudo-document generation concatenated to the query. It boosts BM25 by 3%–15% on MS-MARCO/TREC DL and "benefits" dense retrievers in- and out-of-domain; the dense gains are much smaller than the BM25 ones. — [arXiv](https://arxiv.org/abs/2303.07678)
- **DAR (Diffusion Augmented Retrieval)** — Long, Liang, Aragon Camarasa, McCreadie, Henderson. "Diffusion Augmented Retrieval: A Training-Free Approach to Interactive Text-to-Image Retrieval", SIGIR 2025, arXiv 2501.15379. — [arXiv html](https://arxiv.org/html/2501.15379v2)
  - Pipeline: an MLLM (BLIP-3) rewrites the dialogue into (a) a text query and (b) diffusion prompts. Prompt template: "[Adjective] [Primary Subject] in [Setting], [Key Details]. Style: photorealistic."
  - Generation: Stable Diffusion 3 makes **3 images per turn**.
  - Fusion: query = α·text_emb + β·Σ image_embs, with α+β = 1. Weights are **0.7/0.3 text/image for turns 1–2** and 0.5/0.5 from turn 3. Ranking is by cosine.
  - Encoder: **BLIP** by default; also CLIP, BEiT-3.
  - Data: VisDial val plus ChatIR-built sets, each with 2,064 dialogues (same as ours).
  - Results (Hits@10):
    - DAR zero-shot vs BLIP zero-shot on FLAN_BLIP2 after 10 turns: **+7.61**.
    - vs fine-tuned ChatIR: +4.22.
    - On VisDial, DAR_zs is 3.01 below ChatIR, while DAR on top of ChatIR is +2.42.
    - Up to +9.4 on the other sets.
    - CLIP +5.31; BEiT-3 +6.28.
  - Number of images: **1 image already gives +6.43; 3 images +7.61; saturates after 3**.
  - SD v2.1 gives +6.37 vs SD3 +7.61, so an older/smaller generator loses little.
  - Cost: about 5 s per 3-image set on an RTX 4090; reformulation about 0.5 s.
  - Exact turn-0 numbers appear only in a figure.
- **GenIR** — Diji Yang, Minghao Liu, Chung-Hsiang Lo, Yi Zhang, James Davis. "GenIR: Generative Visual Feedback for Mental Image Retrieval", arXiv 2506.06220 (Oct 2025; a NeurIPS 2025 proceedings PDF also appears in search). — [arXiv html](https://arxiv.org/html/2506.06220v2); [NeurIPS pdf](https://papers.neurips.cc/paper_files/paper/2025/file/c87da7d6ba0fb37236df181db9c2b8ff-Paper-Conference.pdf)
  - Setup: generated images from the text query (Infinity, Lumina-2, SD3.5, FLUX.1, HiDream-I1-Fast 4-bit), then image-to-image retrieval with BLIP-2 256-d features and cosine. Corpus: COCO 50K.
  - Turn 0 on COCO (Hits@10):
    - synthetic-image query: **89.71%**
    - the same GenIR text query: 74.47%
    - ChatIR text query: 60.56%
  - Turn 10: 98.01 / 92.33 / 73.64.
  - Caveat: GenIR's queries come from a simulated user (Gemma3 VLM that sees the target), so the absolute numbers are not comparable to VisDial human captions. The *relative* text-to-image-query jump (+15 points on the same text) is the relevant signal.
  - Complementarity: **visual feedback uniquely succeeds in 22.3% of cases where verbal fails, and an oracle selector between the two reaches 93.40% at turn 0**. This is the best published evidence that a generated-image variant raises a best-of-N ceiling.
  - Generator choice matters less than using images at all; Infinity and Lumina were best.
  - Failure modes: hallucinated content, detail misalignment.
  - Cost: about 16 s per round with Infinity; about 20 s per 1024² image. The paper's 8x vs 3x relative-cost figures conflict internally.
- **ADaFuSE** (arXiv 2603.21886, 2026) notes that diffusion outputs are stochastic, so their agreement with intent varies across samples. It replaces DAR's static addition with adaptive text/image fusion. — [alphaXiv](https://alphaxiv.org/abs/2603.21886v1)

### Inferences
- **Direct applicability: high.** Same corpus, same protocol, same encoder family. The plan:
  - Generate 1–3 images per caption.
  - Encode them with BLIP's *image* encoder.
  - Use (a) each image as a separate variant for best-of-N, (b) mean image embedding, (c) DAR fusion 0.7·text + 0.3·img (turn-0 weights).
  - Expected: ≥ +5 points single-query; a larger oracle gain because of complementarity (GenIR's 22% rescue rate).
- Laptop feasibility (my estimate, not from a source): 2,064 captions × 1–3 images = 2–6K images.
  - SD-Turbo / SDXL-Turbo (1–4 steps, 512²) on an M4 16GB via diffusers+MPS should take a few seconds per image, so roughly 2–6 hours total.
  - Colab T4 is comparable or faster.
  - DAR's ablation (SD2.1 only 1.2 points below SD3; 1 image gives 85% of the 3-image gain) suggests a small fast model with **1 image per caption** is the best cost/benefit first test.
- HyDE/Query2doc in text form maps to "write a longer COCO-style description". Given BLIP's short effective text length (Section 3), long pseudo-docs probably hurt. A *short* hypothetical caption is the right analogue, and that is really just caption-style rewriting.

### Gaps
- No exact DAR turn-0 numbers on VisDial in text form (figure only).
- No published laptop (Apple Silicon) timings for these pipelines.

---

## 3. Text-to-image specifics: caption-style rewriting, prompt ensembling, length, negation

### Takeaway
BLIP/CLIP text encoders prefer short, affirmative, COCO-caption-style text. Rewrites should be caption-format and short (one sentence, under about 20 words), and negated content should be **dropped** rather than written as "no X". Prompt-template ensembling ("a photo of …") is a cheap embedding-averaging trick with known small gains in classification.

### Cited Findings
- **PlugIR** — Saehyung Lee et al., "Interactive Text-to-Image Retrieval with Large Language Models: A Plug-and-Play Approach", ACL 2024 (Long), pp. 791–809, arXiv 2406.03411. — [ACL Anthology](https://aclanthology.org/2024.acl-long.46/); [arXiv](https://arxiv.org/html/2406.03411v2)
  - Method: the LLM reformulates the dialogue into a **caption-style** query for off-the-shelf retrievers.
  - The authors report caption style is effective across all retrievers they tested. They also caveat that LVLM-based retrievers might prefer dialogue form.
  - Code: github.com/Saehyung-Lee/PlugIR.
- **Effective text length.** CLIP-style input is capped at 77 tokens, but the empirical *effective* length is **under 20 tokens**. A SIGIR 2025 paper ("Assessing Effective Token Length of Multimodal Models for Text-to-Image Retrieval") finds effective length is consistently below the input limit for all models tested. Long-CLIP (248 tokens), TULIP and FineLIP exist as architectural fixes. — [Long-CLIP overview](https://www.emergentmind.com/topics/fix-clip); [SIGIR'25 paper listing](https://chatpaper.com/pt/paper/169745) (full text could not be fetched; I did not confirm whether BLIP was among the models tested)
- **GRAPE** (arXiv 2509.23370): LLM query rewriting for CLIP retrieval trained with ranking signals (GRPO). It gains on length-shifted queries, and simply forcing shorter LLM outputs does much worse than ranking-supervised rewriting. Shortening alone is not enough; *which* content is kept matters. — [GRAPE](https://arxiv.org/pdf/2509.23370)
- **Negation** — Alhamoud et al., "Vision-Language Models Do Not Understand Negation", CVPR 2025, arXiv 2501.09425 (NegBench). — [arXiv](https://arxiv.org/pdf/2501.09425); [CVPR page](https://cvpr.thecvf.com/virtual/2025/poster/34106)
  - Benchmark: 79K examples, 18 tasks.
  - CLIP-style models perform near chance on negation MCQ, and on COCO retrieval with negated queries Recall@5 drops by 6.8–7.7 points.
  - Scaling (ViT-B to H) and newer models (SigLIP, AIMV2) do not fix it. Fine-tuning on synthetic negated captions gives +10% recall on negated queries.
  - Cause: affirmative-only caption pretraining data.
- **CLIP prompt engineering/ensembling** — Radford et al., "Learning Transferable Visual Models From Natural Language Supervision", ICML 2021, arXiv 2103.00020. Using "A photo of a {label}." improved ImageNet zero-shot by about 1.3 points, and ensembling 80 templates in embedding space added about 3.5 more (about 5 points total with engineering). (Not re-verified this session.) — [arXiv](https://arxiv.org/abs/2103.00020)

### Inferences
- VisDial captions are already COCO-like, so a "COCO-style rewrite" alone may add little. The bigger levers here:
  - (a) **Strip negations and hedges.** VisDial follow-ups contain many "no people", "can't see…" phrases. Drop them, or use them only as a down-weighting penalty.
  - (b) **Cap variants at about 10–20 words.**
  - (c) Template ensembling ("a photo of {caption}", "a picture of …", "an image showing …") averaged in embedding space, or used as extra best-of-N members. It costs zero LLM calls; expect small gains.
- Practical check: compute per-variant BLIP text-token length and correlate with per-query success. If long paraphrases underperform, enforce a length limit in the prompt.
- Negation handling for scoring (my design, not from a paper): score = sim(img, affirmative query) − λ·sim(img, "a photo of X") for each negated object X, with a small λ (e.g., 0.1–0.3), tuned on a held-out split.

### Gaps
- No BLIP-ITM-specific measurement of effective token length found (SIGIR'25 full text not accessed).
- No study found isolating caption-style vs paraphrase gains on VisDial turn-0 captions specifically.

---

## 4. Decomposition into objects/attributes/relations and score combination

### Takeaway
Training-free compositional methods decompose the *text* (subject / relation / object) and often the *image* (detected regions). These are image-text *matching* rerankers, not first-stage retrievers. For our purpose, the cheapest testable version is LLM decomposition into 2–4 single-focus sub-queries. Use each sub-query as a best-of-N variant (raises the oracle), and combine them by product/sum of similarities as a "soft AND" reranker over the top-K from the full caption.

### Cited Findings
- **ComCLIP** (NAACL 2024, arXiv 2211.13854): training-free compositional matching. It splits the image into subject, object and action sub-images and matches them to the corresponding text components on top of frozen CLIP. — [ACL Anthology](https://preview.aclanthology.org/setup/2024.naacl-long.370); [arXiv](https://export.arxiv.org/abs/2211.13854)
- **GCLIP / "Compositional Image-Text Matching and Retrieval by Grounding Entities"** (arXiv 2505.02278): decomposes captions into subject–relation–object phrases and grounds noun phrases with an object detector. Sub-image CLIP embeddings are fused into the global embedding with weights based on phrase similarity. Training-free. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2505.02278)
- DMQR-RAG's strategy set (general expansion, simplification/keyword, refocus, etc.) supports using decomposition-like strategies as *members* of a diverse multi-query pool. — [DMQR-RAG](https://arxiv.org/html/2411.13154v1)

### Inferences
- Sub-queries such as "a red double-decker bus" or "a man holding an umbrella" are short and single-focus, which fits BLIP's effective length. They retrieve *different* neighbourhoods, which is the property that raises the oracle. Alone they will be weak, because many COCO images contain a bus.
- Combining options to test, all on top of the top-200 from the full caption:
  - (a) min over sub-query sims (strict AND);
  - (b) mean of sims (product-of-experts in log space approximates this with normalized scores);
  - (c) full-caption sim + γ·mean(sub sims).
- Region-level methods (ComCLIP/GCLIP) need a detector and per-image crops (50K images × several crops). That is feasible offline on Colab but heavier. Lower priority.

### Gaps
- No paper found that reports first-stage *retrieval* (not matching) gains from LLM text decomposition plus score fusion on COCO 5K/50K.

---

## 5. What makes a variant "rescue" a failed retrieval; concrete prompt designs

### Takeaway
Direct evidence is thin. The best evidence is GenIR: visual queries rescue 22.3% of verbal failures. It suggests rescues come from a **different modality or representation**, not from re-wording. DMQR-RAG/RaFe show noisy or drifting rewrites hurt. Hypotheses to test: rescues come from (a) removing distractor/noise words, (b) foregrounding a salient but secondary object, (c) adding concrete visual words (colour, count, scene type), (d) image generation.

### Cited Findings
- GenIR: visual feedback uniquely succeeds in 22.3% of verbal failures; hybrid oracle 93.40% vs text-only well below. Generated-image failures come from hallucinated content and detail misalignment. — [GenIR](https://arxiv.org/html/2506.06220v2)
- RAG-Fusion: rewrites that drift from the original query hurt. — [RAG-Fusion](https://arxiv.org/abs/2402.03367v1)
- DMQR-RAG: different information-level strategies (adding information vs removing noise vs refocusing) are complementary, and adaptive selection of strategy per query beats using all of them. — [DMQR-RAG](https://arxiv.org/abs/2411.13154v1)

### Inferences — analysis to run on our existing data
- For the ~6.3 points of rescued queries (original fails, a paraphrase succeeds), compute:
  - length difference;
  - words added/removed (especially nouns and colour/count adjectives);
  - whether the rescuing variant drops negations;
  - BLIP-space cosine to the original.
- Compare against non-rescuing variants. This gives a cheap, defensible "what rescues" table.
- Also check the target's rank under the original for rescued queries. If most are at rank 11–30, small perturbations suffice. If they are deep (>100), only refocus or image-gen variants will help.

### Concrete prompt designs (for Qwen3-4B/8B via Ollama; my synthesis based on DAR's template, PlugIR's caption style, and DMQR-style strategies)
Ask for JSON output, use `/no_think` for Qwen3, and use temperature 0.7–1.0 for the diverse sets.

1. **Refocus (change main subject)**
   "Here is a description of a photo: {caption}. List the 2–3 most visually prominent things in the photo. For each, write one short COCO-style caption (under 15 words) in which that thing is the main subject and the rest is background context. Do not add objects that are not mentioned."
2. **Decompose (single-focus sub-queries)**
   "Split this photo description into 2–4 independent short phrases, each describing one object with its attributes, or one relation between two objects (e.g., 'a brown dog', 'a dog lying on a couch'). Under 8 words each. Only use information in the description: {caption}"
3. **Detail change / concretize (visual words)**
   "Rewrite as a single COCO-style caption (under 15 words) that keeps the main subject but adds the most likely concrete visual details: colours, number of objects, indoor/outdoor setting, and time of day. Make each of 3 versions guess differently."
   This deliberately creates hypothesis diversity, HyDE-style.
4. **Simplify / denoise**
   "Rewrite as the shortest possible caption (5–10 words) keeping only what you could see in the photo. Remove opinions, uncertainty, and anything stated as absent ('no', 'not', 'without')."
5. **Diffusion prompt (DAR template)**
   "[Adjective] [Primary Subject] in [Setting], [Key Details]. Style: photorealistic." Then generate 1–3 images, BLIP image-encode them, and use them as variants or fuse 0.7·text + 0.3·image.
6. **Selection step (GQE-style)**
   Generate about 12–15 variants across strategies 1–4. Greedily pick 5 that maximize the minimum pairwise BLIP-text cosine distance, with all kept within cosine ≥ τ of the original to prevent drift.

### Recommended test order (cost → expected payoff)
1. **Free** (no LLM): template ensembling; negation stripping; length cap on existing paraphrases; RRF / mean-embedding fusion of existing 6 variants (report realizable vs oracle).
2. **Cheap** (Qwen3-4B, about 1 call/caption): refocus + decompose + simplify prompts. Measure oracle@N, top-10 overlap, BLIP-space diversity, and rescue rate by strategy.
3. **Moderate** (Colab or M4, hours): 1 generated image per caption with SD-Turbo/SDXL-Turbo/SD2.1. Image-to-image and DAR-style fusion as extra variants. The literature says this is the most likely route to a large ceiling jump (GenIR complementarity; DAR +6.4 with 1 image).
4. **Heavy**: region-grounded compositional reranking (ComCLIP/GCLIP), negation-fine-tuned CLIP (NegBench).

### Gaps
- No published analysis of linguistic features of "rescuing" variants for text-to-image retrieval. This would be a novel contribution for the project.
- The prompts above are not validated by a paper (except DAR's template); they are designs to test.
