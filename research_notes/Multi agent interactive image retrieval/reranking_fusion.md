# LLM/VLM Reranking and Multi-Query Retrieval/Fusion for Image Retrieval (2023–2026)

Context: the plan is to run 5–6 diverse text queries through a fixed BLIP retriever, pool the top-10s, and have a small VLM (Qwen2.5-VL 3B/7B) look at the pooled candidates in batches of about 10 and decide which one (if any) matches the accumulated dialogue description. BLIP stays the retriever, so everything below is about layers on top of a fixed retriever.

Note on verification: items marked "(not re-fetched this session)" are well-known papers cited from prior knowledge. Their URLs are correct, but I did not re-check exact numbers in this session. Everything else was read from the primary paper page or a search summary during this session.

## Q1: How much do VLM rerankers gain on COCO/Flickr text-to-image, at which sizes, and when do they hurt?

### Takeaway
Zero-shot (untrained) MLLM rerankers usually lower accuracy on plain text-to-image retrieval with short, caption-style queries such as COCO. MM-Embed (ICLR 2025) measured -4.0 R@5 on COCO with LLaVA-Next-7B and -2.3 with 34B. Gains show up when the reranker is fine-tuned (LamRA: +3.7 COCO R@5 and +5.3 Flickr R@1), when queries are complex or compositional (CIRCO: +7 to +19 mAP@5), or with chain-of-thought or score-generation prompting on a 7B model (RetLLM, CoTRR, both preprints). For our setting, zero-shot reranking with a 3B model is the most likely to hurt.

### Cited Findings
- **MM-Embed** (Lin et al., NVIDIA; ICLR 2025). Zero-shot reranker: LLaVA-Next (Mistral-7B), pointwise, asked whether "the retrieved candidate satisfies the query" (True/False), scored by P(True), applied to the top-10 — [arXiv HTML](https://arxiv.org/html/2411.02571v2)
- MM-Embed Table 7 (M-BEIR dev, top-10 from a CLIP-SF retriever; retrieval → 7B rerank → 34B rerank): MSCOCO text→image R@5 72.0 → 68.0 → 69.7; VisualNews text→image 44.2 → 38.8 → 42.5; Fashion200K 17.8 → 14.7 → 15.6; MSCOCO image→text 91.0 → 87.3 → 89.0 — [arXiv HTML](https://arxiv.org/html/2411.02571v2)
- MM-Embed authors: "the reranking degrades accuracy in tasks 1-5 which involve single-modal queries (except for WebQA task 2)". They attribute this to zero-shot rerankers failing "to leverage task- or domain-specific knowledge" — [arXiv HTML](https://arxiv.org/html/2411.02571v2)
- On composed image retrieval (CIRCO), the same zero-shot reranker raises mAP@5 by about 7 to 19 points across retrievers. Examples: BLIP-FF 26.6 → 36.1; CLIP-SF 12.7 → 31.6; MM-Embed 32.3 → 39.9 — [arXiv HTML](https://arxiv.org/html/2411.02571v2)
- The reranker also hurts on fashion and CIRR in some settings. FashionIQ: 26.6 → 20.0 and 25.7 → 19.0. CIRR: 50.8 → 48.6 — [arXiv HTML](https://arxiv.org/html/2411.02571v2)
- Larger reranker models lose less: 34B beats 7B almost everywhere, but even 34B stays below the retriever on COCO text→image — [arXiv HTML](https://arxiv.org/html/2411.02571v2)
- **LamRA** (Liu et al.; CVPR 2025). Fine-tuned Qwen2-VL-7B (LoRA) used as both retriever (LamRA-Ret) and reranker (LamRA-Rank). The reranker is trained with a joint pointwise (P(YES)) and listwise (output the index of the best candidate) loss, and the final score is a weighted sum of the retrieval and rerank scores. M-BEIR COCO text→image R@5 goes from 81.5 to 85.2 with reranking. Zero-shot Flickr text→image R@1 goes from 82.8 to 88.1. It reranks the top-50 on M-BEIR and the top-10 on unseen datasets — [arXiv HTML](https://arxiv.org/html/2412.01720); [CVPR 2025 paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Liu_LamRA_Large_Multimodal_Model_as_Your_Advanced_Retrieval_Assistant_CVPR_2025_paper.pdf)
- LamRA tests a Qwen2-VL-2B variant for scaling, so a 2B LMM can be trained into a usable reranker — [arXiv HTML](https://arxiv.org/html/2412.01720)
- Downstream work reports that a LamRA reranker added to a generative retriever (DrIG) raises R@1 by +16.8 on Flickr30K and +14.3 on MSCOCO. This is a trained reranker, and I only saw a search summary — [arXiv 2608.12987 (preprint)](https://arxiv.org/pdf/2608.12987)
- **RetLLM** (Su et al., 2026; arXiv preprint 2602.22278). Training-free. A CLIP ViT-L/14@336 retriever keeps the top-5, then Qwen2.5-VL-7B produces a similarity score for each query–candidate pair, with ties broken by entropy over a True/False prompt. Reported zero-shot R@1 is about 94.5 on Flickr30K and 70.4 on COCO, but the tables are inconsistent (the ablation table lists 81.8 for Flickr), so verify against the PDF before citing — [EmergentMind summary](https://www.emergentmind.com/topics/retllm)
- **CoTRR** (Chain-of-Thought Re-ranking; preprint, venue and year not confirmed). The MLLM breaks the query into components, scores each top-K candidate with a rationale, then does a final listwise ranking. It is evaluated on Flickr30K, MSCOCO, CIRR, CIRCO and VisDial (Chat-IR) and claims state-of-the-art results. I could not retrieve its numbers (HTTP 429) — [Moonlight review](https://www.themoonlight.io/review/chain-of-thought-re-ranking-for-image-retrieval-tasks)
- On why MLLMs underperform CLIP-family models on plain cross-modal tasks, MM-Embed notes that "fine-tuned MLLM-based retrievers underperform CLIP-based models in cross-modal retrieval tasks... involving single-modal queries" and reports a text-modality bias — [arXiv 2411.02571](https://arxiv.org/abs/2411.02571)

### Inferences
- Our setting differs from COCO captions in two ways that work in favor of reranking. The accumulated dialogue description is long and compositional, which is closer to CIRCO, where reranking helped. And BLIP's top-10 after a single query is often wrong. Our setting also differs in one way that works against it: a 3B model, zero-shot. The MM-Embed evidence says to expect losses unless the VLM score is used as a fused or tie-breaking signal rather than a hard override.
- Safer designs: (a) combine the VLM score with the BLIP score, as LamRA does with a weighted sum, instead of replacing the BLIP ranking; (b) only let the VLM promote a candidate when it is confident, using P(Yes) with a threshold calibrated on held-out dialogues; (c) prefer 7B over 3B where budget allows.
- A "none match" option is reasonable. MM-Embed's pointwise P(True) already gives an absolute score that can be thresholded. A listwise "pick one" prompt forces a choice and is more prone to false positives.

### Gaps
- I found no published zero-shot result for Qwen2.5-VL-3B as a text→image reranker on COCO or Flickr, and no study on dialogue-length (VisDial-style) descriptions with small VLMs other than CoTRR, whose numbers I could not retrieve.
- I could not confirm the RetLLM numbers from the PDF, and the source tables conflict.

## Q2: Which multi-query fusion methods work best (RRF, max, mean, learned, VLM-as-fuser), and how much do they gain over a single query?

### Takeaway
Multi-query retrieval reliably raises recall of the pooled set, which is what matters for a VLM picking stage. Gains in final top-1 or answer quality are inconsistent. RRF is a strong parameter-free default, but score-based fusion (CombSUM/CombMNZ) often matches or beats it when the lists come from one retriever with comparable scores, as with our single BLIP. A capable VLM used as a listwise fuser beat RRF and CombMNZ in video retrieval, but only with models of 8B parameters or more.

### Cited Findings
- **RAG-Fusion** (Rackauckas, Infineon; 2024 preprint, arXiv 2402.03367) generates several LLM query rewrites, retrieves for each, and fuses with RRF (score = Σ 1/(k + rank)). Evaluation was manual and qualitative. Latency averaged 34.62 s per query versus 19.52 s for plain RAG, about 1.77x — [alphaXiv overview](https://www.alphaxiv.org/overview/2402.03367)
- **RAG-Fusion production study** (arXiv preprint 2603.02153, March 2026): "Fusion consistently increased upstream recall across all configurations, but these gains did not reliably translate into improved downstream performance". In some configurations Hit@10 fell from 0.51 to 0.48 once reranking and truncation were applied. Benefits were concentrated in "recall-scarce queries where baseline retrieval initially failed". An aggregator reports a 20–30% latency increase — [arXiv HTML](https://arxiv.org/html/2603.02153v1)
- **DMQR-RAG** (Li et al.; arXiv preprint 2411.13154, Nov 2024). Four rewrite strategies at different information levels: general rewrite, keyword rewrite, pseudo-answer (HyDE-like), and core-content extraction. An adaptive selector chooses strategies per query. Multi-query rewriting "generally outperforms single-query rewriting" and DMQR-RAG beats vanilla RAG-Fusion. Combining all strategies tended to beat any single one — [arXiv HTML](https://arxiv.org/html/2411.13154v1)
- **Vote-in-Context (ViC)** (Eltahir et al.; arXiv 2511.01617, CVPR 2026 Findings/workshop proceedings). A zero-shot VLM receives several ranked lists, truncated to ⌈K/M⌉ each and interleaved round-robin with duplicates kept so that cross-list agreement is visible, and outputs a permutation. Video→one grid image per candidate. R@1 text→video on MSR-VTT: RRF 78.3, CombSUM 84.4, CombMNZ 85.3, ViC 87.1. On DiDeMo: RRF 72.8, CombSUM 80.4, CombMNZ 78.0, ViC 87.4. On ActivityNet, RRF (96.8) beat ViC (96.0) — [arXiv HTML](https://arxiv.org/html/2511.01617v1); [CVPRF 2026 paper](https://openaccess.thecvf.com/content/CVPR2026F/papers/Eltahir_Vote-in-Context_VLMs_as_Explainable_Zero-Shot_Rank_Fusers_CVPRF_2026_paper.pdf)
- ViC ablation: removing the duplicates (the consensus signal) dropped MSR-VTT R@1 from 87.1 to 84.2. Showing how many queries retrieved a candidate is itself a useful signal for the VLM — [arXiv HTML](https://arxiv.org/html/2511.01617v1)
- In ViC, RRF was the weakest classical fuser on 3 of 4 datasets. CombSUM and CombMNZ (score sums, and score sums times the number of lists containing the item) were stronger — [arXiv HTML](https://arxiv.org/html/2511.01617v1)
- **Generative query expansion background** (not re-fetched this session): HyDE (Gao et al., ACL 2023) has an LLM write a hypothetical document and retrieves with its embedding — [arXiv 2212.10496](https://arxiv.org/abs/2212.10496). Query2doc (Wang et al., EMNLP 2023) appends LLM-generated pseudo-documents to the query — [arXiv 2303.07678](https://arxiv.org/abs/2303.07678). RRF itself comes from Cormack, Clarke & Büttcher, SIGIR 2009 (outside the 2023–26 window, cited for the formula) — [paper](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
- **Image-domain multi-caption and expansion work:** query expansion plus LLM denoising for interactive image retrieval, which notes that redundant captions "could mislead the retrieval model" (arXiv 2404.18746, preprint) — [arXiv HTML](https://arxiv.org/html/2404.18746v1). WeiMoCIR / LDRE use several MLLM captions with weighted fusion for zero-shot composed image retrieval (arXiv 2409.04918) — [arXiv](https://arxiv.org/html/2409.04918v4). Diffusion-augmented zero-shot interactive text-to-image retrieval with LLM query refinement (arXiv 2501.15379, preprint) — [arXiv](https://arxiv.org/abs/2501.15379v1)
- **PlugIR** (Lee et al.; arXiv 2406.03411, 2024; ACL 2024) is the baseline for this project. It uses LLM context reformulation and question generation on VisDial, COCO and Flickr30k, with the BRI metric. On VisDial, PlugIR scored BRI 0.7674 versus 1.0006 for zero-shot and 1.0106 for fine-tuned (lower is better) — [arXiv HTML](https://arxiv.org/html/2406.03411v2)

### Inferences
- With a single BLIP retriever, all queries produce cosine scores on the same scale. So CombSUM/CombMNZ (or max-score per image plus a count of how many lists contain it) is a natural comparison to RRF, and the ViC numbers suggest it can be better. Try RRF (k=60), CombSUM, CombMNZ and max, and report recall@pool (did the target enter the pool at all?) separately from final rank.
- Diversity matters more than the number of queries. DMQR's strategy types map onto image queries roughly as: full summary, keyword/attribute list, "pseudo-caption" (HyDE-style COCO caption), and focus on the latest dialogue turn. Paraphrases of one query mostly re-find the same top-10, which the project's paraphrase experiment can check directly.
- Expect the biggest gains on hard dialogues where single-query BLIP rank is poor, mirroring the "recall-scarce" finding. For dialogues where the target is already at rank 1, fusion can only hurt or tie.
- When showing candidates to the VLM, include the per-candidate vote count (number of queries that retrieved it) and the BLIP rank, following ViC's duplicates ablation.

### Gaps
- I found no published head-to-head of RRF, max, mean and learned fusion for multi-query text→image retrieval on COCO or Flickr specifically. ViC is video-only.
- I did not retrieve DMQR-RAG's exact numeric gains.

## Q3: Can small VLMs (3–8B) reliably find a target among ~10 images given a long description? Pairwise vs grid vs one-at-a-time?

### Takeaway
The evidence is mixed. Multi-image models have strong position biases. Accuracy decays as distractors increase, roughly logarithmically, for both grids and interleaved images. ViC found 8B was the smallest model that produced consistent listwise permutations. Pointwise scoring matched or beat listwise in LamRA, where the reranker was trained. For a 3B model, pointwise P(Yes) per image, or small listwise windows with shuffling and debiasing, is the safer choice. A 10-image listwise prompt on 3B is risky.

### Cited Findings
- **LamRA Table 14** (trained Qwen2-VL-7B, R@1): pointwise ≥ listwise on every task. Text→image 33.2 vs 33.1; image→image 10.0 vs 8.5. Listwise is "limited by context length" — [arXiv HTML](https://arxiv.org/html/2412.01720)
- **ViC scale ablation:** with InternVL 3.5 from 8B to 38B, gains rise and then saturate. The 8B model "is the smallest that gives consistent permutations", and smaller models fail to do so — [arXiv HTML](https://arxiv.org/html/2511.01617v1)
- **ViC candidate-count effect** (InternVL3.5-38B, text→video R@1): K = 10 / 14 / 30 gives 73.8 / 74.0 / 71.3. Image→text: K = 10 / 20 / 30 gives 75.8 / 74.1 / 70.0. Qwen3-VL-30B-A3B image→text fell from 59.5 to 51.8 as K grew, while Gemma-3-27B stayed stable. About 10–14 candidates was the sweet spot even for large models — [arXiv HTML](https://arxiv.org/html/2511.01617v1)
- **Position bias in multi-image LVLMs** (Tian et al.; CVPR 2025, arXiv 2503.13792): open-source models do better on images placed later in the sequence and worse at the beginning or middle. Proprietary models favor the beginning and end. SoFA (training-free interpolation between causal and bidirectional inter-image attention) reduces the bias — [arXiv](https://arxiv.org/abs/2503.13792)
- **Visual Haystacks** (Wu et al.; ICLR 2025 per the HF blog): Gemini-1.5 and GPT-4o fall to about 50% accuracy at 50 images, and accuracy depends strongly on the position of the needle image (community blog summary) — [HF blog](https://huggingface.co/blog/davidchan/visual-haystacks)
- **MMNeedle** (NAACL 2025): GPT-4o exact accuracy on a 10-image haystack is 97.0% with no stitching, 26.9% with 4×4 stitched grids and 1.0% with 8×8. Packing images into grids severely hurts localization — [review summary](https://liner.com/review/multimodal-needle-in-haystack-benchmarking-longcontext-capability-multimodal-large-language); [arXiv 2406.11230](https://arxiv.org/html/2406.11230v2)
- **LOCOVQA:** VLM accuracy decays roughly logarithmically with distractor count, for both a single composite image and interleaved multi-image input. MileBench reports that open-source models fall further behind as the number of images grows — [search summary of arXiv 2406.16851](https://web3.arxiv.org/pdf/2406.16851); [MileBench arXiv 2404.18532](https://www.arxiv.org/pdf/2404.18532v2)
- **Grids for one-pass reranking:** SQUARE (arXiv 2509.26330, preprint) tiles the top candidates into one labeled grid image for an MLLM to compare jointly and reports faster and better rankings for zero-shot composed image retrieval. It does not isolate grid versus separate images — [arXiv HTML](https://arxiv.org/html/2509.26330v1)
- **Listwise position bias in text LLM rerankers:** shuffling-based fine-tuning still leaves bias, and performance drops when relevant items are not near the front (DebiasFirst, arXiv 2604.03642). CapCal (ACL 2026 short) estimates the bias with content-free placeholder items and subtracts it from logits, with no training — [arXiv 2604.03642](https://arxiv.org/pdf/2604.03642); [CapCal](https://arxiv.org/pdf/2604.10150)
- **Text-reranking prompt families** (background, not re-fetched this session): listwise sliding-window RankGPT (Sun et al., EMNLP 2023) — [arXiv 2304.09542](https://arxiv.org/abs/2304.09542); pairwise ranking prompting (PRP; Qin et al., NAACL 2024 Findings), designed partly to avoid listwise position sensitivity — [arXiv 2306.17563](https://arxiv.org/abs/2306.17563); setwise prompting (Zhuang et al., SIGIR 2024), which picks the best of a small set as an efficiency/effectiveness middle ground — [arXiv 2310.09497](https://arxiv.org/abs/2310.09497); "Lost in the Middle" (Liu et al., TACL 2024) — [arXiv 2307.03172](https://arxiv.org/abs/2307.03172)

### Inferences
- For a 3B or 7B model looking at 10 images, use separate interleaved images, not a stitched grid. MMNeedle shows a sharp drop with stitching. If a grid is used for speed, keep it small, such as 2×2 or 3×3, with large labels.
- Mitigate position bias by running each batch twice in different orders (for example, reversed) and accepting a pick only if it is stable. This also gives a free confidence signal. Alternatively, use pointwise P(Yes), which has no order effect at all.
- Setwise is a practical middle ground: groups of 3–5 images, pick the best or "none", then a tournament among winners. It lowers per-call image count, where small models are weakest.
- Measure the "none of these" false-positive rate directly. Run batches that deliberately exclude the target and count how often the VLM still picks one. This is the main risk for an accept/stop decision in interactive retrieval.

### Gaps
- I found no direct study comparing pointwise, pairwise, setwise and grid prompting with Qwen2.5-VL-3B or 7B on image retrieval candidates.
- I found no quantified position-bias magnitudes for Qwen2.5-VL specifically (the SoFA abstract gives none).
- I found no published "none-of-the-above" calibration study for VLM image rerankers.

## Q4: Costs and latency

### Takeaway
Pointwise VLM reranking costs one forward pass per candidate (K passes). Listwise reduces the number of calls but not the visual tokens, so with image candidates it is not consistently faster. Multi-query fusion adds about 20–80% end-to-end latency in RAG settings, and the extra BLIP queries are cheap next to the VLM calls.

### Cited Findings
- LamRA (8×A100, batch 32, top-5 rerank), per query for text→image: pointwise 0.041 s, listwise 0.057 s. Listwise "is not consistently faster, especially with image candidates, because each image adds hundreds of visual tokens" — [arXiv HTML](https://arxiv.org/html/2412.01720)
- RetLLM needs K MLLM calls per query, and "Inference remains costlier than single-pass embedding retrieval". Entropy tie-breaking adds another prompt — [EmergentMind](https://www.emergentmind.com/topics/retllm)
- ViC cost is about O(K × one VLM pass) per query. It was measured on one A100-80GB, is slower than RRF or CombSUM, and sits on a better accuracy–latency Pareto frontier — [arXiv HTML](https://arxiv.org/html/2511.01617v1)
- RAG-Fusion latency was 34.62 s vs 19.52 s per query (1.77x) — [alphaXiv](https://www.alphaxiv.org/overview/2402.03367). The production study reports a 20–30% latency increase (aggregator figure; verify in the paper) — [arXiv 2603.02153](https://arxiv.org/html/2603.02153v1)

### Inferences
- Rough budget for the plan: 6 queries × top-10 gives at most 60 candidates, typically 25–40 unique after dedupe. In batches of 10, that is 3–4 VLM calls per turn per ordering, or 25–40 calls for pointwise. Over 10 dialogue turns this is the dominant cost. Caching per-image visual tokens or embeddings across turns helps, because the pool overlaps heavily from turn to turn.
- Because the GCP GPU is unavailable (billing suspended), 3B on local hardware is the practical choice. Budget for the fact that ViC found under 8B unreliable for listwise permutations.

### Gaps
- I found no published latency figures for Qwen2.5-VL-3B or 7B multi-image prompts with 10 images on consumer or Apple-silicon hardware.
