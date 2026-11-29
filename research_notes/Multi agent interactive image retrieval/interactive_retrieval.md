# Chat-based / Interactive Text-to-Image Retrieval: ChatIR, PlugIR and 2024–2026 follow-ups

Context for the reader: our setup is live PlugIR with Qwen3-4B as questioner and rewriter, BLIP-2 flan-t5-xl as answerer, and BLIP blip-itm-large-coco as retriever over 50K images (VisDial protocol). The retriever must stay BLIP.

Metric conventions used below:
- **Hits@10** is cumulative: the target counts as found once it appears in the top 10 at any round so far.
- **Recall@10** is measured per round.
- **BRI** (PlugIR's Best log Rank Integral) is lower-is-better.

Absolute numbers differ a lot across papers because the corpus, retriever, answerer, and dialogue source all vary. Cross-paper comparisons are therefore only indicative.

## Q1. What follow-ups to ChatIR/PlugIR exist (2024–2026), what do they change, and how much do they gain over PlugIR at round 10?

### Takeaway
Only small gains over PlugIR at round 10 are reported, and none of them is cleanly comparable. On VisDial, PlugIR already reaches about 91.5 Hits@10 at round 10, so the ceiling is close and most follow-ups gain in the early rounds (2–6). The main follow-ups do one of the following:
- Swap or train the retriever or encoder (diffusion-augmented DAR and DMCL, which use BEiT-3 or BLIP plus generated images).
- Make question selection explicit and grounded in information gain or uncertainty (A2R, UMIVR).
- Add a VLM re-ranker on top of PlugIR-style queries (CoTRR).
- Make dialogue encoding cheaper (MAQIU).

### Cited Findings

**ChatIR, NeurIPS 2023** (Levy, Ben-Ari, Darshan, Lischinski)
- Retriever and corpus:
  - BLIP image and text encoders, fine-tuned on VisDial dialogues with contrastive learning and the image encoder frozen. Captions were randomly masked during training, which added +2–3%. — [ChatIR (ar5iv)](https://ar5iv.labs.arxiv.org/html/2305.20062); venue per [NeurIPS proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/c1b3d1e2cf53bb28cabd801bd58b3521-Paper-Conference.pdf)
  - The corpus is 50K COCO images for VisDial (30K for Flickr30K, 5K for COCO). — [ChatIR](https://ar5iv.labs.arxiv.org/html/2305.20062)
- Hits@10 by round:
  - About 63.6% at round 0 (text-to-image only).
  - About 73.5% at round 2 with the ChatGPT questioner.
  - About 78.3% at round 5.
  - About 81.3% at round 10.
  - Source: [ChatIR](https://ar5iv.labs.arxiv.org/html/2305.20062)
- Questioners compared:
  - FLAN-T5-XXL, FLAN-Alpaca-XL/XXL, ChatGPT, ChatGPT "unanswered" (10 questions generated from the caption only), human VisDial questions, and the RL baselines RL17/RL19.
  - FLAN models beat human questions in early rounds but fall behind later.
  - ChatGPT with full history is about 2% above human questions. ChatGPT "unanswered" is within about 0.5% of human questions.
  - Source: [ChatIR](https://ar5iv.labs.arxiv.org/html/2305.20062)

**PlugIR, ACL 2024 (Long, Oral)** (Saehyung Lee, Sangwon Yu, Junsung Park, Jihun Yi, Sungroh Yoon; arXiv 2406.03411) — [arXiv](https://arxiv.org/abs/2406.03411); [ACL Anthology](https://aclanthology.org/2024.acl-long.46/)
- Components:
  1. **Context reformulation (CR):** an LLM rewrites the caption plus dialogue into one caption-style query, so an off-the-shelf retriever can be used without fine-tuning.
  2. **Retrieval-context extraction (RCE):** take the top-n candidates (n = 500 for VisDial, 200 for COCO, 300 for Flickr30k) and run K-means with m = 10 clusters. The lowest-entropy image in each cluster is captioned and shown to the questioner.
  3. **Filtering (F):** the LLM tries to answer each candidate question from the context alone. Among the questions it marks "uncertain", it keeps the one with the lowest KL divergence between similarity distributions.
  - Source: [PlugIR v2 HTML](https://arxiv.org/html/2406.03411v2)
- LLM: gpt-3.5-turbo-0613, at temperature 0.7 for questions and 0.0 for reformulation and filtering. The paper reports no open-source or smaller LLM results. — [PlugIR](https://arxiv.org/html/2406.03411v2)
- Retriever: BLIP by default. BLIP-2 and Amazon Titan Multimodal were also tested. The answerer is BLIP-2. — [PlugIR](https://arxiv.org/html/2406.03411v2)
- VisDial results, round 0 to round 10 (Appendix D):

  | Method | Recall@10 | Hits@10 |
  |---|---|---|
  | FT (ChatIR-like fine-tuned) | 71.5 → 79.5 | 71.5 → 86.4 |
  | PlugIR | 71.1 → 74.3 | 71.1 → 91.5 |

  PlugIR's Recall@10 is lower than FT's, but its Hits@10 is higher, because its retrieved sets are more diverse across rounds. — [PlugIR](https://arxiv.org/html/2406.03411v2)
- BRI (Table 1, lower is better):

  | Method | VisDial | COCO | Flickr30k |
  |---|---|---|---|
  | ZS | 1.0006 | 0.3576 | 0.5812 |
  | FT | 1.0106 | 0.3531 | 0.5793 |
  | PlugIR | 0.7674 | 0.2396 | 0.3733 |

  The column labels are my reading of a partially garbled table. — [PlugIR](https://arxiv.org/html/2406.03411v2)
- BRI ablation on VisDial: ZS 1.0006 → +CR 0.8907 → +RCE 0.7829 → +F 0.7674. The largest gains come from reformulation and candidate-aware question generation. Filtering adds a little. — [PlugIR](https://arxiv.org/html/2406.03411v2)
- Cluster count (BRI, CR+RCE): m = 5 gives 0.8742, m = 10 gives 0.8456, m = 15 gives 0.8280, m = 20 gives 0.8246. — [PlugIR](https://arxiv.org/html/2406.03411v2)
- BRI by retriever:

  | Method | BLIP | BLIP-2 | ATM |
  |---|---|---|---|
  | ZS | 1.0006 | 0.8520 | 1.1329 |
  | PlugIR | 0.7674 | 0.6647 | 0.8236 |

  Source: [PlugIR](https://arxiv.org/html/2406.03411v2)
- Perturbation table, final round on clean inputs: Hits@10 is 84.98 (ZS), 87.98 (FT), and 91.81 (PlugIR). — [PlugIR](https://arxiv.org/html/2406.03411v2)
- Human alignment (30 testers): BRI correlates 0.88 with human judgments. Hits@10 correlates 0.51 (Spearman) and 0.60 (Pearson). — [PlugIR](https://arxiv.org/html/2406.03411v2)

**DAR, "Diffusion Augmented Retrieval: A Training-Free Approach to Interactive T2I Retrieval", SIGIR 2025** (Long, Liang, Aragon-Camarasa, McCreadie, Henderson; arXiv 2501.15379)
- Method:
  - An LLM reformulates the dialogue into a query and also writes K = 3 diffusion prompts per turn.
  - Stable Diffusion 3 generates one image per prompt.
  - Text and generated-image embeddings are fused with weights 0.7/0.3 for turns 1–2 and 0.5/0.5 from turn 3.
  - The LLM is BLIP-3 (xGen-MM), size not stated. The encoder is BLIP by default; CLIP and BEiT-3 were also tested.
  - Source: [DAR v2](https://arxiv.org/html/2501.15379v2)
- Results:
  - DAR_chatir beats ChatIR by 2.42% Hits@10 on VisDial.
  - On ChatGPT_BLIP2, HUMAN_BLIP2, and Flan-Alpaca-XXL_BLIP2, DAR_chatir beats ChatIR by up to 9.4%.
  - On Flan-Alpaca-XXL_BLIP2 at turn 10, zero-shot DAR beats ChatIR by 4.22%.
  - The text reports no PlugIR comparison.
  - Source: [DAR v2](https://arxiv.org/html/2501.15379v2)

**DMCL, "Eliminating Hallucination in Diffusion-Augmented Interactive T2I Retrieval", SIGIR 2026** (arXiv 2601.20391, Jan 2026)
- Method: trains a BEiT-3 encoder with multi-view contrastive learning over text, diffusion-image, and fused views, plus a text–diffusion consistency loss. The reformulator is BLIP-3 and the generator is SD 3.5. — [DMCL](https://arxiv.org/html/2601.20391)
- Results:
  - On PlugIR_dataset, round 10: 91.38% Hits@10, +8.19 over a reproduced "PlugIR-CR" pipeline (BLIP-base fine-tuned on COCO) and +3.78 over ChatIR_DAR.
  - On VisDial: +7.37% over ChatIR_DAR at round 10.
  - Note that this reproduced PlugIR is weaker than PlugIR's own reported result.
  - Source: [DMCL](https://arxiv.org/html/2601.20391)
- A secondary summary gives VisDial cumulative Hits@10 of 75.3% (ChatIR_DAR) versus 82.7% (DMCL) after 10 turns. — [EmergentMind summary](https://www.emergentmind.com/topics/diffusion-augmented-interactive-text-to-image-retrieval-dai-tir) (secondary)

**UMIVR, "Quantifying and Narrowing the Unknown: Interactive Text-to-Video Retrieval via Uncertainty Minimization"** (Zhang et al., arXiv 2507.15504, July 2025, preprint)
- Method:
  - Computes a Text Ambiguity Score (semantic entropy over captions of the top-K results) and a Mapping Uncertainty Score (JS divergence of the top-k similarity distribution from one-hot).
  - These scores choose among three question types: open-ended, candidate-discriminating, or enrichment.
  - One 4-bit VideoLLaVA-7B does captioning, questioning, refinement, and answering.
  - Source: [UMIVR HTML](https://arxiv.org/html/2507.15504v2)
- VisDial text-to-image Hits@10 (Table 7):

  | Method | R0 | R2 | R4 | R6 | R8 | R10 |
  |---|---|---|---|---|---|---|
  | UMIVR | 73.2 | 87.0 | 89.1 | 90.4 | 91.3 | 91.8 |
  | PlugIR | 71.1 | 83.1 | 87.6 | 89.4 | 90.7 | 91.5 |
  | ChatIR | 71.5 | 78.9 | 82.0 | 84.4 | 85.6 | 86.4 |

  So UMIVR is +0.3 over PlugIR at round 10 and +3.9 at round 2. — [UMIVR](https://arxiv.org/html/2507.15504v2)

**Ask-to-Retrieve (A2R), "VQA-Guided Information-Gain Question Selection for Interactive T2I Retrieval"** (ACM, DOI 10.1145/3805622.3810597; I could not access the full venue or year, likely 2026)
- Method: a "look-before-ask" framework. It generates candidate questions, answers them with VQA on the candidates, and selects the question with the highest information gain. Qwen3-VL-8B-Instruct handles both question generation and VQA. — [ACM DL](https://dl.acm.org/doi/10.1145/3805622.3810597) (search snippet only; the page returned 403)
- Fairness setup: for the PlugIR baseline, the authors captioned the search space with Qwen3-VL-8B to keep the VLM consistent. — [ACM DL](https://dl.acm.org/doi/10.1145/3805622.3810597) (snippet)
- Results:
  - On VisDial, +1.99 Hits@10 over PlugIR at round 2 and +2.09 at round 5.
  - Reaches at least 90% Hits@10 at round 4 (90.41%), where PlugIR needs round 6 (90.89%).
  - Also evaluated on COCO and Flickr30k.
  - Round-10 numbers were not visible to me.
  - Source: [ACM DL](https://dl.acm.org/doi/10.1145/3805622.3810597) (snippet)

**CoTRR, "Chain-of-Thought Re-ranking for Image Retrieval Tasks"** (arXiv 2509.14746, Sep 2025, preprint submitted to IEEE)
- Method: builds the text query from the dialogue the way PlugIR does, retrieves with OpenCLIP ViT-B/32 or ViT-L/14, then has an MLLM re-rank the top 20 listwise. The default MLLM is Gemini 2.5 Pro; ablations use Gemini 2.5 Flash, Qwen-VL-Max, and GPT-4o.
- Results: on VisDial, about +10.56% over ImageScope at round 1 and +6.83% at round 5. PlugIR numbers appear only in a figure.
- Source: [CoTRR](https://arxiv.org/html/2509.14746)

**MAQIU, "Memory-Augmented Query Intent Understanding for Efficient Chat-based Image Retrieval"** (Chen et al., arXiv 2605.17365, May 2026, preprint)
- Method: replaces dialogue concatenation and LLM reformulation with a lightweight memory module that tracks intent across rounds. It also uses previous rounds' retrieval results as visual guidance.
- Results: 86.4% fewer dialogue-encoding FLOPs than ChatIR. The abstract gives no accuracy numbers. The paper also proposes MHR@10, the mean of Hit@10 and Recall@10.
- Source: [arXiv abs](https://arxiv.org/abs/2605.17365); MHR@10 from [search snippet of the PDF](https://arxiv.org/pdf/2605.17365)

**Related precursors and adjacent work**
- **Keh, Chiu, Fried, "Asking More Informative Questions for Grounded Retrieval", Findings of NAACL 2024:**
  - Generates a pool of candidate questions and picks the one with the highest expected information gain over a belief distribution across images.
  - Adds a two-stage step that handles VQA presupposition errors.
  - Reports +14% accuracy over the prior state of the art and 48% more efficient games in human evaluation.
  - Source: [arXiv 2311.08584](https://arxiv.org/abs/2311.08584v1)
- **SherlockLLM, "Sherlock Your Queries: Learning to Ask the Right Questions for Dialogue-Based Retrieval"** (arXiv 2510.18659, Oct 2025, preprint):
  - The questioner is trained with RL to ask binary questions, with a reward based on expected information gain and the target's rank.
  - Results are qualitative only: close to binary-search optimal on structured tasks, and better than baselines on unstructured tasks.
  - Source: [arXiv](https://arxiv.org/abs/2510.18659)

### Inferences
- At round 10 on VisDial, PlugIR (91.5) is near saturation in its own protocol. Reported improvements are +0.3 (UMIVR) or are measured at earlier rounds (A2R). The real headroom is in **rounds 1–5 and in BRI**, not in Hits@10 at round 10.
- The "+8.19 over PlugIR" in DMCL compares against a re-implemented PlugIR with a different retriever. It does not mean PlugIR as published is beaten by 8 points.
- Among the changes compatible with our "keep BLIP" constraint, the ones that do not touch the retriever are:
  - Uncertainty- or IG-driven question-type selection (UMIVR, A2R).
  - VQA-based look-ahead on candidates (A2R).
  - Memory or intent tracking (MAQIU).
  - Optionally an MLLM re-ranker (CoTRR), though that arguably changes the ranking model.
- DAR and DMCL change or augment the encoder with generated images. DAR keeps BLIP as the encoder but adds generated-image embeddings, which may or may not count as "keeping BLIP".

### Gaps
- I could not get A2R's round-10 numbers, BRI, or exact venue (the ACM page returned 403).
- DAR's and DMCL's per-round absolute values are only in figures.
- Search snippets attribute a "56.64% Hits@10" figure to DAR. I could not verify which setting it refers to, so I left it out.
- I did not find a PlugIR follow-up by the same authors.
- I could not verify a Semantic Scholar "cited by" list. The coverage of 2025–2026 citing works here is from web search and is probably incomplete. For example, a snippet mentioned "RAVEL", a questioner trained with rank feedback on Interactive-PEDES, and LLaVA-ReID (2025, person re-identification), but I could not verify either from a primary source.

## Q2. How do papers handle question redundancy, user-simulator (answerer) quality, and query drift or reformulation hallucination?

### Takeaway
- **Redundancy** is handled by:
  - Explicit filtering: PlugIR's "can the LLM answer this from context?" check plus KL-based selection.
  - Grounding questions in clustered top-k candidates.
  - Information-gain or uncertainty selection over candidate questions (A2R, Keh et al., UMIVR).
- **Answerer quality:** BLIP-2 answers are short (about 8 unique tokens versus about 25 for humans), and ChatIR treats BLIP-2 results as an underestimate of what humans would give. Newer work replaces BLIP-2 with 7–8B VLMs (VideoLLaVA-7B, Qwen3-VL-8B).
- **Hallucination and drift:** addressed mainly in diffusion-augmented work, where generated images contradict the dialogue about 40% of the time. Hallucination in the LLM reformulation step itself is rarely measured.

### Cited Findings
- **ChatIR on redundancy:** human and ChatGPT questioners average nearly 0 repeated questions per 10-round dialogue. Other questioners (FLAN, RL baselines) average 1.85–3.44 repeats out of 10, and repetition goes with weaker retrieval. — [ChatIR](https://ar5iv.labs.arxiv.org/html/2305.20062)
- **ChatIR on answerer quality:**
  - Human answers give better retrieval than BLIP-2. At round 5, ChatGPT questions with human answers reach about 81%, versus about 78.3% with BLIP-2 answers.
  - Human answers average 25.29 unique tokens versus 8.24 for BLIP-2.
  - The authors call the BLIP-2 results an underestimate. The paper text did not state which BLIP-2 variant was used.
  - Source: [ChatIR](https://ar5iv.labs.arxiv.org/html/2305.20062)
- **PlugIR redundancy filter:** the LLM answers each candidate question from the context alone (temperature 0). Only questions it marks "uncertain" are kept, and among those the one with the lowest KL divergence between similarity distributions wins. The filter improves BRI from 0.7829 to 0.7674. — [PlugIR](https://arxiv.org/html/2406.03411v2)
- **PlugIR grounding:** questions are grounded in captions of 10 cluster-representative candidates to avoid asking about attributes the target does not have. This step (RCE) gives the largest single BRI improvement after CR: 0.8907 → 0.7829. — [PlugIR](https://arxiv.org/html/2406.03411v2)
- **PlugIR robustness:** PlugIR also reports a perturbation-robustness test, where its final-round Hits@10 on clean inputs is 91.81 versus 87.98 for FT. — [PlugIR](https://arxiv.org/html/2406.03411v2)
- **Keh et al. on VQA answerers:** off-the-shelf VQA answerers make presupposition errors, such as answering a question about an object that is absent. Standard information-gain selection does not account for this. Their two-stage fix first filters out images irrelevant to the question, then updates beliefs. — [Keh et al.](https://arxiv.org/abs/2311.08584v1)
- **DMCL on generated images:** about 40% of diffusion-generated images contain inconsistencies with the ground-truth dialogue, as judged by Qwen3-VL and Gemma3 (the authors note these judges are error-prone).
  - DMCL tackles this at training time with multi-view alignment and a text–diffusion consistency loss.
  - It applies no hallucination control in the few-shot LLM reformulation step.
  - Source: [DMCL](https://arxiv.org/html/2601.20391)
- **UMIVR:** uses VideoLLaVA-7B as the simulated user (temperature 0.7, one-sentence answers) and prompts it not to speculate. Its limitations section says simulated answers may differ from real users. It does not measure redundancy. — [UMIVR](https://arxiv.org/html/2507.15504v2)
- **MAQIU:** argues that LLM-based query reconstruction from history is costly and can give inconsistent intent representations across rounds (drift). It proposes a memory module with recall to preserve long-term intent instead. — [MAQIU](https://arxiv.org/abs/2605.17365)
- **A2R:** uses Qwen3-VL-8B-Instruct as the VQA answerer for its look-ahead (it answers candidate questions on candidate images). — [ACM DL](https://dl.acm.org/doi/10.1145/3805622.3810597) (snippet)
- **FISD (2026, multi-turn composed image retrieval):** reportedly uses an agent-based evaluation with an MLLM/LLM user simulator, and finds that stronger simulator combinations lead to better performance. — I saw this only in a search-result summary and could not open the primary page.

### Inferences
- With BLIP-2 flan-t5-xl, which is smaller than the BLIP-2 used in ChatIR or PlugIR (they did not state the variant), answers are probably even terser. Our absolute numbers are likely to be somewhat lower than published ones for answerer reasons alone, independent of the questioner.
- PlugIR's "answerable from context → reject" filter is the cheapest documented anti-redundancy mechanism. Combining it with a BLIP-based uncertainty signal, such as the entropy or JS-divergence scores in UMIVR, should be feasible while keeping BLIP as the retriever.
- Reformulation hallucination, where the rewriter adds attributes that were never stated, is an under-studied failure mode in this literature. Logging the facts in the rewritten query that are absent from the dialogue would be a novel diagnostic.

### Gaps
- I found no paper that systematically compares BLIP-2 sizes (opt-2.7b, flan-t5-xl, flan-t5-xxl) as answerers in the ChatIR protocol.
- I found no paper that quantifies hallucination rates in the LLM text reformulation step of PlugIR-style pipelines.

## Q3. What evidence exists about small open LLMs (3–8B) versus GPT-3.5/4 as questioners?

### Takeaway
Direct evidence is thin.
- ChatIR shows that open FLAN-family questioners (Flan-T5-XXL at 11B, Flan-Alpaca-XL at 3B and XXL at 11B) do well early but fall behind ChatGPT in later rounds, mainly because they repeat questions.
- PlugIR used only gpt-3.5-turbo.
- Newer 2025–2026 work runs the whole loop on 7–8B open VLMs (VideoLLaVA-7B in UMIVR, Qwen3-VL-8B in A2R) and matches or beats PlugIR with GPT-3.5. That suggests 7–8B is enough when question selection is structured by uncertainty or information gain instead of left to free generation.

### Cited Findings
- **ChatIR questioner comparison:**
  - Few-shot FLAN-T5-XXL, FLAN-Alpaca-XL, FLAN-Alpaca-XXL, and ChatGPT were compared.
  - FLAN models beat human questions in early rounds but fall behind later. ChatGPT with full history is about 2% above human questions.
  - Non-ChatGPT methods repeat 1.85–3.44 of 10 questions; ChatGPT repeats nearly none.
  - Source: [ChatIR](https://ar5iv.labs.arxiv.org/html/2305.20062)
- **PlugIR:** the only questioner is gpt-3.5-turbo-0613. There are no open or small-LLM ablations. — [PlugIR](https://arxiv.org/html/2406.03411v2)
- **UMIVR:** a single 4-bit VideoLLaVA-7B (questioner, captioner, refiner, and answerer) reaches 91.8 Hits@10 at round 10 on VisDial, versus PlugIR's 91.5. Note that the retriever differs (LanguageBind CLIP ViT-L/14), and UMIVR's quantization ablation varies precision, not model size. — [UMIVR](https://arxiv.org/html/2507.15504v2)
- **A2R:** with Qwen3-VL-8B-Instruct as questioner and VQA model, it beats PlugIR by about 2 Hits@10 at rounds 2 and 5 on VisDial. Its PlugIR baseline also used Qwen3-VL-8B for captions; whether the PlugIR questioner was also swapped was not visible to me. — [ACM DL](https://dl.acm.org/doi/10.1145/3805622.3810597) (snippet)
- **CoTRR:** uses large proprietary MLLMs (Gemini 2.5 Pro by default, plus GPT-4o and Qwen-VL-Max) for re-ranking, not questioning. — [CoTRR](https://arxiv.org/html/2509.14746)
- **DAR and DMCL:** use BLIP-3 (xGen-MM, about 4B class; the size is not stated in the text) as the reformulator. — [DAR](https://arxiv.org/html/2501.15379v2); [DMCL](https://arxiv.org/html/2601.20391)

### Inferences
- For a 4B questioner like Qwen3-4B, the ChatIR evidence predicts that the main failure mode is **repetition and redundancy in later rounds**. PlugIR's filter, or an explicit information-gain or uncertainty selector over several sampled questions, is the documented remedy.
- The 7–8B VLM results (UMIVR, A2R) show that model scale is not the binding constraint once question choice is driven by retrieval-side signals. This is an inference across different setups, not a controlled comparison.

### Gaps
- I found no controlled study that swaps GPT-3.5/4 for a 3–8B open LLM inside the unchanged PlugIR pipeline with a BLIP retriever and reports Hits@10 or BRI.
- I found no results with a Qwen3-4B or Llama-3-8B text-only questioner in the VisDial/ChatIR protocol.

## Q4. Is there work that uses multiple agents or roles, or retriever feedback (top-k results or captions), to generate questions?

### Takeaway
Yes. Retriever feedback is now the dominant design:
- PlugIR (captioned top-k cluster representatives), A2R (VQA on candidates, "look before ask"), UMIVR (uncertainty computed from top-K captions and similarity distributions), MAQIU (previous retrieval results as visual guidance), and CoTRR (MLLM re-ranking of the top 20).
- Multiple roles are implicit in all of them: questioner, answerer or simulated user, reformulator, filter or selector, and sometimes re-ranker or judge.
- I found no paper that explicitly frames chat-based image retrieval as a "multi-agent" system with debating or collaborating LLM agents.

### Cited Findings
- **PlugIR:** retrieves top-n candidates, runs K-means (m = 10), and captions each cluster's lowest-entropy image for the questioner. More clusters help monotonically up to 20 (BRI 0.8742 → 0.8246). The roles are reformulator, questioner, and filter (all GPT-3.5) plus the BLIP-2 answerer. — [PlugIR](https://arxiv.org/html/2406.03411v2)
- **A2R:** "look-before-ask". The model inspects the candidates and answers candidate questions with VQA on them. Information gain then picks the question, turning question selection from black-box generation into a controllable decision. — [ACM DL](https://dl.acm.org/doi/10.1145/3805622.3810597) (snippet)
- **UMIVR:** a Text Ambiguity Score from semantic entropy over clustered top-K captions, and a Mapping Uncertainty Score from top-k similarity JS divergence, gate the question type (thresholds α = 0.5, β = 0.2). — [UMIVR](https://arxiv.org/html/2507.15504v2)
- **MAQIU:** uses earlier rounds' retrieval results as visual guidance in a memory-based intent model. — [MAQIU](https://arxiv.org/abs/2605.17365)
- **CoTRR:** an MLLM re-ranks the top 20 BLIP/CLIP candidates using query deconstruction, per-image evaluation, and listwise ranking. — [CoTRR](https://arxiv.org/html/2509.14746)
- **Keh et al. (NAACL Findings 2024):** a guesser–responder setup with a belief distribution over images and information-gain question selection. — [Keh et al.](https://arxiv.org/abs/2311.08584v1)
- **SherlockLLM (2025 preprint):** an RL-trained questioner whose reward depends on the target's rank in retrieval, which is direct retriever feedback in training. — [SherlockLLM](https://arxiv.org/abs/2510.18659)
- **DMCL:** uses separate VLM judges (Qwen3-VL, Gemma3) to audit generated images, which is a judge role for evaluation only. — [DMCL](https://arxiv.org/html/2601.20391)

### Inferences
- A practical design that keeps BLIP as the retriever:
  1. Sample several questions from Qwen3-4B, conditioned on the top-k cluster captions.
  2. Score each question by expected information gain over the top-k set. The answerer (BLIP-2) or BLIP-ITM can answer each question for each candidate, A2R-style.
  3. Reject questions the context already answers (PlugIR filter).
  4. Optionally gate the question type with UMIVR-style entropy or JS uncertainty.
- This is the convergent recipe across A2R, UMIVR, PlugIR, and Keh et al.

### Gaps
- I did not find an explicit multi-agent debate or planner–critic framework for ChatIR-style retrieval in 2024–2026.
- A2R's full method details (number of sampled questions, how information gain is computed over candidates) could not be read because the ACM page returned 403.
