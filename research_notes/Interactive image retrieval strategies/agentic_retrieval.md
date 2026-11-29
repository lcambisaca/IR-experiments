# Agentic and Result-Aware Interactive Image Retrieval (for AgentIR, CS5787)

Scope: methods where the system looks at the current retrieved results (top-k) to decide its next question, query rewrite or self-probe, so it reaches the target with fewer questions to the user. Project setup assumed: BLIP ITM (blip-itm-large-coco) over the 50K COCO pool, 2,064 VisDial val targets, metrics Recall@10 / Hits@10 / BRI, baselines ChatIR and PlugIR.

Source verification: items marked **[verified]** were read or fetched in this session. Items marked **[prior knowledge]** are standard references cited from memory with their canonical arXiv IDs. They were not re-fetched, so check the numbers before quoting them.

---

## 1. Result-aware question generation (candidate-set-aware, information-gain, 20-questions style)

### Takeaway
Result-aware questioning works, and PlugIR is the direct template for it. PlugIR feeds captions of clustered top-n candidates to an LLM questioner and filters questions by redundancy and by how much they shift the retrieval distribution. That lowers VisDial BRI from 1.0006 to 0.7674 and raises Hits@10 at round 10 from 86.4 to 91.5. Formal expected-information-gain (EIG) selection over candidate images is the main step beyond PlugIR. Use a VQA/VLM as a proxy for the user's answers, check presuppositions, and pick the question with the lowest expected posterior entropy. Recent work (Ask-to-Retrieve, 2026) applies exactly this to interactive text-to-image retrieval.

### Cited Findings
**PlugIR** (Lee, Yu, Park, Yi, Yoon, *Interactive Text-to-Image Retrieval with Large Language Models: A Plug-and-Play Approach*, ACL 2024 long, https://aclanthology.org/2024.acl-long.46/, arXiv 2406.03411, code https://github.com/Saehyung-Lee/PlugIR) **[verified]**:
- Retrieval-context extraction: take the top-n images most similar to the current reformulated query (n = 500 for VisDial, 200 for COCO, 300 for Flickr30k). Run K-means with m = 10 clusters. From each cluster, pick the image whose similarity distribution has the lowest entropy. Caption the picks with "an arbitrary image captioning model" and give the captions as text to the LLM questioner (CoT few-shot) — [arXiv 2406.03411v2](https://arxiv.org/html/2406.03411v2)
- Question filtering: an LLM tries to answer each candidate question from the dialogue alone and keeps only those it marks "uncertain" (non-redundant). Among those, it selects the question with the lowest KL divergence between the retrieval similarity distributions with and without the question — [arXiv 2406.03411v2](https://arxiv.org/html/2406.03411v2)
- The LLM is gpt-3.5-turbo-0613 (temperature 0.7 for questions, 0.0 for reformulation and filtering). The answerer is BLIP-2. Dialogues cover the 2,064 VisDial val images plus 2,000 sampled images each from COCO and Flickr30k. No cost figures are reported — [arXiv 2406.03411v2](https://arxiv.org/html/2406.03411v2)
- VisDial (App. D, Table 12), FT (ChatIR-style fine-tuned) vs PlugIR: Recall@10 at rounds 0/5/10 is 71.5/77.5/79.5 vs 71.1/76.8/74.3. Hits@10 is 71.5/83.3/86.4 vs 71.1/88.7/91.5. PlugIR's *Recall@10* drops at later rounds while Hits@10 rises — [arXiv 2406.03411v2](https://arxiv.org/html/2406.03411v2)
- BRI (lower is better), ZS/FT/PlugIR: VisDial 1.0006/1.0106/0.7674; COCO 0.3576/0.3531/0.2396; Flickr30k 0.5812/0.5793/0.3733 — [arXiv 2406.03411v2](https://arxiv.org/html/2406.03411v2)
- VisDial BRI ablation: ZS 1.0006 → +context reformulation (CR) 0.8907 → +retrieval-context extraction (RCE) 0.7829 → +filtering 0.7674. Result-aware context (RCE) is the largest single gain after reformulation — [arXiv 2406.03411v2](https://arxiv.org/html/2406.03411v2)
- Stated limitations: reformulation can drop dialogue content (hallucination), the filter can misjudge redundancy, and questions copy the few-shot format — [arXiv 2406.03411v2](https://arxiv.org/html/2406.03411v2)

**EIG / Bayesian question selection:**
- Keh, Chiu, Fried, *Asking More Informative Questions for Grounded Retrieval* (arXiv 2311.08584, 2023; the ACL Anthology hosts it as NAACL 2024 Findings, https://aclanthology.org/2024.findings-naacl.276.pdf). The method keeps a belief over candidate images, uses an off-the-shelf VQA model as the answer proxy, and minimizes expected conditional entropy. It allows open-ended questions, not only yes/no. Off-the-shelf VQA models often make presupposition errors, so a presupposition check first filters out irrelevant images and the beliefs are then updated. Reported results: +14% accuracy over prior SOTA and 48% more efficient games in human evaluation — [arXiv abs](https://arxiv.org/abs/2311.08584); [search summary](https://aclanthology.org/2024.findings-naacl.276.pdf)
- *Ask-to-Retrieve (A2R): VQA-Guided Information-Gain Question Selection for Interactive Text-to-Image Retrieval*, Xie, Yang, Ma, Zhou, Wang, Ahmat (ACM, 2026, DOI 10.1145/3805622.3810597). A question generator proposes N_q = 5 candidate questions per round, and an information-gain decision module (framed as Bayesian optimal experimental design) picks the one with the highest EIG. The full text was paywalled (HTTP 403), so no numbers — [ACM DL](https://dl.acm.org/doi/10.1145/3805622.3810597)
- *Interactive Classification by Asking Informative Questions* (arXiv 1911.03598) gives the formal basis. Information gain is the drop in entropy from observing an answer. The prior entropy is fixed, so selection reduces to choosing the lowest expected posterior entropy — [arXiv 1911.03598](https://arxiv.org/pdf/1911.03598)
- *IR Questioner* (Yanagi et al., ACM ICMR 2021) is a pre-LLM system. It computes object-level entropy across the top-ranked results and asks a yes/no question about the highest-entropy object, which is an early "split the candidate set" design — [ACM DL](https://dl.acm.org/doi/pdf/10.1145/3460426.3463577)
- Open-domain clarification question generation (EMNLP 2021) builds candidate questions from captioner outputs and scores them by EIG without QA training data — [ACL Anthology](https://aclanthology.org/2021.emnlp-main.44.pdf)

**Classic visual-dialog guessing games (RL questioners)** **[prior knowledge]**:
- *GuessWhat?!*, de Vries et al., CVPR 2017: a questioner asks yes/no questions to locate an object in an image — https://arxiv.org/abs/1611.08481
- *Learning Cooperative Visual Dialog Agents with Deep RL*, Das et al., ICCV 2017. Q-bot and A-bot are trained with RL on VisDial image guessing, with reward equal to the improvement in the target-image embedding prediction. It is the RL ancestor of ChatIR's questioner — https://arxiv.org/abs/1703.06585
- *Evaluating Visual Conversational Agents via Cooperative Human-AI Games* (GuessWhich), Chattopadhyay et al., HCOMP 2017. A human questioner guesses an image from a pool by talking to an AI answerer. The paper reports that RL fine-tuning gains seen in AI-AI evaluation did not carry over to human-AI play — https://arxiv.org/abs/1708.05122
- *Asking Clarifying Questions in Open-Domain Information-Seeking Conversations*, Aliannejadi et al., SIGIR 2019. This is the IR framing: select a clarifying question from a pool to maximize retrieval improvement — https://arxiv.org/abs/1907.06554

### Inferences
- For AgentIR, the cheapest strong upgrade over PlugIR is to replace its heuristic KL filter with explicit EIG over the current top-K BLIP candidates (say K = 20–50). For each candidate question q and image i, estimate p(answer | q, i) with a VQA model, or with BLIP ITM scoring of "caption + Q: A" pairs. Weight by the softmax of BLIP retrieval scores as the prior, then pick argmax EIG. The answer model can reuse the BLIP-2 answerer that ChatIR and PlugIR already use. This yields a principled "split the candidate set" question.
- PlugIR's Recall@10 drop at rounds 6–10 alongside rising Hits@10 suggests late-round questions or reformulations sometimes hurt the current ranking. An agent that checks whether a new query actually improved candidate agreement before committing it (Section 2) could fix this.
- Restricting candidate questions to yes/no or short-attribute forms makes p(answer) easy to estimate. Open-ended questions need the presupposition check from Keh et al.

### Gaps
- No numbers available for Ask-to-Retrieve (A2R) because of the paywall. Its relative gain over PlugIR on VisDial is unknown.
- PlugIR does not name its captioner, and it reports no compute or API cost.
- No source found that reports EIG question selection specifically with BLIP over the 50K COCO pool.

---

## 2. Agentic / self-reflective retrieval (check results, reformulate, verify)

### Takeaway
The best-documented training-free "inspect-and-rerank" pipeline for this exact benchmark is ImageScope (WWW 2025). It uses an LLM to synthesize search intents, a small VLM to verify propositions on the top-20, and a larger VLM for pairwise checks on the top-3. On VisDial chat-IR with CLIP-L/14 it reaches Hits@10 = 79.89 at round 10 vs 73.84 for PlugIR. Generic agentic-RAG patterns (ReAct, Self-RAG, CRAG) give the control loop: retrieve, grade, then rewrite or ask. Only the image-retrieval-specific papers have VisDial numbers.

### Cited Findings
**ImageScope** (Luo, Zhou, Xu, Xia, Xu, Chen, *ImageScope: Unifying Language-Guided Image Retrieval via Large Multimodal Model Collective Reasoning*, WWW 2025, arXiv 2503.10166, code https://github.com/pengfei-luo/ImageScope) **[verified]**:
- Three training-free stages. (1) An LLM with CoT synthesizes search intents at several granularities, and CLIP retrieves. (2) A verifier VLM checks predicate propositions on the top k = 20 and re-ranks by the count of satisfied propositions. (3) An evaluator VLM compares the reference with the top α = 3 and promotes a "Yes" — [arXiv 2503.10166](https://arxiv.org/html/2503.10166v1)
- Default models: CLIP-ViT-L/14 retriever, LLaVA-v1.6-7B captioner, LLaMA3-8B reasoner, PaliGemma-3B-mix-224 verifier, InternVL2-8B evaluator — [arXiv 2503.10166](https://arxiv.org/html/2503.10166v1)
- VisDial chat-IR Hits@10, round 1 → round 10:
  - CLIP-B/32: ImageScope 53.44 → 77.03; PlugIR 50.64 → 69.82; zero-shot CLIP 50.53 → 63.37.
  - CLIP-L/14: ImageScope reaches 79.89 at round 10; PlugIR 73.84; zero-shot 68.27.
  - Round-1 Hits@1 is slightly below PlugIR's (22.67 vs 22.75 with B/32; 26.74 vs 29.53 with L/14) — [arXiv 2503.10166](https://arxiv.org/html/2503.10166v1)
- Cost: A100-40G GPUs, about 0.85 s per query on VisDial and 1.1–1.7 s on other datasets. The stage-2 verifier takes over 50% of the time (about 69% on CIRR), and lowering k trades accuracy for speed — [arXiv 2503.10166](https://arxiv.org/html/2503.10166v1)

**Other 2025 interactive T2I-retrieval works** **[verified at abstract level]**:
- *GenIR: Generative Visual Feedback for Mental Image Retrieval*, Yang, Liu, Lo, Zhang, Davis (UCSC et al.), arXiv 2506.06220, **preprint**. A diffusion model renders the current query, and image-to-image retrieval uses BLIP-2. The simulated user is Gemma3 4B/12B, and the pool is MS COCO 50K val.
  - Hits@10 (Table A.2): ChatIR text 60.56% at round 0 → 73.64% at round 10; GenIR 89.71% → 98.01%.
  - It includes a "prediction feedback" baseline where the Gemma3 user views the top-1 retrieved image and describes discrepancies. That baseline and verbal feedback each reach about 92% Hits@10 on COCO.
  - Cost: about 20 s per 1024² image on an A6000 and about 200 GPU-hours total. 2 s/round for verbal feedback vs 16 s/round for GenIR; the paper's "8×" text conflicts with its own table's "3.0×" — [arXiv 2506.06220](https://arxiv.org/html/2506.06220)
- *Diffusion Augmented Retrieval (DAR)*, arXiv 2501.15379, **preprint**: training-free; an LLM adapts the dialogue and a diffusion model generates images to augment the query — [arXiv 2501.15379](https://arxiv.org/html/2501.15379v1)
- *DIR-TIR: Dialog-Iterative Refinement for Text-to-Image Retrieval*, Zhen and Zeng, arXiv 2511.14449, **preprint**. A plug-and-play dialog refiner plus an image refiner (T2I generation), evaluated on VisDial, COCO and Flickr30k. The PDF body could not be parsed, so there are no numbers — [arXiv 2511.14449](https://arxiv.org/pdf/2511.14449)

**Generic agentic-RAG control loops** **[prior knowledge]**:
- ReAct (Yao et al., ICLR 2023) interleaves reasoning traces and tool actions. It is the natural scaffold for "probe query → observe top-k → decide" — https://arxiv.org/abs/2210.03629
- Self-RAG (Asai et al., ICLR 2024) trains an LM to emit reflection tokens deciding whether to retrieve and whether passages are relevant or supported — https://arxiv.org/abs/2310.11511
- Corrective RAG (CRAG; Yan et al., 2024, preprint) uses a lightweight retrieval evaluator that grades results as correct, incorrect or ambiguous. It triggers query rewriting or web search when retrieval is poor — https://arxiv.org/abs/2401.15884
- OmniSearch (ICLR 2025, arXiv 2411.02937) is a planning agent that decomposes multimodal RAG questions into sub-questions. It is related, but it doesn't ask the user — [arXiv 2411.02937](https://arxiv.org/pdf/2411.02937)

### Inferences
- ImageScope's stage-2/3 design maps directly onto AgentIR's "self-probe" step: after each user answer, verify the top-20 BLIP candidates against the propositions extracted from the dialogue, and re-rank. With BLIP ITM already loaded, the cheapest verifier is BLIP ITM itself, scoring each proposition against each candidate. That gives zero new models; the VLM can be reserved for top-3 pairwise checks.
- A CRAG-style "retrieval grade" (for example, the top-1 vs top-10 score margin, or the entropy of the softmaxed top-K scores) can decide whether the agent should self-probe with a rewritten query or spend a user question (Section 4).
- ImageScope's round-1 Hits@1 shows a small loss, a reminder that verification can hurt when the dialogue is still short. Gate verification on dialogue length or confidence.

### Gaps
- No peer-reviewed paper found that uses a VLM agent which itself issues probe queries and inspects results before asking the user, evaluated on ChatIR's VisDial/COCO-50K protocol. This looks like an open niche AgentIR can fill.
- Numbers for DAR and DIR-TIR were not extracted.

---

## 3. Captioning candidates so a text-only LLM can reason (cheap alternative to a VLM)

### Takeaway
Captioning candidates is the established and effective default. PlugIR passes captions of about 10 cluster-representative candidates to a text LLM, and that "retrieval context" step alone lowers VisDial BRI from 0.8907 to 0.7829. ImageScope also uses a 7B captioner (LLaVA-1.6) plus a text reasoner (LLaMA3-8B), and calls VLMs only for verification.

### Cited Findings
- PlugIR's ablation: adding retrieval-context extraction (captioned candidates) moves VisDial BRI from 0.8907 to 0.7829 — [arXiv 2406.03411v2](https://arxiv.org/html/2406.03411v2)
- ImageScope uses LLaVA-v1.6-7B as captioner and LLaMA3-8B as text reasoner. Vision models are used only for verification and pairwise evaluation — [arXiv 2503.10166](https://arxiv.org/html/2503.10166v1)
- Zhu, Huang, Rudinac, Kanoulas (*Enhancing Interactive Image Retrieval With Query Rewriting*, arXiv 2404.18746, 2024; per search, later at ACM TOIS as *Interactive Image Retrieval Meets Query Rewriting with Large Language and Vision Language Models*). A VLM captioner turns relevance-judged images into text query expansions, and an LLM denoiser cleans captioner errors. It reports about a 10% recall gain on a benchmark adapted from MSR-VTT — [arXiv 2404.18746](https://arxiv.org/abs/2404.18746); [ACM DL](https://dl.acm.org/doi/10.1145/3744910)
- "Generative relevance feedback" (refining the query with synthetic captions of feedback items) gives about 3–5% MRR@5 for smaller VLMs and about 1–3% for larger ones on Flickr30k and COCO. It is less robust to query drift over multiple turns than a learned attentive summarizer — Khaertdinov, Popa, Tintarev, *A Little More Like This*, WACV 2026 (arXiv 2511.17255) [arXiv](https://arxiv.org/abs/2511.17255)

### Inferences
- For AgentIR, pre-caption all 50K COCO images once (BLIP or BLIP-2 captioning on Colab T4). COCO also ships five human captions per image, but using GT captions of the target leaks information; use them only for distractors, or not at all. This makes every candidate inspection a free text lookup, so a text-only Qwen3 agent can reason over the top-20 at no VLM cost.
- The VLM-vs-captions comparison is itself a clean experiment for the "compare VLMs as agent" goal. Run the same agent loop with (a) caption-only Qwen3 and (b) Qwen2.5-VL viewing thumbnails, and compare Hits@10 per question and wall-clock time.
- Generic captions miss fine discriminative detail (counts, colors of small objects). Question-conditioned captioning ("describe the dog's color"), or BLIP VQA on the top-K, is a middle ground.

### Gaps
- No direct head-to-head found of "caption-only LLM vs VLM-looking-at-images" as the questioner on VisDial.

---

## 4. When to ask the user vs self-probe; stopping criteria; budgeted questioning

### Takeaway
The literature gives decision signals but no standard policy for chat-based image retrieval. Usable signals include candidate-set entropy or EIG (ask when no cheap probe can split the candidates), retrieval-quality grades (CRAG-style), and verification counts (ImageScope). Fix a question budget T and report per-round curves plus BRI, as PlugIR does.

### Cited Findings
- EIG gives a principled value-of-question. Once the expected entropy reduction from any question falls below a threshold, further questions are low value — [arXiv 1911.03598](https://arxiv.org/pdf/1911.03598); [Keh et al.](https://arxiv.org/abs/2311.08584)
- CRAG's evaluator triggers corrective actions only when retrieval confidence is low or ambiguous **[prior knowledge]** — https://arxiv.org/abs/2401.15884
- Self-RAG learns to decide *whether* to retrieve at each step (adaptive retrieval) **[prior knowledge]** — https://arxiv.org/abs/2310.11511
- PlugIR's filter already skips questions that an LLM can answer from the existing dialogue. That is a lightweight "don't ask the user what you already know" rule — [arXiv 2406.03411v2](https://arxiv.org/html/2406.03411v2)
- ChatIR's abstract: 78%+ success after 5 rounds vs 64% single-shot on 50K images. Human questioners got about 75%, below the LLM questioner — [arXiv 2305.20062](https://arxiv.org/abs/2305.20062)

### Inferences
Proposed AgentIR policy, an inference not taken from a paper:
- **Per-turn loop:**
  1. Retrieve the top-K with BLIP.
  2. Compute confidence, e.g. the softmax-entropy over the top-K, or the margin between rank 1 and rank 10.
  3. If confidence is low and the candidates split cleanly on an attribute visible in captions, generate an EIG-maximizing question to the user.
  4. If the dialogue already contains facts the query underuses, self-probe: rewrite the query and re-retrieve with no user cost. Accept the rewrite only if it raises agreement between dialogue propositions and the top-K (ImageScope-style verification).
  5. Stop when the top-1 margin exceeds a threshold, or when the budget T is reached.
- **Report:** Hits@10 vs number of *user* questions, separately from the number of *agent probes*. That makes "fewer questions" explicit and keeps the cost of extra compute visible.

### Gaps
- No paper found with a learned ask-vs-probe policy for text-to-image retrieval. No calibrated stopping thresholds reported for BLIP on COCO.

---

## 5. Relevance-feedback interaction (answerer says which candidates resemble the target)

### Takeaway
Relevance feedback is a viable and well-studied alternative to free-form questions, with modest but consistent gains: about 1–5% MRR@5 with VLM retrievers, and about 10% recall in an LLM-plus-VLM query-rewriting system. "Show top-k, simulated user picks closest or describes the difference" is easy to simulate with a VLM answerer that sees the target. GenIR's "prediction feedback" baseline (Gemma3 sees top-1 vs target) reaches about 92% Hits@10 on COCO-50K by round 10, against 73.6% for ChatIR.

### Cited Findings
- Khaertdinov et al. (WACV 2026) compare pseudo-RF, generative RF (synthetic captions), an attentive feedback summarizer and explicit feedback (GT captions, upper bound). Gains are about 3–5% MRR@5 for smaller VLMs and about 1–3% for larger ones; the summarizer and explicit feedback mitigate query drift — [arXiv 2511.17255](https://arxiv.org/abs/2511.17255)
- Zhu et al. (2024): a multi-turn RF loop with a simulated user rating ranked candidates, a VLM captioner and an LLM denoiser, giving about a 10% recall improvement — [arXiv 2404.18746](https://arxiv.org/abs/2404.18746)
- GenIR: in the prediction-feedback baseline, a Gemma3 user compares the top-1 retrieved image with the target and gives textual discrepancy feedback, reaching about 92% Hits@10 on COCO by round 10 vs ChatIR's 73.64% — [arXiv 2506.06220](https://arxiv.org/html/2506.06220)
- VisualReF (RecSys 2025) offers region-level relevant/irrelevant labels on retrieved images — [ACM DL](https://dl.acm.org/doi/10.1145/3705328.3759341)
- Dialog-based interactive image retrieval with relative natural-language feedback ("like this but…"), Guo et al., NeurIPS 2018 **[prior knowledge]** — https://arxiv.org/abs/1805.00145

### Inferences
- GenIR's prediction-feedback number (about 92% vs 73.6%) suggests that letting the simulated user see results is a much stronger signal than blind Q&A. However, it changes the protocol (the answerer sees retrieved images) and so is not directly comparable to ChatIR or PlugIR. Report it as a separate track.
- A cheap AgentIR variant is a "multiple-choice question". The agent shows 4–5 cluster representatives (PlugIR-style) and asks "which is closest to your image, or none?". The BLIP-2 or VLM answerer picks one, and the agent updates the query using the chosen image's caption or embedding (Rocchio-style). This is one "question" per round but highly informative.

### Gaps
- No direct VisDial-protocol comparison found between RF-style choice questions and free-form questions at an equal question budget.

---

## 6. Evaluating "fewer questions": metrics and pitfalls

### Takeaway
Use per-round Hits@10 curves (the cumulative "found by round t" metric) together with BRI, and report the number of questions needed to reach X% Hits@10. Beware that Recall@10 (rank at the current round) and Hits@10 (ever hit) can diverge, as in PlugIR's VisDial numbers. Also beware that answerers which see retrieved images change the task.

### Cited Findings
- BRI = E_q[(1/2T)·log(π(q₀)·π(q_T)) + (1/T)·Σ_{t=1}^{T−1} log π(q_t)], where π is the best rank achieved up to round t and T is the budget. It is the average area under the log-best-rank curve, so lower is better — [arXiv 2406.03411v2](https://arxiv.org/html/2406.03411v2)
- Divergence example: PlugIR on VisDial at round 10 has Recall@10 of 74.3 but Hits@10 of 91.5. The FT baseline has 79.5 and 86.4 — [arXiv 2406.03411v2](https://arxiv.org/html/2406.03411v2)
- Retriever choice shifts absolute numbers a lot. PlugIR Hits@10 at round 10 is 69.82 with CLIP-B/32 vs 73.84 with CLIP-L/14 in ImageScope's re-run. PlugIR's own reported 91.5 used its own retriever setup — [arXiv 2503.10166](https://arxiv.org/html/2503.10166v1); [arXiv 2406.03411v2](https://arxiv.org/html/2406.03411v2)
- ChatIR on COCO-50K, re-run by GenIR: Hits@10 of 60.56% at round 0 → 73.64% at round 10 — [arXiv 2506.06220](https://arxiv.org/html/2506.06220)
- GuessWhich found that gains in AI-AI evaluation did not transfer to humans, a warning about over-trusting simulated answerers **[prior knowledge]** — https://arxiv.org/abs/1708.05122

### Inferences
- **Pitfalls to control in AgentIR:**
  1. Answerer leakage. A VLM answerer that sees the target and is asked about retrieved images may leak target identity. Keep a "blind" track (ChatIR protocol) and an "RF" track separately.
  2. Count agent probes and VLM calls as cost, so "fewer questions" isn't bought with unbounded compute.
  3. Report the same retriever (BLIP ITM-large-COCO) for all methods, because cross-paper numbers are not comparable.
  4. Hits@10 is monotone by construction, so pair it with Recall@10 to show whether the agent's current ranking stays good.
  5. Use paired bootstrap confidence intervals over 2,064 targets for small differences.
  6. Simulated-answerer bias (BLIP-2 vs LLM vs human) can reorder methods.
- **"Questions-to-reach" metric:** the mean number of user questions until the target first enters the top-10, with non-successes capped at T+1. It is directly interpretable as "fewer questions".

### Gaps
- No standard published "questions-to-reach-target" metric found for ChatIR-style benchmarks beyond BRI and per-round curves.

---

## 7. Practical recipes: open VLMs on a 16GB Mac (MLX/Ollama) and Colab T4

### Takeaway
Qwen2.5-VL-3B (3.2 GB in Ollama) and 7B (6.0 GB) fit on a 16GB M4. Measured 7B text throughput on a base M4 is about 13 tok/s generation and about 250 tok/s prefill at 9 GB peak. Image prefill adds substantial time per image, so VLM inspection of more than 5–10 thumbnails per turn across 2,064 dialogues × 10 rounds will be slow locally. Use captions plus a text LLM for the full eval, and a VLM only on the top-3 to 5 or on a subset.

### Cited Findings
- Ollama `qwen2.5vl` tags: 3b at 3.2 GB, 7b at 6.0 GB (the default `latest`), 32b at 21 GB, 72b at 49 GB; 125K context; text and image input; requires Ollama ≥ 0.7.0. The page has no notes on multi-image input — [Ollama library](https://ollama.com/library/qwen2.5vl)
- Community measurement of Qwen2.5-VL-7B-Instruct on an M4 (10-core GPU, 32 GB; oMLX stack, likely text-only prompts):
  - 1k context: 252 tok/s prefill, 13.0 tok/s generation, about 4.1 s TTFT, 8.9 GB peak.
  - 4k context: about 249 tok/s prefill, 12.5 tok/s generation, about 16.5 s TTFT, 9.2 GB — [oMLX benchmark](https://omlx.ai/benchmarks/5xp2n6aj)
- A theoretical (not measured) estimate puts Q4_K_M Qwen2.5-VL-7B on an M4 32GB at about 20 tok/s decode — [willitrunai](https://willitrunai.com/can-run/qwen-2.5-vl-7b-on-m4-32gb)
- ImageScope's smallest component, the PaliGemma-3B verifier, still took over 50% of its 0.85 s/query budget on an A100 — [arXiv 2503.10166](https://arxiv.org/html/2503.10166v1)
- GenIR used Gemma3 4B/12B as the simulated user/VLM, which shows that small Gemma3 models can serve as image-comparing agents — [arXiv 2506.06220](https://arxiv.org/html/2506.06220)

### Inferences
- **Back-of-envelope cost** (an estimate, not measured). Assume each image costs several hundred visual tokens for Qwen2.5-VL at reduced resolution, about 1–3 s of prefill per image on an M4 for 7B. Then 5 thumbnails per round × 10 rounds × 2,064 dialogues ≈ 100K image-encodes ≈ 30–80 hours on the M4 for 7B. The 3B is roughly 2× faster.
- **Practical split:**
  1. Precompute BLIP or BLIP-2 captions for all 50K images once (Colab T4).
  2. Run the full 2,064-target eval with a text agent (Qwen3-4B/8B via Ollama or MLX) over captions.
  3. Run the VLM-agent comparison (Qwen2.5-VL-3B vs 7B vs Gemma3-4B vs LLaVA) on a stratified subset of about 200–300 targets, reporting Hits@10 per question with confidence intervals.
- **Speedups:**
  - Downscale images, e.g. via a `max_pixels` limit for Qwen2.5-VL.
  - Tile the top-4 into a single 2×2 grid image so one forward pass compares 4 candidates. This is a common trick, but it is not validated in the sources found.
  - Cache VLM outputs per (image, prompt).
  - Use Colab T4 (16 GB VRAM) with vLLM or HF for batched 3B/7B inference in fp16 or AWQ.

### Gaps
- No measured mlx-vlm or Ollama *image-input* throughput found for Qwen2.5-VL, Gemma3 or LLaVA on an M4 16GB, or on a Colab T4. Measure it directly: time 20 single-image calls at a fixed resolution.
- Multi-image comparison quality of the 3B models (ranking 4–10 images in one prompt) has no benchmark in the sources found.
