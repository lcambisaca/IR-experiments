# Live evaluation of chat-based text-to-image retrieval (ChatIR, PlugIR) and the state of the art after PlugIR

Researched 2026-11-02. "PR" means peer-reviewed. "Preprint" means arXiv only, or acceptance not confirmed.

Core sources:
- ChatIR: Levy, Ben-Ari, Darshan, Lischinski. "Chatting Makes Perfect: Chat-based Image Retrieval." NeurIPS 2023 (PR). [arXiv 2305.20062](https://arxiv.org/abs/2305.20062), [ar5iv full text](https://ar5iv.labs.arxiv.org/html/2305.20062), [NeurIPS PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/c1b3d1e2cf53bb28cabd801bd58b3521-Paper-Conference.pdf), [code](https://github.com/levymsn/ChatIR).
- PlugIR: Saehyung Lee, Sangwon Yu, Junsung Park, Jihun Yi, Sungroh Yoon. "Interactive Text-to-Image Retrieval with Large Language Models: A Plug-and-Play Approach." ACL 2024 main, oral (PR). [ACL Anthology PDF](https://aclanthology.org/2024.acl-long.46.pdf), [arXiv HTML](https://arxiv.org/html/2406.03411), [code](https://github.com/Saehyung-Lee/PlugIR).

## Q1. Exact live evaluation setups in ChatIR and PlugIR

### Takeaway
Both papers use the same benchmark:
- **Targets:** the 2,064 VisDial v1.0 validation images.
- **Pool:** about 50K COCO images (ChatIR's `Search_Space_val_50k.json`).
- **Dialogue:** the VisDial caption as round 0, followed by up to 10 Q/A rounds.
- **Answerer:** a BLIP-2 simulated user stands in for the human.

The differences are in the other components:
- **ChatIR:** ChatGPT (and Flan models) as questioner. The retriever is BLIP fine-tuned on VisDial dialogues, which are concatenated with [SEP]. It reports cumulative Hits@10.
- **PlugIR:** gpt-3.5-turbo as questioner and Salesforce/blip2-flan-t5-xl as answerer, with greedy decoding. The retriever is zero-shot `Salesforce/blip-itm-large-coco` (the same checkpoint this project uses) applied to an LLM-reformulated caption. It reports Recall@K, Hits@K, and a new metric, BRI.

### Cited Findings

**ChatIR (NeurIPS 2023)**
- **Retriever:** pretrained BLIP image and text encoders. The text encoder's self-attention aggregates the dialogue. Caption and Q/A turns are concatenated with [SEP], and [CLS] represents the sequence. The paper does not give the BLIP variant or size. — [ar5iv ChatIR](https://ar5iv.labs.arxiv.org/html/2305.20062)
- **Retriever training:** fine-tuned on VisDial train with a contrastive loss plus a Recall@K surrogate loss. The image encoder is frozen. AdamW, LR 5e-5 decaying to 1e-6, batch 512, 36 epochs, on 4 A100 nodes. Randomly masking captions gives +2–3%. — [ar5iv ChatIR](https://ar5iv.labs.arxiv.org/html/2305.20062)
- **Pool and targets:** 50,000 COCO images unseen in training for VisDial, with targets from VisDial val. The zero-shot experiments use Flickr30K (30K) and COCO (5K). — [ar5iv ChatIR](https://ar5iv.labs.arxiv.org/html/2305.20062)
- **Metric:** "hit rate / success" is the fraction of targets ranked in the top 10 after each round. A chat stops once the target reaches the top-k, so the metric is cumulative (Hits@10). Average Target Rank (ATR) is reported as a secondary metric. — [ar5iv ChatIR](https://ar5iv.labs.arxiv.org/html/2305.20062). The supplement says Hits@10 and ATR can diverge because successes stay counted once achieved. — [ChatIR supplement](https://proceedings.neurips.cc/paper_files/paper/2023/file/c1b3d1e2cf53bb28cabd801bd58b3521-Supplemental-Conference.pdf)
- **Questioners compared:**
  - Few-shot LLMs: FLAN-T5-XXL, FLAN-ALPACA-XL, FLAN-ALPACA-XXL, ChatGPT.
  - "ChatGPT Unanswered": 10 questions generated from the caption alone.
  - Human questions taken from VisDial.
  - RL baselines RL17 (Das et al.) and RL19 (Murahari et al.).
  - Prompts: "Ask a new question in the following dialog" (few-shot), and "Write 10 short questions about the image described by the following caption." — [ar5iv ChatIR](https://ar5iv.labs.arxiv.org/html/2305.20062)
- **Answerer:** BLIP-2. The paper gives no variant or prompt. It says BLIP-2 answers are lower quality and shorter than human ones (8.24 vs 25.29 unique tokens on average), so results may underestimate real performance. — [ar5iv ChatIR](https://ar5iv.labs.arxiv.org/html/2305.20062)
- **Headline numbers (VisDial, 50K pool):**
  - Round 0: about 63–64% Hits@10.
  - ChatGPT questioner: 73.5% after 2 rounds, 78.3% after 5, 81.3% after 10.
  - Human questioner: 75% after 5 rounds.
  - Real users (ChatGPT questioner, human answerer): 81% after 5 rounds.
  - Fine-tuned BLIP at round 0: 63.66% vs 63.61%.
  - — [arXiv abstract](https://arxiv.org/abs/2305.20062); [ar5iv ChatIR](https://ar5iv.labs.arxiv.org/html/2305.20062)
- **Released dialogues:** `VisDial_v1.0_queries_val.json` (human/human), `Human_BLIP2.json`, `ChatGPT_BLIP2.json`, `Unanswered_ChatGPT_BLIP2.json`, `FLAN_ALPACA_XXL_BLIP2.json`, each with 11 entries (caption plus 10 rounds). The repo also has a `ChatIR_Protocol/` folder (`Search_Space_val_50k.json`, `visdial_captions.json`), and `eval.py` supports zero-shot CLIP or the dialogue-fine-tuned BLIP checkpoint. — [ChatIR GitHub](https://github.com/levymsn/ChatIR); file names confirmed via the GitHub API and PlugIR's code, which loads them ([PlugIR generate_dialog.py](https://raw.githubusercontent.com/Saehyung-Lee/PlugIR/main/generate_dialog.py))

**PlugIR (ACL 2024)**
- **Questioner and LLM settings:** gpt-3.5-turbo-0613. Question generation uses temperature 0.7 and max 32 tokens. Reformulation uses temperature 0 and 512 tokens. The filter uses temperature 0 and 10 tokens. — [PlugIR arXiv](https://arxiv.org/html/2406.03411). The released code calls `gpt-3.5-turbo` with temperature 0.5 and max 32 tokens for the retrieval-aware questioner, which differs from the paper's 0.7. — [generate_dialog.py](https://raw.githubusercontent.com/Saehyung-Lee/PlugIR/main/generate_dialog.py)
- **Answerer (exact, from code):**
  - Model: `Salesforce/blip2-flan-t5-xl` in fp16 with greedy decoding (`do_sample=False`).
  - Prompt: `"Question: " + caption_recon + ". " + question + " Answer:"`. The answerer sees the target image plus the current reformulated caption and the question.
  - — [generate_dialog.py](https://raw.githubusercontent.com/Saehyung-Lee/PlugIR/main/generate_dialog.py)
- **Retriever (from code):** `Salesforce/blip-itm-large-coco`, wrapped as BlipForRetrieval, using precomputed corpus embeddings `corpus_blip_large.pth`. — [generate_dialog.py](https://raw.githubusercontent.com/Saehyung-Lee/PlugIR/main/generate_dialog.py)
- **Baselines:** ZS is zero-shot BLIP with raw concatenated dialogue. FT is BLIP fine-tuned on VisDial following ChatIR. The paper also tests CLIP, BLIP-2, and black-box Amazon Titan Multimodal. — [PlugIR arXiv](https://arxiv.org/html/2406.03411)
- **Pool and targets:**
  - VisDial: all 2,064 val dialogues over ChatIR's 50K search space. The code iterates `s_idx=0..e_idx=2064` and loads `Search_Space_val_50k.json`.
  - COCO and Flickr30k: 2,000 sampled targets each.
  - — [PlugIR arXiv](https://arxiv.org/html/2406.03411); [generate_dialog.py](https://raw.githubusercontent.com/Saehyung-Lee/PlugIR/main/generate_dialog.py)
- **Rounds:** 10. The caption is used as round 0. The code runs all 10 rounds for every target, with no early stopping during generation. — [generate_dialog.py](https://raw.githubusercontent.com/Saehyung-Lee/PlugIR/main/generate_dialog.py)
- **Metric definitions:**
  - Recall@K: the target is in the top-K at round t.
  - Hits@K: the target is in the top-K at any round ≤ t.
  - Best rank: π(q0) = R(q0), and π(qt) = min(π(qt−1), R(qt)).
  - BRI = E_q[ (1/(2T))·log(π(q0)·π(qT)) + (1/T)·Σ_{t=1}^{T−1} log π(qt) ]. This is the trapezoid-rule area under the log best-rank curve. Lower is better.
  - — [PlugIR arXiv](https://arxiv.org/html/2406.03411)
- **BRI vs human judgment:** in a study with 30 ML researchers, BRI correlated best with human preference (Spearman 0.88) compared with Recall (0.46), Hits (0.51), MRR (0.67), and NDCG (0.67). — [PlugIR arXiv](https://arxiv.org/html/2406.03411)
- **Main BRI results (Table 1, lower is better):**

  | Dataset | ZS | FT | PlugIR |
  |---|---|---|---|
  | VisDial | 1.0006 | 1.0106 | 0.7674 |
  | COCO | 0.3576 | 0.3531 | 0.2396 |
  | Flickr30k | 0.5812 | 0.5793 | 0.3733 |

  — [PlugIR arXiv](https://arxiv.org/html/2406.03411)
- **VisDial per-round results (Table 12; rounds 0, 2, 4, 6, 8, 10 as reproduced in UMIVR Table 7):**

  | Metric | Method | R0 | R2 | R4 | R6 | R8 | R10 |
  |---|---|---|---|---|---|---|---|
  | Recall@10 | FT | 71.5 | 74.9 | 76.0 | 78.2 | 78.8 | 79.5 |
  | Recall@10 | PlugIR | 71.1 | 75.5 | 76.1 | 76.1 | 75.1 | 74.3 |
  | Hits@10 | FT | 71.5 | 78.9 | 82.0 | 84.4 | 85.6 | 86.4 |
  | Hits@10 | PlugIR | 71.1 | 83.1 | 87.6 | 89.4 | 90.7 | 91.5 |

  PlugIR's Recall@10 peaks around round 3 (76.3) and then declines. — [PlugIR arXiv](https://arxiv.org/html/2406.03411); [UMIVR arXiv HTML](https://arxiv.org/html/2507.15504v2)
- **Other PlugIR results:**
  - Ablation (VisDial BRI): ZS 1.0006, CR 0.8907, CR+RCE 0.7829, CR+RCE+Filter 0.7674.
  - Average rounds to success: FT 3.41 vs PlugIR 2.85.
  - Retriever swap (BRI, ZS → PlugIR): BLIP-2 0.8520 → 0.6647, ATM 1.1329 → 0.8236.
  - Clean final-round Hits@10 in the robustness table: ZS 84.98, FT 87.98, PlugIR 91.81. This differs slightly from Table 12's 91.5, which suggests a separate run.
  - — [PlugIR arXiv](https://arxiv.org/html/2406.03411)

### Inferences
- This project's retriever (blip-itm-large-coco, 256-d embeddings), pool (50K), and targets (2,064) match PlugIR's code exactly. A live loop using `blip2-flan-t5-xl` greedy as the answerer with the same prompt template would reproduce PlugIR's protocol.
- ChatIR's "success" is cumulative Hits@10 with early stopping. PlugIR's Hits@10 is equivalent. Recall@10 (per round) is the stricter metric, and on it PlugIR is worse than FT at later rounds.
- Under PlugIR's prompt, the answerer receives the reformulated caption as text context. That is a design choice to replicate, or to ablate, when comparing methods.

### Gaps
- ChatIR does not name its BLIP-2 variant or answer prompt in the text I could access. The supplement may have them, but I could not parse the PDF.
- PlugIR's paper does not state the BRI horizon T. Presumably T = 10, but that is not confirmed.
- I did not open `visdial_captions.json`. The candidate captions PlugIR feeds the questioner come from that precomputed file rather than from a runtime captioner. Whether they are COCO ground-truth captions or BLIP-generated is unverified.

## Q2. PlugIR pipeline step by step, prompts, code, and requirements

### Takeaway
Each round, PlugIR does the following:
1. Reformulate the dialogue into a caption.
2. Retrieve the top-n images and cluster them into 10 groups. From each cluster, take the caption of the lowest-entropy image.
3. Have GPT-3.5 generate candidate questions conditioned on those captions.
4. Drop questions the LLM can already answer from context.
5. Pick the question whose addition changes the similarity distribution least (minimum KL).
6. Have BLIP-2 answer it.

The code is public under MIT, but it is hard-wired to the OpenAI API (legacy `openai.ChatCompletion`) and CUDA.

### Cited Findings
- **Context reformulation (CR):** an LLM rewrites the caption and dialogue into one caption-style query using a one-shot prompt. Paraphrased prompt: "rewrite caption to incorporate dialogue info into a concise, retrieval-friendly caption." — [PlugIR arXiv](https://arxiv.org/html/2406.03411). In code, `reconstruct_dialog` uses gpt-3.5-turbo-0613 at temperature 0 with the user message `[Caption]: … [Dialogue]: … [New Caption]:`. If the new caption is identical to the previous one, it is paraphrased (temperature 0.7, top_p 0.8). — [generate_dialog.py](https://raw.githubusercontent.com/Saehyung-Lee/PlugIR/main/generate_dialog.py)
- **Retrieval context extraction (RCE):**
  - Paper: take the top-n images (VisDial n = 500, COCO 200, Flickr 300) and run K-means with m = 10. — [PlugIR arXiv](https://arxiv.org/html/2406.03411)
  - Code: the candidate set shrinks each round, `related_size = 500 − (round−1)·50`. Entropy is computed per candidate from the softmax of its caption embedding against the top-k image embeddings. Cosine K-means with 10 clusters. From each cluster, the lowest-entropy caption goes into a "Retrieval Candidates" list. — [generate_dialog.py](https://raw.githubusercontent.com/Saehyung-Lee/PlugIR/main/generate_dialog.py)
- **Question generation prompt (verbatim excerpts from code):**
  - "You are a proficient question generator tasked with aiding in the retrieval of a target image… leveraging three key information sources: [Retrieval Candidates] … [Description] … [Dialogue] …"
  - "You should craft a question that narrows down the options for the attributes of the target image through drawing the information from the retrieval candidates… the question should only be asked about common objects in the description and candidates, which cannot be answered only from the description and the dialogue. Please explain how did you utilize the information sources…"
  - — [generate_dialog.py](https://raw.githubusercontent.com/Saehyung-Lee/PlugIR/main/generate_dialog.py)
- **Baseline (non-retrieval) questioner prompt:** "Your generated question about the description must be clear, succinct, and concise, while differing from prior questions in the [Dialogue]." It uses a one-shot skateboard example. — [generate_dialog.py](https://raw.githubusercontent.com/Saehyung-Lee/PlugIR/main/generate_dialog.py)
- **Redundancy filter:** "Answer the question only according to the given context. If you cannot determine the answer or there are no objects that are asked by the question in the context, answer 'Uncertain'." It runs on gpt-3.5-turbo-0613 at temperature 0 with max 10 tokens, and only "Uncertain" questions are kept. In code:
  - Generate q_n = 5 candidate questions.
  - Each candidate gets up to 3 regeneration attempts until one passes the filter.
  - If 3 answerable questions pile up, fall back to the plain questioner. If that one is also answerable, use the hardcoded "what is the other object in the image?"
  - — [PlugIR arXiv](https://arxiv.org/html/2406.03411); [generate_dialog.py](https://raw.githubusercontent.com/Saehyung-Lee/PlugIR/main/generate_dialog.py)
- **Selection (Algorithm 2):** for each surviving question, append it to the context, recompute the softmax similarity over the top candidates, and pick the question with the smallest KL(p_prev ‖ p_new). — [PlugIR arXiv](https://arxiv.org/html/2406.03411); [generate_dialog.py](https://raw.githubusercontent.com/Saehyung-Lee/PlugIR/main/generate_dialog.py)
- **Dependencies and outputs:**
  - Repo: `generate_dialog.py` (OpenAI key), `eval.py` (Hits@K, Recall@K, BRI; `--split` mode reads reconstructed captions), and `finetune/` (BLIP text encoder on VisDial, torchrun on 4 GPUs).
  - Data: COCO 2017 unlabeled images for the pool.
  - Released dialogue file: `ours_final_q_n_5_recall_hitting_10_thres_low_500_recon_true_referring_true_filtering_true_select_true_reconed.json`.
  - Packages: torch, transformers, CLIP, openai.
  - — [PlugIR GitHub](https://github.com/Saehyung-Lee/PlugIR); GitHub API listing of `dialogues/`
- **Known failure modes (Appendix J):** reformulation drops dialogue information, the filter misjudges answerability, and generated questions copy the format of the in-context example. — [PlugIR arXiv](https://arxiv.org/html/2406.03411)

### Inferences
- **Cost per target in a live re-run.** Per round, roughly:
  - 1 reformulation call,
  - up to 5×3 question calls plus 5×3 filter calls,
  - 5 text encodings for KL selection,
  - 1 BLIP-2 answer.

  That is about 30 LLM calls per round, 300 per target, and on the order of 600K calls for 2,064 targets. For a local open LLM on an M4, it is prudent to reduce q_n (for example to 2–3), cap the retries, or run a subset (for example 200–500 targets) for the live comparison.
- **Hardcoded CUDA.** The code sets `device="cuda:0"`. An MPS port needs device changes and a replacement for the `KMeans(mode='cosine')` import (a fast_pytorch_kmeans-style API).

### Gaps
- I did not read the exact one-shot examples for CR and the referring questioner in full. They are in Tables 18–20 of the paper and in the code.

## Q3. Fair comparison against PlugIR in a live loop, and pitfalls

### Takeaway
The cleanest protocol fixes everything except the questioner/policy:
- the answerer (blip2-flan-t5-xl, greedy, same prompt),
- the retriever (blip-itm-large-coco),
- the pool, targets, and 10 rounds.

PlugIR is then re-run live with the same open LLM used by the new method, and the published or saved-query PlugIR numbers are reported separately as a reference. Later papers show that PlugIR numbers vary considerably with the backbone and re-implementation, so mixing protocols misleads.

### Cited Findings
- **Re-implementations give different PlugIR numbers on the "same" VisDial benchmark:**
  - CAST re-evaluates PlugIR with a BLIP backbone and gets R@10 of 72.24 (R1) to 76.50 (R10). PlugIR's own paper reports 71.1 to 74.3. — [CAST CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Lin_CAST_Context-Aware_Dynamic_Latent_Space_Transformation_for_Interactive_Text-to-Image_Retrieval_CVPR_2026_paper.pdf); [PlugIR arXiv](https://arxiv.org/html/2406.03411)
  - ImageScope re-implements PlugIR with LLaMA3-8B and CLIP "for a fair comparison." That gives Hits@10 at R10 of 69.82 (ViT-B/32) and 73.84 (ViT-L/14), far below PlugIR's 91.5 with GPT-3.5 and BLIP. — [ImageScope arXiv](https://arxiv.org/html/2503.10166v1)
- **Some papers just copy PlugIR's table.** UMIVR's VisDial comparison (Table 7) uses ChatIR and PlugIR numbers identical to PlugIR's Table 12 (FT and PlugIR rows). Its own method runs on VideoLLaVA/LanguageBind with its own VideoLLaVA answerer, so the comparison is not controlled for retriever or answerer. — [UMIVR arXiv HTML](https://arxiv.org/html/2507.15504v2)
- **PlugIR's question generation cannot run on fixed dialogues.** It is inherently live. DMCL states the PlugIR question-generation module "cannot be applied to the fixed dialogues of the standard benchmarks," and evaluates only PlugIR-CR. CAST, when plugging into PlugIR, "regenerate[s] the questions accordingly" because retrieved images influence the questions. — [DMCL arXiv](https://arxiv.org/html/2601.20391v1); [CAST CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Lin_CAST_Context-Aware_Dynamic_Latent_Space_Transformation_for_Interactive_Text-to-Image_Retrieval_CVPR_2026_paper.pdf)
- **LLM version drift.** PlugIR's cluster-count ablation is labelled "ChatGPT 2024.02" and gives CR+RCE BRI 0.8456 at m=10, vs 0.7829 in the main ablation. The two clean Hits@10 values (91.81 vs 91.5) also differ, showing run-to-run and version variance. — [PlugIR arXiv](https://arxiv.org/html/2406.03411)
- **Answerer quality.** ChatIR notes that BLIP-2 answers are shorter (8.24 vs 25.29 unique tokens) and lower quality than human ones. Human answers give better final retrieval, though the trend is the same. — [ar5iv ChatIR](https://ar5iv.labs.arxiv.org/html/2305.20062)
- **Answerer hallucination by model family.** On the MERLIM benchmark, BLIP-2 gave the shortest answers, with higher precision and lower recall. Instruction-tuned InstructBLIP, LLaVA, and xGen-MM gave longer answers with more hallucination risk. — [MERLIM arXiv 2312.02219](https://arxiv.org/pdf/2312.02219). Preceding dialogue turns can significantly worsen LVLM hallucination (tested on LLaVA). — [Mitigating Dialogue Hallucination, arXiv 2403.10492](https://arxiv.org/html/2403.10492v3)
- **Generated content can be inconsistent with the dialogue.** DMCL estimates about 40% of diffusion-generated proxy images are inconsistent with the dialogue text (judged by Qwen3-VL and Gemma3). This is relevant to "imagined image" methods. — [DMCL arXiv](https://arxiv.org/html/2601.20391v1)
- **Cost and latency.** MAQIU measures 1–2 s of LLM reconstruction per round for PlugIR-style reformulation, and about 115K–163K GFLOPs per round versus about 4–21 GFLOPs for ChatIR's concatenation. — [MAQIU arXiv HTML](https://arxiv.org/html/2605.17365v1)

### Inferences (recommended protocol for this project)
1. **Fix the environment** to PlugIR's code values:
   - Answerer: blip2-flan-t5-xl, greedy, prompt `Question: {context}. {q} Answer:`.
   - Retriever: blip-itm-large-coco.
   - Pool: 50K.
   - Rounds: 10, caption at round 0.
   - Also run an ablation where the answerer sees only the image and the question. PlugIR's answerer sees the reformulated caption, which can bias answers toward the text description (hallucinating agreement) instead of the image.
2. **Report three PlugIR rows:**
   - (a) the paper's numbers,
   - (b) PlugIR's saved queries re-scored with the project's evaluator, as a sanity check against 91.5 Hits@10 and BRI 0.7674,
   - (c) PlugIR re-run live with the same open LLM as the new method.

   Only (c) versus the new method is a controlled comparison.
3. **Use the same questioner LLM and decoding** for all methods. Use temperature 0 where possible and fixed seeds. Report the mean ± std over 2–3 seeds, or over subsets, for stochastic parts.
4. **Report Recall@10, Hits@10, and BRI per round.** Hits@10 alone hides late-round drift.
5. **Answerer leakage:** the answerer sees the target image by design. The questioner and the reformulator must never see the image or the target's ground-truth caption, beyond the initial VisDial caption.
6. **Optionally re-score with a second answerer** (for example Qwen2.5-VL) to show the ranking of methods is robust to the answerer.

### Gaps
- I found no paper that systematically measures how answerer choice (BLIP-2 vs LLaVA vs Qwen-VL) changes ChatIR/PlugIR benchmark numbers. This is an open question, and also an opportunity for the project.

## Q4. Practical open models for the questioner and answerer (16GB M4, free Colab)

### Takeaway
Published I-TIR work already uses small open models successfully:
- ImageScope: LLaMA3-8B reasoner, LLaVA-1.6-7B captioner, PaliGemma-3B verifier, InternVL2-8B evaluator.
- UMIVR: VideoLLaVA-7B in 4-bit as both questioner and simulated user.

PlugIR's own answerer, BLIP-2 FlanT5-XL (about 4B parameters), runs in fp16. So an open 7–8B LLM questioner plus a BLIP-2 FlanT5-XL answerer is a literature-backed setup.

### Cited Findings
- ImageScope's default stack for chat-based retrieval on VisDial: LLaMA3-8B reasoner, LLaVA-v1.6-7B captioner, PaliGemma-3B verifier, InternVL2-8B evaluator, CLIP ViT-L/14 retriever. Temperature 0. About 0.85 s per query on A100-40G, and 20,450 s total for VisDial. — [ImageScope arXiv](https://arxiv.org/html/2503.10166v1)
- UMIVR uses VideoLLaVA-7B (4-bit) as questioner (temperature 0.1) and as simulated answerer (temperature 0.7, to add variability). — [UMIVR arXiv HTML](https://arxiv.org/html/2507.15504v2)
- PlugIR's answerer is `Salesforce/blip2-flan-t5-xl` in fp16. — [generate_dialog.py](https://raw.githubusercontent.com/Saehyung-Lee/PlugIR/main/generate_dialog.py)
- CAST uses an LLM for dialogue-context generation following PlugIR, and cites Qwen and GPT-4 as LLMs for this step. — [CAST CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Lin_CAST_Context-Aware_Dynamic_Latent_Space_Transformation_for_Interactive_Text-to-Image_Retrieval_CVPR_2026_paper.pdf)
- DAR uses BLIP-3 (xGen-MM) as reformulator and SD3 as generator, at about 5 s per query on an RTX 4090. — [DAR arXiv](https://arxiv.org/html/2501.15379v1)
- PlugIR Appendix I: LLaVA-1.6-7B mostly prefers the caption-form query over the dialogue form. — [PlugIR arXiv](https://arxiv.org/html/2406.03411)
- BLIP-2 gives short, high-precision answers. Instruction-tuned VLMs (LLaVA, InstructBLIP) answer at more length and hallucinate more. — [MERLIM](https://arxiv.org/pdf/2312.02219)

### Inferences
- **Questioner on the M4 (16GB):** a 7–8B instruct model at 4-bit (Qwen2.5-7B-Instruct or Llama-3.1-8B-Instruct via MLX or llama.cpp), or a 3B model for speed. On free Colab (T4 16GB), the same models run at 4-bit or 8-bit.
- **Answerer:** keep blip2-flan-t5-xl for comparability with PlugIR. Qwen2.5-VL-3B or 7B, or LLaVA, are options for a robustness check, but expect longer and more hallucination-prone answers. Constrain them with "answer in a few words."
- These are engineering judgments, not benchmarked claims.

### Gaps
- I found no published memory or throughput benchmarks for these exact models on Apple M4 in this task. Feasibility is inferred from parameter counts.

## Q5. 2024–2026 methods that improve over ChatIR and PlugIR

### Takeaway
Work after PlugIR splits into three families:
- **Retriever and representation methods evaluated on fixed or replayed dialogues:** CAST (CVPR 2026), MAQIU (preprint 2026), DMCL (preprint 2026). These beat PlugIR on Recall@10 by fine-tuning BLIP or BEiT-3 on VisDial.
- **Training-free reasoning or generative augmentation:** ImageScope (WWW 2025), DAR (SIGIR 2025).
- **Question-selection methods that are truly live:** UMIVR (ICCV 2025, video-first, VisDial extension) and Ask-to-Retrieve (ICMR 2026).

Only the live question-selection methods are directly comparable to PlugIR's question generation. Most "SOTA" claims are not controlled for answerer or retriever.

### Cited Findings

**1. CAST: Context-Aware Dynamic Latent Space Transformation for I-TIR**
- Lin, Zhang, Liu, Zuo, Yang, Lin, Wang, Dong. CVPR 2026 (PR). [Paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Lin_CAST_Context-Aware_Dynamic_Latent_Space_Transformation_for_Interactive_Text-to-Image_Retrieval_CVPR_2026_paper.pdf); code https://github.com/HuiGuanLab/CAST
- **Idea:** an LLM produces a dialogue summary C_t (following PlugIR's CR). Its embedding u_t conditions a low-rank (r = 8) projection of both text and image features, with a sigmoid-gated magnitude. BLIP is fine-tuned contrastively on VisDial.
- **Evaluation data:** fixed VisDial dialogues plus four replayed dialogue sets: ChatIR ChatGPT-BLIP2, Human-BLIP2, Flan-Alpaca-XXL-BLIP2, and PlugIR ChatGPT-BLIP2.
- **VisDial Recall@10 (R1 → R10, average):**

  | Method | R1 → R10 | Avg |
  |---|---|---|
  | BLIP zero-shot | 70.64 → 59.40 | 64.13 |
  | ChatIR | 74.81 → 82.22 | 79.90 |
  | PlugIR | 72.24 → 76.50 | 75.26 |
  | ImageScope | 68.36 → 67.88 | 67.86 |
  | CAST | 75.19 → 86.00 | 82.05 |

- **VisDial Recall@1 at R10:** CAST 57.56, ChatIR 53.15, PlugIR 46.61.
- **Plug-in results:** adding the module to PlugIR (with regenerated questions) and to ChatIR improves both, and BLIP plus CAST reaches PlugIR-level performance.
- **Compute:** transforming 50K image features takes about 0.002 s. Training requires VisDial fine-tuning of BLIP; the paper does not state the GPUs.

**2. MAQIU: Memory-Augmented Query Intent Understanding for Efficient Chat-based Image Retrieval**
- Chen, Liu, Lou, Tan, Yang, Wang, Wang, Dong. arXiv 2605.17365, May 2026 (preprint). [HTML](https://arxiv.org/html/2605.17365v1); code https://github.com/HuiGuanLab/MAQIU
- **Idea:** a memory module with 36 memory tokens aggregates intent across rounds, with memory recall and the top-100 historical retrieved images as visual guidance. BLIP init, 256-d embeddings, trained on VisDial with 2×A100. Evaluated on replayed dialogues.
- **New metric:** MHR@10 = mean of Hits@10 and Recall@10.
- **VisDial MHR@10:**

  | Dialogues | Method | R1 → R10 | Avg |
  |---|---|---|---|
  | Original human | ChatIR | 73.30 → 85.51 | 81.19 |
  | Original human | MAQIU | 75.39 → 87.45 | 82.86 |
  | PlugIR reconstructed | PlugIR | 76.65 → 82.92 | 81.60 |
  | PlugIR reconstructed | ChatIR | 74.47 → 83.71 | 80.51 |
  | PlugIR reconstructed | MAQIU | 77.21 → 84.96 | 82.70 |

- **Caveats and efficiency:** MAQIU's Hits@10 is sometimes slightly below the baselines on reconstructed dialogues. It cuts dialogue-encoding FLOPs by 86.4% vs ChatIR, at about 1 ms per round vs 1–2 s of LLM reconstruction for PlugIR.

**3. DAR: Diffusion Augmented Retrieval (Zero-Shot I-TIR via Diffusion-Augmented Representations)**
- Long, Liang, Aragon-Camarasa, McCreadie, Henderson. SIGIR 2025 (PR, per CAST's reference list: SIGIR '25, pp. 823–832). arXiv 2501.15379. [HTML](https://arxiv.org/html/2501.15379v1); [CAST refs](https://openaccess.thecvf.com/content/CVPR2026/papers/Lin_CAST_Context-Aware_Dynamic_Latent_Space_Transformation_for_Interactive_Text-to-Image_Retrieval_CVPR_2026_paper.pdf)
- **Idea:** an LLM (BLIP-3) reformulates the dialogue and writes 3 diffusion prompts per turn. SD3 generates the images. The query is fused as α·text + β·Σimages (0.7/0.3 for turns 1–2, 0.5/0.5 afterwards). Training-free. Evaluated on ChatIR's replayed dialogue sets.
- **Numbers (Hits@10):**
  - DAR on ChatIR-BLIP: +2.42% over ChatIR on VisDial, and up to +9.4% on the other dialogue sets.
  - DAR zero-shot: −3.01% vs ChatIR on VisDial in the worst case, +4.22% on FLAN_BLIP2 at turn 10, and +7.61% with 3 images.
  - The paper is internally inconsistent on whether the 7.61% gain is relative to BLIP_zs or to ChatIR.
  - No PlugIR numbers are reported.
- **Compute:** about 5 s per query on an RTX 4090 for image generation.

**4. DMCL: Eliminating Hallucination in Diffusion-Augmented Interactive Text-to-Image Retrieval**
- Zhang, Liang, Li, Henderson, McCreadie, Long. arXiv 2601.20391, Jan 2026. Preprint; the header mentions SIGIR 2026 but acceptance is unconfirmed. [HTML](https://arxiv.org/html/2601.20391v1); code https://github.com/longkukuhi/DMCL
- **Idea:** multi-view contrastive training (text, diffusion proxy, fused) with a text–diffusion consistency loss, so that hallucinated generated images are down-weighted. Components: BEiT-3 base, SD3.5, BLIP-3 reformulator.
- **Numbers (cumulative Hits@10):**
  - PlugIR_dataset R10: 91.38%, which is +8.19% vs the PlugIR(-CR) pipeline and +3.78% vs ChatIR_DAR.
  - VisDial R10: +7.37% vs ChatIR_DAR.
- **Finding:** about 40% of generated images are inconsistent with the dialogue.

**5. ImageScope: Unifying Language-Guided Image Retrieval via LMM Collective Reasoning**
- Luo, Zhou, Xu, Xia, Xu, Chen. WWW 2025 (PR). [arXiv HTML](https://arxiv.org/html/2503.10166v1)
- **Idea:** training-free, in three stages. First, LLM semantic synthesis into multi-granularity descriptions. Second, an LMM verifies yes/no predicates on the top-20 images. Third, an LMM makes pairwise evaluations of the top-3.
- **VisDial (2,064 × 10, 50K pool), with PlugIR re-implemented on LLaMA3-8B and CLIP:**

  | Backbone | Method | Hits@1 R1 → R10 | Hits@10 at R10 |
  |---|---|---|---|
  | CLIP ViT-L/14 | PlugIR | 29.53 → 47.24 | 73.84 |
  | CLIP ViT-L/14 | ImageScope | 26.74 → 59.40 | 79.89 |

- **Caveat:** with a BLIP backbone in CAST's re-evaluation, ImageScope does poorly (R@10 average 67.86 vs PlugIR 75.26). The result depends on the backbone.

**6. UMIVR: Quantifying and Narrowing the Unknown: Interactive Text-to-Video Retrieval via Uncertainty Minimization**
- Zhang, Cao, Du, Li, Li, Liu, Wang. ICCV 2025 (PR). [arXiv HTML](https://arxiv.org/html/2507.15504v2)
- **Idea:** training-free. A Text Ambiguity Score (semantic entropy), a Mapping Uncertainty Score (Jensen–Shannon divergence), and a frame sampler guide clarifying questions. VideoLLaVA-7B (4-bit) is both questioner and answerer; the retriever is LanguageBind. The VisDial extension is Table 7.
- **VisDial results vs PlugIR (copied from PlugIR's own table):**

  | Metric | Round | PlugIR | UMIVR |
  |---|---|---|---|
  | R@10 | R2 | 75.5 | 83.0 |
  | R@10 | R10 | 74.3 | 85.0 |
  | Hits@10 | R2 | 83.1 | 87.0 |
  | Hits@10 | R10 | 91.5 | 91.8 |

- **Caveat:** different retriever and answerer, so this comparison is not controlled.

**7. Ask-to-Retrieve (A2R): VQA-Guided Information-Gain Question Selection for Interactive Text-to-Image Retrieval**
- Xie, Yang, Ma, Zhou, Wang, Ahmat. ICMR 2026 (PR). [ACM DL](https://dl.acm.org/doi/10.1145/3805622.3810597) (403 when fetched).
- **Reported from search snippets only, unverified:** A2R reaches Hits@10 ≥ 90% at round 4 (90.41%) vs PlugIR at round 6 (90.89%), and gains +1.99% Hits@10 over PlugIR at round 2.
- **Idea, from the title only:** VQA-guided expected-information-gain question selection.

**Related background:**
- Keh, Chiu, Fried, "Asking More Informative Questions for Grounded Retrieval," Findings of NAACL 2024 (PR). Information-gain selection of open-ended wh-questions. It notes that VQA answerers make presupposition errors that naive information gain ignores. — [arXiv 2311.08584](https://arxiv.org/pdf/2311.08584)
- MAQIU's related work also lists Zhu et al. (ICMR 2024, LLM/VLM query rewriting), chat-based person retrieval (Bai et al., CVPR 2025), and MAI (ICLR 2025, multi-turn composed image retrieval). I did not verify these. — [MAQIU HTML](https://arxiv.org/html/2605.17365v1)

### Inferences
- For a student project with a live loop, the most relevant direct competitors to PlugIR's questioning policy are information-gain or uncertainty-based question selection (A2R, UMIVR, Keh et al.). They are training-free and need only the retriever's similarity distribution plus a VQA answerer, which fits M4/Colab compute.
- CAST, MAQIU, and DMCL require fine-tuning the retriever on VisDial (multi-GPU in the papers). They change the retriever, not the questioning policy, so they are orthogonal to the question-asking comparison.
- DAR and DMCL need SD3 or SD3.5 (about 5 s per query on a 4090), which is likely impractical on an M4 at 2,064 × 10 rounds.
- The strongest PlugIR-beating Hits@10 numbers are all within about 0.3–8 points. Because PlugIR re-implementations vary by more than that (69.8–91.5 Hits@10 at R10), a controlled re-run is essential before claiming an improvement.

### Gaps
- I could not access the Ask-to-Retrieve full text (ACM 403, no arXiv found). Its method details, answerer, retriever, BRI, and compute are unknown, and the numbers above come from search snippets only.
- Per-round numbers for DAR and DMCL are only in figures. I did not extract MAQIU's cross-domain results (also figure-only).
- I did not find 2024–2026 papers reporting BRI against PlugIR other than PlugIR itself. No paper surfaced that uses an MLLM such as Qwen2-VL as the main questioner on VisDial with a controlled PlugIR comparison.
- I did not verify the acceptance status of DMCL (SIGIR 2026 header). DAR's SIGIR 2025 acceptance comes from CAST's reference list.
