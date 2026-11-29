# Information-Seeking Question Selection with LLMs (EIG, 20 Questions, Clarification, BED, Visual Guessing Games), 2018–2026

Project context: our agent has a VLM answer each candidate question on the top-20 retrieved photos and picks the question with the highest answer entropy. It tied PlugIR. There are only about 2.4 distinct factual candidate questions per round, and the BLIP-2 answerer gives non-answers in 43% of rounds.

## Q1. Which methods reliably beat baseline question generation, by how much, and with which models (especially small ones)?

### Takeaway
Explicit expected information gain (EIG) scoring over an explicit hypothesis set consistently beats letting the LLM pick the question directly. In 20 Questions-style games the typical gain is +20 to +40 percentage points in success rate (UoT reports +38.1% on average, BED-LLM +37.4 pp on average). The gains hold for small models: Llama-3.1-8B goes from 8% to 63% on Animals. In the grounded image-guessing setting, EIG with presupposition handling gives about +14% accuracy and 48% shorter games over a yes/no EIG baseline.

### Cited Findings
- **UoT (Uncertainty of Thoughts), NeurIPS 2024.** It simulates possible future question/answer trees, scores them with an information-gain reward, and propagates the rewards back to choose a question. It reports an average 38.1% improvement in task completion over direct prompting across several LLMs, and needs fewer questions. — [arXiv 2402.03271](https://arxiv.org/abs/2402.03271)
- UoT per-model closed-set success rates, direct prompting → UoT:
  - GPT-4: 20Q-Common 50.5→71.2, 20Q-Thing 30.5→37.5, DX 91.3→97.0, MedDG 72.3→88.0, FloDial 43.7→67.3.
  - Llama-3-70B: Common 51.4→55.9, Thing 15.0→25.0, FloDial 28.8→47.1. The paper reports a +46.6% relative gain for Llama-3-70B.
  - Conversations get shorter: GPT-4 on FloDial goes from 13.4 to 7.8 turns in successful games.
  - No models smaller than about 70B are tested.
  - Cost: depth-3 UoT uses about 9.2k tokens per question with GPT-4. A pruned variant uses about 4.7k and keeps most of the gain.
  - Source: [UoT HTML v3](https://arxiv.org/html/2402.03271v3)
- **BED-LLM, ICLR 2026** (Choudhury, Rainforth et al.). It frames questioning as sequential Bayesian experimental design and picks the question with maximum EIG. Averaged over setups, it improves success by +37.4 pp over direct prompting and more than doubles success in over half of the setups. — [arXiv 2508.21184 v3](https://arxiv.org/html/2508.21184v3); [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/87eb265e8898a7e245d61f01cea4d906-Abstract-Conference.html)
- BED-LLM 20Q success rates, Prompt-Only / Split / BED-LLM:

  | Set | Model | Prompt-Only | Split | BED-LLM |
  |---|---|---|---|---|
  | Animals | GPT-4o | 45 | 83 | 93 |
  | Animals | GPT-4o-mini | 44 | 78 | 88 |
  | Animals | Mistral-Large | 33 | 85 | 95 |
  | Animals | **Llama-3.1-8B** | 8 | 49 | 63 |
  | Celebrities | GPT-4o | 45 | 63 | 86 |
  | Things | GPT-4o | 34 | 40 | 64 |
  | Things | Llama-3.1-8B | 10 | 12 | 26 |

  Across the three datasets, Llama-3.1-8B reaches 63 / 58 / 26 and is the weakest model in every one. — [arXiv 2508.21184 v3](https://arxiv.org/html/2508.21184v3)
- BED-LLM ablations:
  - **Predictive entropy alone performs about the same as "Split"** and clearly below full EIG, because entropy can choose uninformative questions.
  - "ICL Beliefs" (the LLM tracks beliefs in context, without filtering) and "Implicit Maximization" (the LLM picks the best question without computing EIG) are both much worse.
  - Runtime for Qwen2.5-72B on Animals: BED-LLM 2h28m, Entropy 2h46m, Split 2h30m, Prompt-Only 26m.
  - Source: [arXiv 2508.21184 v3](https://arxiv.org/html/2508.21184v3)
- **Keh, Chiu & Fried, "Asking More Informative Questions for Grounded Retrieval", Findings of NAACL 2024.** This is the closest analogue to our image-retrieval setup.
  - Setting: MS-COCO candidate sets of 10 or 100 images. GPT-4 generates a pool of wh-questions from captions. A VQA model answers every question on every candidate image. The question with maximum EIG over the belief distribution is asked.
  - Self-play results, "hard" setting (k=10, same subject): polar yes/no EIG 0.69 accuracy / 3.60 turns; open wh- questions 0.81 / 2.74; open wh- questions with presupposition handling 0.83 / 2.46.
  - At k=100: polar 0.73 / 13.4 turns; open without presupposition handling 0.73 / 9.6; open with presupposition handling 0.83 / 3.8.
  - Human evaluation, hard setting: 0.68 → 0.73 accuracy.
  - Headline: +14% accuracy over prior state of the art and 48% more efficient games.
  - Source: [ar5iv 2311.08584](https://ar5iv.labs.arxiv.org/html/2311.08584)
- **Active Task Disambiguation (Kobalczyk et al., ICLR 2025).**
  - Method: samples candidate solutions, generates candidate questions, and estimates EIG minus a cost term from pseudo-answers. Evaluated on 20Q-style games and code generation.
  - Results: reported to beat implicit question generation and CoT. I did not see the numbers myself; the description comes from a secondhand review.
  - Source: [arXiv 2502.04485](https://arxiv.org/pdf/2502.04485)
- **Active Preference Inference (Piriyakulkij, Kuleshov, Ellis; NeurIPS 2023 FMDM workshop).**
  - Method: builds a probabilistic model whose conditional distributions come from prompting the LLM, and selects questions by expected entropy and expected model change.
  - Results: on simplified web shopping it beats a vanilla instruction-tuned LLM and ReAct with the same backbone while asking fewer questions. Inference cost is high.
  - Source: [arXiv 2312.12009](https://arxiv.org/pdf/2312.12009)
- **OPEN (Handa et al., 2024, "Bayesian Preference Elicitation with Language Models").**
  - Method: the LM proposes features and verbalizes queries, and a Bradley-Terry Bayesian model picks the most informative pairwise comparisons.
  - Results: in user studies it beats LM-only and BOED-only elicitation.
  - Source: [arXiv 2403.05534](https://arxiv.org/abs/2403.05534)
- **CLAM (Kuhn, Gal, Farquhar, 2022; ICML 2023 workshop).**
  - Method: the LM detects ambiguity, asks a clarifying question, and answers after clarification. Evaluation uses an LM user that is given privileged information.
  - Results: a summary reports +20.15 pp accuracy on ambiguous TriviaQA-derived questions. I took that figure from the summary, not the paper body.
  - Note: CLAM decides *whether* to ask. It does not do EIG-based selection.
  - Source: [arXiv 2212.07769](https://arxiv.org/abs/2212.07769v2)
- **Entity-Deduction Arena (Zhang, Lu, Jaitly; ACL 2024).**
  - Setup: 20 Questions with Yes/No/Maybe answers. GPT-4 beats other LLMs and humans.
  - Small models: Vicuna-7B/13B improve when trained on GPT-3.5 game demonstrations plus PPO from game-play. A third-party summary reports over 70% improvement for Vicuna-7B.
  - Repository README: GPT-4-0613 takes about 16.9 turns at 0.49, but the column label is unclear.
  - Source: [ACL 2024](https://aclanthology.org/2024.acl-long.82.pdf); [GitHub](https://github.com/apple/ml-entity-deduction-arena)
- **Mazzaccara et al., EMNLP 2024 Findings.**
  - Method: samples several questions per 20Q game from LLaMA-2-Chat-7B, pairs high-EIG with low-EIG questions, and trains with DPO.
  - Result: the model asks higher-EIG questions, including out of domain. The abstract gives no numbers.
  - Relevance: this is a way to train a *small* proposer instead of scoring at inference time.
  - Source: [arXiv 2406.17453](https://arxiv.org/abs/2406.17453)
- **Visual dialog, pre-LLM:**
  - **AQM (Lee, Heo, Zhang; NeurIPS 2018).** The questioner keeps an internal model of the answerer and picks, from candidate questions, the one with maximum information gain over candidate objects. GuessWhat?! accuracy is 63.63% after 3 turns and 78.72% after 10. A follow-up notes that it scales poorly to large hypothesis spaces. — [arXiv 1802.03881](https://arxiv.org/pdf/1802.03881v3.pdf)
  - **Shukla et al. (ACL 2019).** RL with a "Regularized Information Gain" reward, computed from the guesser's object distribution before and after each QA pair minus a question cost. The paper reports the best GuessWhat?! accuracy at the time. — [ACL P19-1646](https://aclanthology.org/P19-1646/)
- **Image-retrieval systems:**
  - **ChatIR (NeurIPS 2023)** gains +18% retrieval success over single-shot text-to-image retrieval. — [NeurIPS 2023](https://neurips.cc/virtual/2023/poster/71122)
  - **PlugIR (ACL 2024 Oral)** conditions questions on the current retrieval candidates and "mitigates noisy and redundant questions". It introduces the BRI metric. — [arXiv 2406.03411](https://arxiv.org/abs/2406.03411)

### Inferences
- The robust gains come from three things together: (a) an explicit hypothesis set, (b) explicit answer likelihoods per hypothesis, and (c) a full EIG estimate. BED-LLM's ablations suggest that predictive entropy over answers alone, which is what our agent computes, is the weaker variant. It roughly matches a simple "split" heuristic. That fits with our entropy agent only tying PlugIR.
- Our setup is closer to Keh et al. than to UoT or BED-LLM, because the hypotheses are real candidate images and the answers are grounded VQA outputs. In their results, most of the improvement came from (1) richer, open-ended questions from a larger pool and (2) presupposition/relevance handling. The selection criterion itself was not the main source.
- Small models are workable as questioners when EIG does the selection: Llama-3.1-8B goes from 8% to 63%. Absolute performance stays low on hard sets (Things 26%).

### Gaps
- I found no paper reporting EIG selection with sub-7B *VLM* answerers like BLIP-2 in text-to-image retrieval on VisDial/PlugIR benchmarks.
- I could not verify UoT results for small models (≤13B); the paper tests only models of about 70B and up.
- I did not retrieve the numeric tables for Kobalczyk et al., OPEN, Piriyakulkij et al., or Mazzaccara et al.
- "Q-learning in guesser" for GuessWhat?!: I did not locate the specific paper.

## Q2. How is the answer distribution estimated (LLM imagination vs grounded observation of candidates), and what is known about noise-robust selection?

### Takeaway
Most LLM-era methods *imagine* answers: an LLM decides which hypotheses would get "yes" (UoT), or an LLM gives the likelihood of each answer given a hypothesis (BED-LLM). Grounded estimation, where a VQA/VLM model answers the question on each actual candidate, appears mainly in visual guessing work (AQM, Keh et al.). Treatment of noise is thin. The most relevant finding is Keh et al.'s presupposition filter: they compute EIG only over candidates where the question applies, and model "No Answer" explicitly. Without it, VQA errors accumulate, especially with 100 candidates.

### Cited Findings
- **UoT.** An "Answerer Simulator" LLM partitions the current possibility set into disjoint yes/no subsets. EIG reduces to the binary entropy of p(yes). The reward is IG/(1+λ⁻¹|pA−pN|). In the closed-set setting the hypotheses are given; in the open-set setting the LLM generates and re-derives them from the history.
  - The authors list overlapping or partial answers as a limitation of the disjoint model.
  - Answerer reliability: the GPT-4 answerer was correct about 93–94% of the time on intermediate feedback, checked by humans.
  - Source: [UoT HTML](https://arxiv.org/html/2402.03271v3)
- **BED-LLM.** The LLM samples hypotheses at high temperature. Each one is kept only if the LLM's likelihood of every past answer stays above a threshold. The survivors are deduplicated, given a uniform prior, and carried over across turns while they remain consistent.
  - Likelihood: p_LLM(y | θ, x), taken from logits.
  - EIG estimator: Rao-Blackwellized, i.e. the entropy of the mean predictive distribution minus the mean conditional entropy.
  - Robustness: the method keeps its advantage when the questioner and answerer are different LLMs (a misspecification test). It has no explicit model of answerer noise.
  - Source: [arXiv 2508.21184 v3](https://arxiv.org/html/2508.21184v3)
- **BED-LLM sizes and filtering.** The ranking of candidate questions stabilizes at small hypothesis sets: with |Θ|=10 it matches the ranking at |Θ|=85. For 20Q it uses M=15 candidate questions and N≥15 hypotheses, resampling up to 3 times. In-context belief tracking alone tends to produce beliefs that are overconfident and inconsistent with the history. — [arXiv 2508.21184 v3](https://arxiv.org/html/2508.21184v3)
- **Keh et al., grounded estimation:**
  - Answering: ViLT-VQA computes P(answer | image, question) on every candidate. BLIP-VQA acts as the simulated user.
  - Relevance: the mean P(yes) over yes/no existence questions about the question's subjects. It reweights the response probabilities before EIG is computed.
  - "No Answer": modeled as P(r_null | image, q) = the mean "no" probability. A null answer therefore *upweights candidates that lack the subject* instead of being thrown away.
  - Belief update and stopping: Bayesian update; the game stops at belief > 0.8 or after 20 turns.
  - Ablation: handling presupposition only during belief updates gives correct beliefs but longer games (3.54 turns, some over 10). Handling it only during selection gives no gain.
  - Their response simulator ignores the other candidate images, and the answer vocabulary is limited (about 4k for ViLT).
  - Source: [ar5iv 2311.08584](https://ar5iv.labs.arxiv.org/html/2311.08584)
- **AQM.** The questioner keeps an approximate answerer model and computes information gain over candidate objects and answers. This is grounded, but in a learned model of the answerer, not the real one. — [arXiv 1802.03881](https://arxiv.org/pdf/1802.03881v3.pdf)
- **Active Task Disambiguation.** Answers are pseudo-answers produced by an LLM for each sampled candidate solution (imagined). — [arXiv 2502.04485](https://arxiv.org/pdf/2502.04485)
- **Conformal Information Pursuit (arXiv 2507.03279).** Argues for conformal prediction sets in place of conditional entropy as a more robust, distribution-free uncertainty measure for sequential querying. I did not confirm whether it models wrong answers. — [arXiv 2507.03279](https://web3.arxiv.org/pdf/2507.03279)

### Inferences
- Our approach (a VLM answering on the top-20 images) is the "grounded" family, as in Keh et al. Their main lesson applies directly: **a 43% non-answer rate means unhandled presupposition/irrelevance.**
  - Handling it in the scorer: weight each candidate's answer distribution by a relevance probability, and treat "no answer / not applicable" as an informative outcome.
  - Handling it in the belief: when the real user answer is null, update toward candidates that lack the subject.
  - Asking questions whose presuppositions fail on many candidates makes plain entropy look high for spurious reasons.
- Answer entropy over the top-20 measures H(answer) only. Full EIG is H(answer) − E_candidate[H(answer | candidate)]. Using soft VQA probabilities per image, instead of one argmax answer per image, would penalize questions the VLM is unsure about on each image. Those questions inflate plain entropy without being informative, which matches BED-LLM's finding that entropy-only selection underperforms.
- Answerer noise could be modeled cheaply by adding a symmetric confusion/"lie" probability ε to P(r | candidate) before the Bayes update, so one wrong answer cannot eliminate the target. No surveyed LLM paper evaluates this; it is a design suggestion.

### Gaps
- I found no LLM-era study that systematically varies answerer error rates and measures noise-robust selection, such as Rényi–Ulam "20 questions with lies" adapted to LLMs.
- I found no direct comparison of grounded VLM answer simulation against LLM-imagined answers from captions on the same image-retrieval benchmark.

## Q3. How do methods avoid repeated or already-answered questions?

### Takeaway
Mostly implicitly. A repeated question has near-zero EIG once the hypothesis set or belief has been conditioned on its answer. Explicit filters exist in retrieval systems: LLM answerability checks (DIR-TIR's "Uncertain" filter) and PlugIR's redundancy mitigation.

### Cited Findings
- BED-LLM does not explicitly address repeats. Hypotheses are filtered to stay consistent with all past QA pairs, and QA pairs are placed in reverse order in the prompt to keep recent constraints prominent. Questions already answered then split the surviving hypotheses poorly. — [arXiv 2508.21184 v3](https://arxiv.org/html/2508.21184v3)
- UoT does not address repeated questions explicitly; it relies on the shrinking possibility set. — [UoT HTML](https://arxiv.org/html/2402.03271v3)
- DIR-TIR (arXiv 2511.14449, 2025) prompts an LLM to output "Uncertain" when a question's answer cannot be determined from the description and dialogue so far, and keeps only those questions. It also clusters generated images and uses entropy to pick representatives per cluster. — [DIR-TIR](https://arxiv.org/html/2511.14449v1)
- ChatIR and PlugIR condition question generation on the current retrieval candidates to produce non-redundant questions. PlugIR claims to mitigate "noisy and redundant questions". — [ChatIR](https://neurips.cc/virtual/2023/poster/71122); [PlugIR](https://arxiv.org/abs/2406.03411)

### Inferences
- In a grounded image setup, an already-answered attribute should show low *conditional* EIG if the belief over the top-20 has been updated with past answers. If our scorer uses uniform weights over the current top-20 retrieval list instead of a belief updated by past answers, repeats can still score high. Keeping a posterior over candidates (Keh et al. style) fixes that structurally.
- With only about 2.4 distinct factual candidates per round, the bottleneck is the size and diversity of the proposal pool, not the scorer. Keh et al. used 3–7 questions per caption across all candidate captions, and BED-LLM used M=15.

### Gaps
- I could not verify PlugIR's exact redundancy-filter mechanism from the abstract; check the full paper.
- I found no quantitative repeat-rate statistics in any surveyed paper.

## Q4. Do methods combine multiple proposers with a single information-gain scorer?

### Takeaway
The dominant pattern is "generate a pool, then score with one EIG function". The pool usually comes from one LLM, sampled at high temperature, sometimes in two modes (BED-LLM's conditional plus unconditional generation). I found no paper that explicitly ensembles heterogeneous proposers, such as different LLMs or caption-derived versus image-derived generators, under a single scorer, though the architecture supports it directly.

### Cited Findings
- BED-LLM has two proposal strategies. *Unconditional* generation conditions on the history only. *Conditional* generation conditions on the hypothesis pool and asks for questions that split it evenly; the method falls back to unconditional when too few hypotheses remain. Conditional proposals work well for discrete spaces but can overfit the hypothesis pool and do worse on overlapping preference hypotheses. — [arXiv 2508.21184 v3](https://arxiv.org/html/2508.21184v3)
- Keh et al.: the question pool comes from GPT-4 turning each candidate image's caption into 3–7 wh-questions (about 4.75 on average), then one EIG scorer with VQA answers. In effect, each candidate image proposes questions. — [ar5iv 2311.08584](https://ar5iv.labs.arxiv.org/html/2311.08584)
- OPEN: the LM proposes features and verbalizes questions, and a separate Bayesian (Bradley-Terry) model scores and selects. — [arXiv 2403.05534](https://arxiv.org/abs/2403.05534)
- AQM: a candidate-question set (from a generator or the training set) is scored by an explicit information-gain computation. — [arXiv 1802.03881](https://arxiv.org/pdf/1802.03881v3.pdf)
- Mazzaccara et al. go the other way and distill EIG into the proposer via DPO on a 7B model. — [arXiv 2406.17453](https://arxiv.org/abs/2406.17453)

### Inferences
- Pooling questions from several proposers is a natural, low-risk extension, because the EIG scorer is proposer-agnostic. Possible sources: an LLM conditioned on top-k captions, per-image question generation as in Keh et al., the PlugIR questioner, and templated attribute questions (color, count, location).
- Given our 2.4-question pool, more and more diverse proposals plus relevance-weighted full EIG over a belief-updated top-k is the change most supported by the literature.
- Open wh- questions beat polar yes/no in Keh et al., but only once presupposition errors were handled.

### Gaps
- I found no published ablation on proposer diversity (one versus several proposers) under a fixed EIG scorer.
