# Multi-Agent LLM Methods: What Actually Works (2023–2026), with a Focus on Small Open Models

Scope: debate (Du et al. 2023, Liang et al. 2023), role-specialized agents, critique/revise, self-consistency (SC) and universal SC (USC), mixture-of-agents (MoA), generator–verifier, voting, and multi-searcher agentic RAG. Includes the skeptical literature and results for 3–8B models. Planned setup: a single text model (Qwen3-4B-Instruct) for every text agent, possibly with Qwen2.5-VL-3B/7B for vision.

Note on sourcing: items marked "(recalled; verify)" come from my prior knowledge of the paper. I did not re-fetch them in this session, so check the numbers before quoting them. Everything else was confirmed from the paper page or abstract during this session.

---

## Q1. When does a multi-agent setup beat a single agent at equal compute, and which ingredients matter?

### Takeaway
At equal compute, the main benefit of multi-agent debate is voting or ensembling. Plain majority voting or self-consistency over independent samples matches or beats debate in most controlled comparisons, including with 7–8B models. Gains beyond voting appear when agents get different information (different chunks, tools, or searches), when a verifier provides a grounded signal (execution, retrieval, ground-truth-like checks), or when the models are genuinely heterogeneous. Persona diversity on the same model adds little, and its effect varies by task.

### Cited Findings
**The original positive results**
- Du et al., "Improving Factuality and Reasoning through Multiagent Debate" (arXiv May 2023; ICML 2024). Three ChatGPT agents debate for two rounds. Reported gains over a single agent on arithmetic, GSM8K, MMLU, chess-move validity and biography factuality: arithmetic about 67→82, GSM8K about 77→85, MMLU about 64→71 (recalled; verify). The paper compares against a single agent, not against SC with the same number of samples. — [arXiv 2305.14325](https://arxiv.org/abs/2305.14325)
- Liang et al., "Encouraging Divergent Thinking … through Multi-Agent Debate" (MAD; arXiv May 2023; EMNLP 2024). The paper names the "Degeneration-of-Thought" problem: a model that self-reflects becomes overconfident and stops generating new ideas. MAD uses an affirmative debater, a negative debater and a judge. It helps on counter-intuitive arithmetic and commonsense machine translation. The paper also reports that an "adaptive break" and a moderate level of "tit-for-tat" are needed, and that results are sensitive to these settings (recalled; verify). — [arXiv 2305.19118](https://arxiv.org/abs/2305.19118)

**Controlled skeptical studies**
- Smit et al., "Should we be going MAD? A Look at Multi-Agent Debate Strategies for LLMs" (ICML 2024). With their original implementations, MAD protocols do not beat other ensembling methods such as Medprompt and self-consistency on medical MCQ (Med-PaLM2 evaluation protocol). MAD is more sensitive to hyperparameters. Tuning the "agreement intensity" (a prompt telling agents to agree X% of the time) moved Multi-Persona from the worst protocol to the best. — [ICML 2024 / PMLR](https://proceedings.mlr.press/v235/smit24a.html); [arXiv 2311.17371](https://arxiv.org/html/2311.17371v3)
- Choi, Zhu & Li, "Debate or Vote: Which Yields Better Decisions in Multi-Agent LLMs?" (NeurIPS 2025). Setup: 5 agents, 2–5 rounds, seven benchmarks. Majority voting with no debate performs on par with multi-agent debate (MAD) in most cases. Theory: debate makes the agents' belief in the correct answer a **martingale**, so debate alone does not raise expected correctness. Average accuracy:
  - **Qwen2.5-7B-Instruct:** single agent 0.7205, **majority vote 0.7691**, best MAD (decentralized, T=2) 0.7377, other MAD variants about 0.655–0.733.
  - **Llama-3.1-8B:** single agent 0.6203, **vote 0.7242**, best MAD 0.6990.
  - **Qwen2.5-32B:** GSM8K vote 0.9433 vs MAD 0.9400.
  - Interventions on Qwen-7B: vanilla MAD 0.7332; "MAD-Conformist" (keep the majority answer) 0.7625; "MAD-Follower" 0.7629; MAD-Oracle (uses ground truth) 0.8236. Debate helps only when the updates are biased toward correction.
  - Heterogeneous personas mostly matched voting. The exception was MMLU Professional Medicine (0.8419 MAD vs 0.8235 vote). — [arXiv 2508.17536](https://arxiv.org/html/2508.17536v2); [NeurIPS 2025 poster](https://neurips.cc/virtual/2025/poster/116557)
- Zhang et al., "If Multi-Agent Debate is the Answer, What is the Question?", retitled "Stop Overvaluing Multi-Agent Debate — We Must Rethink Evaluation and Embrace Model Heterogeneity" (arXiv Feb 2025). They tested 5 MAD methods on 9 benchmarks with 4 base models. MAD often fails to beat chain-of-thought (CoT) and SC, even when it uses much more inference compute. The authors call **model heterogeneity** a "universal antidote" that consistently improves MAD frameworks. — [arXiv 2502.08788](https://arxiv.org/html/2502.08788v3)
- Huang et al., "Large Language Models Cannot Self-Correct Reasoning Yet" (ICLR 2024). Intrinsic self-correction without external feedback often lowers reasoning accuracy. With the number of responses held equal, multi-agent debate does no better than self-consistency, so its gains come from ensembling rather than critique (recalled; verify exact numbers). — [arXiv 2310.01798](https://arxiv.org/abs/2310.01798)
- Wu, Li & Li, "Can LLM Agents Really Debate? A Controlled Study of MAD in Logical Reasoning" (arXiv Nov 2025). Knight–Knave–Spy puzzles with verifiable ground truth. Six factors were varied: team size, composition, confidence visibility, order, depth and difficulty. **Intrinsic reasoning strength and group diversity** drive debate success. Structural settings such as order or confidence visibility give limited gains. Majority pressure suppresses independent correction, and effective teams are those able to overturn an incorrect consensus. — [arXiv 2511.07784](https://arxiv.org/abs/2511.07784v1)

**Voting / sampling baselines (these set the bar)**
- Li et al., "More Agents Is All You Need" (TMLR 2024). Sampling-and-voting ("Agent Forest") performance scales with the number of agents. At 15–20 agents, Llama2-70B and GPT-3.5 match stronger counterparts. Gains are **larger for weaker models and harder tasks**, but shrink beyond a difficulty threshold. The method is compatible with CoT and with debate. — [arXiv 2402.05120](https://arxiv.org/pdf/2402.05120)
- Universal Self-Consistency (Chen et al., arXiv Nov 2023). The LLM itself selects the most consistent answer among N samples. This extends SC to free-form outputs such as summarization and open QA where exact-match voting is impossible. It matches standard SC on math (recalled; verify numbers). — [arXiv 2311.17311](https://arxiv.org/abs/2311.17311)

**Mixture-of-Agents**
- Li, Lin, Xia & Jin, "Rethinking Mixture-of-Agents: Is Mixing Different LLMs Beneficial?" (arXiv Feb 2025). **Self-MoA** aggregates many samples from the *single best* model and beats mixed-model MoA:
  - +6.6% on AlpacaEval 2.0;
  - +3.8% average across MMLU, CRUX and MATH.
  - MoA quality is sensitive to the quality of each proposer. Mixing in weaker models lowers average quality.
  - Self-MoA-Seq aggregates outputs over rounds, with results comparable to aggregating everything at once. — [arXiv 2502.00674](https://arxiv.org/pdf/2502.00674)

**Heterogeneity**
- A-HMAD (J. King Saud Univ. 2025) reports 4–6% absolute gains over standard debate and more than 30% fewer factual errors on biographies. Heterogeneity is confounded with routing and a learned consensus module in this design. — [Springer](https://link.springer.com/10.1007/s44443-025-00353-3)
- ARMOR-MAD (arXiv preprint, Jun 2026) concludes that "genuine model heterogeneity and agreement-based control" are both important. — [arXiv 2606.13197](https://arxiv.org/abs/2606.13197)
- Contradicting evidence: Wynn et al. find that debate can *degrade* performance, notably with heterogeneous agents. — [arXiv 2509.05396](https://arxiv.org/html/2509.05396v2)

### Inferences
- At equal sample count, the baseline any multi-agent design must beat is **N independent samples plus majority vote (or USC for free-form outputs)**. Most debate papers before 2024 did not use this baseline.
- The ingredients ranked by evidence:
  1. **voting / aggregation** — strong;
  2. **different information or grounded signals** — strong where tested (see Q3);
  3. **model heterogeneity** — moderate, with mixed evidence;
  4. **persona diversity on one model** — weak and task-dependent;
  5. **debate protocol details** (order, rounds, confidence display) — weak.
- With one model (Qwen3-4B) for every text agent, "heterogeneity" is not available. Diversity must come from **inputs**: different candidate images, different retrieval views, different tools or captions.
- Debate should be biased toward keeping the majority answer ("conformist") or tied to a verifier. Open-ended debate between same-model peers should be avoided.

### Gaps
- I found no controlled, equal-compute study that isolates model heterogeneity against a same-model baseline. The Wynn et al. and A-HMAD results point in opposite directions.
- I did not re-verify the exact Du et al., Liang et al., USC and Huang et al. table numbers in this session.

---

## Q2. Does peer critique help small models, or does it cause conformity and degradation?

### Takeaway
For 7–8B models, peer critique and homogeneous debate mostly cause **conformity**: agents abandon correct answers. Debate is no better than isolated self-correction or voting, at 2–3× the token cost. Self-critique by a small model without an external signal also tends to hurt. Critique helps small models only when the verifier is strong or grounded: a tool, execution, retrieval, or a stronger or trained verifier.

### Cited Findings
- **"The Cost of Consensus"** (Bertalanič & Fortuna, arXiv 2605.00914, 2026). Teams of 10 identical agents debated for 3 rounds, using Qwen2.5-7B, Llama-3.1-8B and Ministral-3-8B on GSM-Hard and MMLU-Hard.
  - **Accuracy at round 3 (debate vs isolated self-correction):**
    - Qwen GSM-Hard: 58.8 vs 61.0
    - Ministral GSM-Hard: **20.7 vs 48.3** (debate fell below zero-shot at 24.7)
    - Qwen MMLU-Hard: 60.7 vs 66.7
    - Ministral MMLU-Hard: 62.0 vs 65.3
    - Llama MMLU-Hard: 45.0 vs 47.7
  - **A noise control (unrelated reasoning traces) often matched or beat real peer debate.**
  - **Conformity measures:**
    - Modal sycophancy (adopting the majority peer answer) reached up to 85.5%.
    - The vulnerability rate (correct agents switching to wrong answers) reached up to 70.0%.
    - The oracle gap (a correct answer was present in the team but not selected) reached up to 32.3 points.
    - Sycophancy is already high with just 2 peers, and raising temperature to 0.7 does not fix it.
  - **Cost:** debate used 2.1–3.4× the tokens of self-correction, mostly prompt tokens that grow with agents × peers.
  - The authors frame these results as a lower bound for *unguided, homogeneous* debate. — [arXiv 2605.00914](https://arxiv.org/html/2605.00914)
- **"Debate or Vote"** (NeurIPS 2025). For Qwen2.5-7B and Llama-3.1-8B, voting beats every MAD variant on average (numbers in Q1). A "conformist" variant that keeps the majority answer recovers most of the gap. — [arXiv 2508.17536](https://arxiv.org/html/2508.17536v2)
- **Wynn, Satija & Hadfield, "Talk Isn't Always Cheap"** (ICML 2025 MAS Workshop). Debate can lower accuracy over rounds even when stronger models outnumber weaker ones. Models flip from correct to incorrect answers to match their peers, with sycophancy and social conformity as contributing factors. — [arXiv 2509.05396](https://arxiv.org/abs/2509.05396)
- **Choi, Zhu & Li, "When Identity Skews Debate"** (arXiv Oct 2025). Sycophancy toward peers is far more common than self-bias. **Anonymizing responses** reduced Qwen-32B's conformity–obstinacy gap on MMLU from 0.608 to 0.024. — [arXiv 2510.07517](https://arxiv.org/html/2510.07517v3)
- **"Peacemaker or Troublemaker: How Sycophancy Shapes MAD"** (arXiv Sep 2025). Sycophancy limits debate performance. Decentralized debates can exceed single-agent accuracy but are vulnerable to consensus collapse. — [arXiv 2509.23055](https://arxiv.org/pdf/2509.23055)
- **Group conformity across model sizes** (arXiv 2506.01332, Jun 2025). This study measures conformity when large and small models are mixed. I saw only a secondary review, so it is unverified. — [review](https://www.themoonlight.io/review/an-empirical-study-of-group-conformity-in-multi-agent-systems)
- **SCORE, "Small Language Models Need Strong Verifiers to Self-Correct Reasoning"** (Findings of ACL 2024; LLaMA-2-13B-chat, Gemma-7B-it).
  - Prompting-only self-correction performs *worse than the initial answer*.
  - Self-correction with a weak, self-trained verifier struggles.
  - With a strong (GPT-4) verifier, average gains were about +14.6%. A secondary review reports about +8.3 for Gemma-7B. — [arXiv 2404.17140](https://arxiv.org/html/2404.17140v2); [ACL Findings](https://aclanthology.org/2024.findings-acl.924.pdf)
- **CRITIC** (Gou et al., ICLR 2024; LLaMA-2 7B/13B/70B). Critique-and-revise without external feedback gives small gains or none and can hurt. **Tool-grounded critique** (search engine, code interpreter) gives consistent gains. — [arXiv 2305.11738](https://arxiv.org/pdf/2305.11738)
- **Vision models:** Lin et al. (arXiv 2407.20505) report that only Gemini-Pro-Vision and GPT-4o could sustain multimodal debate. Most open-source MLLMs were "too easily swayed" to hold a position across rounds. — [arXiv 2407.20505](https://arxiv.org/pdf/2407.20505)

### Inferences
- A same-model Qwen3-4B "critic" agent reviewing another Qwen3-4B agent's question or answer, with no new information, is likely to be neutral or negative. Expect agreement cascades.
- Useful mitigations reported in the literature:
  - **independent generation followed by voting** (no peer exposure before voting);
  - **anonymization** of peer responses;
  - "conformist" or majority-preserving update rules;
  - early stopping on agreement;
  - most importantly, **grounding critique in an external signal**. In this project, that signal is the BLIP retrieval ranks or similarity scores of the target and candidate images, or a VLM's answer about an actual retrieved image.
- Qwen2.5-VL-3B/7B as a debating "judge" is risky given the Lin et al. finding. It is better used as an *observer* that answers concrete questions about specific images.

### Gaps
- I found no study using Qwen3-4B (or any model at or below 4B) specifically in multi-agent debate. The closest data points are 7–8B (Qwen2.5-7B, Llama-3.1-8B, Ministral-8B).
- The group-conformity paper (2506.01332) was seen only through a secondary review.

---

## Q3. Which designs give agents genuinely different information, and what gains do they show?

### Takeaway
The clearest multi-agent wins come from splitting the *information* or *observation*:
- different context chunks (Chain-of-Agents: up to +10%);
- parallel sub-query searchers under a planner (MindSearch);
- pipeline roles jointly optimized on a shared task reward (MMOA-RAG: about +1–3 points over strong RAG baselines with Llama-3-8B);
- tool-grounded critics (CRITIC).

These designs avoid the conformity problem because agents contribute evidence the others cannot see, rather than opinions about the same input.

### Cited Findings
- **Chain-of-Agents** (Zhang et al., NeurIPS 2024). Worker agents each read a different chunk of the long context and pass evidence forward sequentially. A manager agent writes the answer. Results:
  - up to 10% over RAG, full-context and other multi-agent baselines on QA, summarization and code;
  - text-bison +13.30% on NarrativeQA and +10.22% on MuSiQue.
  - Independent (non-communicating) workers fail on multi-hop questions, so the order of information flow matters. — [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ee71a4b14ec26710b39ee6be113d7750-Abstract.html); [Google Research blog](https://research.google/blog/chain-of-agents-large-language-models-collaborating-on-long-context-tasks/)
- **MMOA-RAG** (Chen et al., arXiv Jan 2025; NeurIPS 2025). Query rewriter, document selector and answer generator are treated as cooperative agents trained with MAPPO on a shared answer-F1 reward. Llama-3-8B-Instruct was used on HotpotQA, 2WikiMultihopQA and AmbigQA, with gains of about +1.1 to +2.7 points over the best baseline (extracted from Table 1; verify). — [arXiv 2501.15228](https://arxiv.org/html/2501.15228v2)
- **MindSearch** (Chen et al., arXiv Jul 2024; ICLR 2025). A WebPlanner breaks the query into a graph of sub-questions. Several WebSearcher agents each issue their own searches and return summaries. Human evaluators preferred its answers over ChatGPT-Web and Perplexity Pro (recalled; verify). — [arXiv 2407.20183](https://arxiv.org/abs/2407.20183)
- **CRITIC** (ICLR 2024). A critic grounded in tool feedback (search or code execution) gives consistent improvement. A critic without tools does not. — [arXiv 2305.11738](https://arxiv.org/pdf/2305.11738)
- **Self-MoA** contrast: diversity from *different models* helped less than more samples from the best model. This suggests that "diversity" without new information mostly adds noise. — [arXiv 2502.00674](https://arxiv.org/pdf/2502.00674)
- **"The Cost of Consensus"**: unrelated reasoning traces ("noise control") matched real peer content. In homogeneous debate, peers add no information. — [arXiv 2605.00914](https://arxiv.org/html/2605.00914)

### Inferences
- For one shared Qwen3-4B, the best multi-agent design gives each agent a **different observation** and then aggregates. In interactive image retrieval, possible splits include:
  - agents that each see captions of a different top-k slice or cluster of the BLIP ranking;
  - agents that query different retrieval views (whole dialogue vs latest answer vs paraphrase);
  - a VLM observer that inspects actual candidate images.
- The final choice (which question to ask, which reformulation to use) should then be made by **voting, or by a grounded score** such as expected rank change or BLIP similarity of the candidates. It should not come from discussion between agents.
- Sequential evidence passing (Chain-of-Agents style) beats fully independent workers when evidence must be combined.

### Gaps
- Equal-compute comparisons of "information-split" multi-agent designs against single-agent SC with the same total context are rare. Chain-of-Agents compares against RAG and full-context, not against SC at equal token budget.
- I did not verify the MindSearch numbers this session.

---

## Q4. Multi-agent methods applied to retrieval, question asking, or multimodal tasks

### Takeaway
Multi-agent RAG (MMOA-RAG, MindSearch) and multimodal debate (hallucination mitigation, WISE, MUG, CEDA) exist and report gains. However:
- multimodal debate gains depend on strong (often proprietary) VLMs;
- the most robust multimodal variants use counterfactual or grounded checks rather than free debate.

For interactive text-to-image retrieval, recent systems (DIR-TIR, SherlockLLM, ChatIR lineage) use cooperating *modules* (questioner, refiner, generator). I found no true multi-agent debate system for this task.

### Cited Findings
- **Lin et al., "Interpreting and Mitigating Hallucination in MLLMs through Multi-agent Debate"** (arXiv Jul 2024). Self-reflection plus debate, with a judge resolving non-convergence. The method can locate which image region caused a hallucination. Only Gemini-Pro-Vision and GPT-4o debated reliably, while open MLLMs were too easily swayed. — [arXiv 2407.20505](https://arxiv.org/pdf/2407.20505)
- **WISE** (arXiv Dec 2025). Heterogeneous LLM and MLLM "Solvers" and "Reflectors" under an orchestrator, with answers aggregated across rounds by a modified Dawid–Skene algorithm. Reports +2–7% accuracy over prior multimodal MAD. — [arXiv 2512.02405](https://arxiv.org/pdf/2512.02405)
- **MUG, "Multi-agent Undercover Gaming"** (arXiv Nov 2025). Detects hallucinating "undercover" agents using counterfactual tests on modified reference images. This addresses MAD's assumption that every agent is rational. — [papers.cool 2511.11182](https://papers.cool/arxiv/2511.11182)
- **CEDA** (NeurIPS 2025). Cross-modal debate agents for hallucination *detection*, with interpretable traces (abstract only). — [NeurIPS 2025](https://neurips.cc/virtual/2025/127997)
- **Yu, Jalaian & Bastian** (AAAI Symposium 2024). Post-hoc LVLM hallucination mitigation combining self-correction, external tool feedback and debate. — [AAAI-SS](https://ojs.aaai.org/index.php/AAAI-SS/article/view/31780)
- **DIR-TIR** (arXiv Nov 2025). A "Dialog Refiner" asks users questions, and an "Image Refiner" finds gaps between generated images and user intent. Together they iteratively refine text-to-image retrieval. — [arXiv 2511.14449](https://arxiv.org/abs/2511.14449v1)
- **SherlockLLM** (arXiv Oct 2025). An interactive retrieval agent whose questioning policy is trained with reinforcement learning; caption-guided for images. — [arXiv 2510.18659](https://arxiv.org/pdf/2510.18659)
- **ChatIR** (NeurIPS 2023). LLM questioner, over 78% success retrieving from 50K images after 5 rounds. — [liner review](https://liner.com/review/chatting-makes-perfect-chatbased-image-retrieval)
- **MMOA-RAG and MindSearch** (see Q3): multi-agent retrieval with role splits and multiple searchers.

### Inferences
- In this setting, the closest analog that works is "planner + several searchers + aggregator" (MindSearch) or "jointly rewarded pipeline roles" (MMOA-RAG). It is not debate.
- For PlugIR-style questioning with Qwen3-4B, a promising design:
  1. several questioner agents, each conditioned on a different candidate subset or retrieval view, propose questions independently;
  2. the question is selected by a grounded criterion (for example, expected split of the BLIP candidate set or entropy reduction) or by majority vote, rather than by a critic agent's opinion.
- The retriever stays BLIP, so results remain comparable to PlugIR.
- Qwen2.5-VL is best used as a grounded observer that describes or verifies specific candidates, given evidence that small open VLMs are easily swayed in debate.

### Gaps
- I found no published multi-agent *debate* applied to interactive image retrieval or question selection.
- I found no multimodal-debate results specifically for Qwen2.5-VL-3B/7B.
- The numbers for WISE, CEDA and MUG come from abstracts only.
