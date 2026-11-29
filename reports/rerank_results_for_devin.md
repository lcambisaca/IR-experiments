# Vision rerank on the Qwen-user PlugIR baseline: Bilal's results (as of 2026-11-27)

**Short version**
- **My 160 targets (151–310, 3B user):** reranking every round raises final Hits@10 from **91.9 to 95.6** (+3.8, 95% range +0.6 to +7.5; 7 gained, 1 lost). Round 0 only gives +0.6 (1 gained, 0 lost), which matches your result.
- **Your 119 chats (31–150, 7B user), my 3B judge reading the dialogue:** **0 targets lost** at every depth. Targets are found earlier (Hits@10 at R1 +4.3, from +0.9 to +8.5; mean first-hit round 0.90 → 0.67). The 3B judge with the caption only loses 1 target and lowers Hits@1, so most of the difference from your losses comes from the judge model, and the dialogue input adds precision.
- **Different-family judge (Idefics3-8B) on my 160 targets:** the same final Hits@10 as the Qwen judge (94.4 vs 94.4, difference 0.0 from −2.5 to +2.5), 0 lost. The gain does not come from the judge and the user sharing a model family. Idefics3 is lenient, though, and does not improve Hits@1.

## 1. Setup and how it differs from yours

| | Yours (targets 31–150) | Mine (targets 151–310) |
|---|---|---|
| Questioner / retriever | Qwen3-4B-Instruct-2507 / BLIP `blip-itm-large-coco`, 50k images | same |
| Simulated user | Qwen2.5-VL-**7B** (Ollama `qwen2.5vl:7b`) | Qwen2.5-VL-**3B** (HF, `--answerer qwen_vl`) |
| Reranker model | Qwen2.5-VL-7B (same model as the user) | Qwen2.5-VL-3B (same model as the user) |
| What the reranker reads | caption only, or caption + extracted facts | caption + the raw Q/A dialogue so far (never PlugIR's rewritten query) |
| Reranker output | score 0–100; below 5 = reject | one word: accept / partial / reject (read from the next-token probabilities) |
| Reorder rule | accepted ahead of rejected, BLIP order inside each group | accepted photos first, BLIP order inside each group (partial counts as not accepted) |
| Depth | BLIP top 30 | BLIP top 20 or top 50 |
| Plain PlugIR, final Hits@10 | **99.2** | **91.9** |

Metrics are the same in both setups:
- **Hits@k:** cumulative; the target counts as found once it appears in the top k at any round up to t. Your "stop at first top-10 hit" gives the same Hits@10.
- **Paired 95% bootstrap ranges** over targets (4,000 resamples here).
- Every result is **offline on saved chats**: a reranked list doesn't change later questions.

## 2. Results, 160 targets (151–250 = 100, 251–310 = 60)

Hits@10 (%):

| Arm | R0 | R1 | R2 | R3 | R5 | R10 | Gained / lost vs plain |
|---|---:|---:|---:|---:|---:|---:|---|
| Plain PlugIR (Qwen 3B user) | 75.0 | 78.8 | 85.6 | 86.2 | 88.1 | **91.9** | |
| Rerank every round, top 20 | 76.2 | 81.2 | 87.5 | 90.6 | 91.2 | 94.4 | 5 / 1 |
| Rerank every round, top 50 | 76.9 | 82.5 | 88.1 | 93.1 | 93.8 | **95.6** | 7 / 1 |
| Rerank round 0 only, top 50 | 76.9 | 81.9 | 88.1 | 88.8 | 89.4 | 92.5 | 1 / 0 |
| Rerank rounds 3–10 only, top 50 (chosen after seeing results) | 75.0 | 78.8 | 85.6 | 90.0 | 91.9 | 95.6 | 6 / 0 |

Hits@1 (%):

| Arm | R0 | R1 | R3 | R10 |
|---|---:|---:|---:|---:|
| Plain PlugIR | 44.4 | 53.8 | 66.2 | 78.8 |
| Rerank every round, top 50 | 47.5 | 56.9 | 69.4 | 80.6 |
| Rerank round 0 only, top 50 | 47.5 | 56.9 | 69.4 | 80.0 |

Paired differences, top 50 every round minus plain (95% range):

| | R0 | R2 | R5 | R10 |
|---|---|---|---|---|
| Hits@10 | +1.9 (−1.9, +6.2) | +2.5 (−1.2, +6.2) | **+5.6 (+1.9, +10.0)** | **+3.8 (+0.6, +7.5)** |
| Hits@1 | +3.1 (0.0, +6.2) | +0.6 (−3.8, +5.0) | +2.5 (−1.2, +6.2) | +1.9 (−1.2, +5.0) |

Other details:
- **By batch:** 151–250 goes 93 → 96 and 251–310 goes 90 → 95 (top 50, R10); the same direction in both.
- **Judge behaviour:** the judge accepts the true target 83–89% of the time from round 3 on (85% at R0, 68–71% at R1–R2), and accepts 28% of wrong photos. Target acceptance does not drop in later rounds. This differs from your facts variant (92% → 43%), probably because the judge reads the raw Q/A, not extracted facts.
- Figure: `results/figures/qwen_user_160.png` (Hits@10 solid, Hits@1 dashed). Target list: `results/figures/qwen_user_160_targets.csv`.

![Hits@10 and Hits@1 by round, 160 targets](../results/figures/qwen_user_160.png)

## 3. How this fits with your results

- **Round 0 only:** we agree. It gives a small gain and loses no targets (yours 99.2 → 100, 0 lost; mine 91.9 → 92.5, 0 lost; Hits@1 at R0 +3 in both).
- **Early rounds:** we agree. Reranking every round finds targets sooner (yours +4.2 at R1 with caption + facts; mine +3.7 at R1 and +6.9 at R3 with top 50).
- **Final round:** we differ (yours −0.8 with caption + facts and −3.4 with caption only; mine +3.8). Likely reasons:
  1. **Headroom.** Your plain baseline finds 118 of 119 targets by R10, so the most any reranker can add there is +0.8. Mine misses 13 of 160, so there is room to gain.
  2. **Judge input.** My judge reads the raw dialogue and its target acceptance stays at about 85%. Caption-only can't use the dialogue at all, and extracted facts got noisy in later rounds.
  3. **Different targets, user and judge**, so these numbers aren't paired comparisons.

## 3b. Run A result: my 3B judge on your chats (targets 31–150, 7B user), same metrics as yours

117 of 119 targets: the 5-hour time cap stopped the run with the last 2 unfinished. Plain PlugIR here is 98.3 at R10, against your 99.2 on 119. The BLIP ranks I recomputed differ from yours in 6 of about 1,300 rounds (GPU numeric noise, as you saw), and 2 targets are missing.

Hits@10 (%), as you suggested: R1–R5 are the main results and R10 is a check for losses only:

| Arm | R0 | R1 | R2 | R3 | R5 | R10 | Mean first-hit round | Gained / lost at R10 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Plain PlugIR | 70.1 | 82.9 | 89.7 | 92.3 | 94.9 | 98.3 | 0.90 | |
| Every round, top 20 | 71.8 | **87.2** | 91.5 | 94.9 | 96.6 | 99.1 | 0.72 | 1 / **0** |
| Every round, top 30 (your depth) | 71.8 | 86.3 | 91.5 | 94.9 | 96.6 | 99.1 | 0.72 | 1 / **0** |
| Every round, top 50 | 74.4 | 85.5 | 91.5 | 94.9 | **97.4** | 99.1 | **0.67** | 1 / **0** |
| Round 0 only, top 50 | 74.4 | 84.6 | 90.6 | 93.2 | 95.7 | 99.1 | 0.76 | 1 / 0 |
| Rounds 1–10 only, top 50 | 70.1 | 84.6 | 90.6 | 94.0 | 97.4 | 99.1 | 0.74 | 1 / 0 |

Paired differences vs plain (95% range):
- Top 20, Hits@10: R1 **+4.3 (+0.9, +8.5)**, R3 +2.6 (0.0, +6.0), R5 +1.7 (0.0, +4.3).
- Top 50, Hits@10: R0 +4.3 (0.0, +8.5), R5 +2.6 (0.0, +6.0).
- Hits@1, every round: R10 +1.7 (0.0, +4.3). In the figure the Hits@1 gap is largest at R2–R4 (about +5).

Diagnostics:
- **Acceptance by round** (3B judge on your chats, top 50): the judge accepts the true target 87% of the time at R0, 69% at R1, 78% at R2 and 80–87% at R3–R10. It accepts 26–36% of wrong photos. Target acceptance **does not decay** with more dialogue, unlike your facts variant (92% → 43%).
- **Partial counted as accept:** this changes nothing. The 3B judge almost never answers "partial" (9 of 64,446 judgments), so its decisions are effectively accept or reject.

**Conclusion:** with your chats and your strong 7B user, my judge (raw Q/A input) **loses no targets** at any depth (0 lost, versus your 2 lost with facts and 5 with caption only). It finds targets earlier (mean first hit 0.90 → 0.67 rounds; +4.3 Hits@10 at R1 with top 20). The caption-only arm (3c) separates the judge from its input.

![Run A: Hits@10 and Hits@1 by round, Devin's chats, 3B judge](../results/figures/devin119.png)

Files: `results/vm_fetch_devin119/rerank_3b_devin119.jsonl` (judgments), `results/figures/devin119.{png,json}`, `scripts/compare_devin.py`.

## 3c. Run A2: caption-only arm, same 3B judge, your chats (all 119 targets)

Each photo is judged once per target against the caption alone (14,304 calls), with the same prompt and accept_first rule.

| Hits@10 (%) | R0 | R1 | R2 | R3 | R5 | R10 | Hits@1 R10 | Mean first hit | Gained / lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Plain PlugIR (119) | 70.6 | 83.2 | 89.9 | 92.4 | 95.0 | 98.3 | 79.8 | 0.88 | |
| 3B, caption only, every round, top 30 | 72.3 | 86.6 | 91.6 | 94.1 | 96.6 | 99.2 | 78.2 | 0.73 | 2 / **1** |
| 3B, caption only, every round, top 50 | 74.8 | 86.6 | 91.6 | 94.1 | 96.6 | 99.2 | **77.3** | 0.71 | 2 / **1** |
| 3B, dialogue, every round, top 50 (from 3b; 117 targets) | 74.4 | 85.5 | 91.5 | 94.9 | 97.4 | 99.1 | **81.2** | 0.67 | 1 / 0 |

- Hits@10, caption only vs plain: R1 +3.4 (+0.8, +6.7); R10 +0.8 (−1.7, +4.2), 1 target lost.
- With my 3B judge, caption only accepts the target 87–88% of the time at every round and wrong photos 25–36% of the time.

**What this separates:**
- **The model is most of the difference.** My 3B judge with caption only loses 1 target; your 7B score filter with caption only lost 5. The input alone doesn't explain your losses.
- **The input matters for precision.** Caption only lowers final Hits@1 (79.8 → 77.3 at top 50), while the dialogue input raises it (79.5 → 81.2). With the caption alone, the judge can't tell look-alike photos apart and keeps putting accepted look-alikes ahead of the target. The dialogue gives it the details that do separate them.
- So the dialogue input gives the best results: it gains on both Hits@10 and Hits@1 and loses no targets.

## 4. Run B: independent judge (Idefics3-8B, different model family), my 160 chats

**Setup:** Idefics3-8B-Llama3 (Llama 3.1 + SigLIP, no Qwen parts) replaces the Qwen2.5-VL-3B judge on my 160 Qwen-3B-user chats (targets 151–310). Same prompt, the dialogue as input, accept_first, BLIP top 20, rounds 0–10.

**Early stopping:** once the judge put the target at rank 1 in a round ≥ 1, later rounds were skipped, because cumulative Hits can no longer change. These count as hits for the reranked arms.

**Check before the full run** (20 targets, R0): Idefics3 answered with the three labels (probability mass 0.99), accepted the target 89% of the time and wrong photos 58%. The check passed.

| Hits@10 (%), n=160, top 20 | R0 | R1 | R2 | R3 | R5 | R10 | Hits@1 R10 | Mean first hit | Gained / lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Plain PlugIR | 75.0 | 78.8 | 85.6 | 86.2 | 88.1 | 91.9 | 78.8 | 1.48 | |
| Qwen 3B judge, every round | 76.2 | 81.2 | 87.5 | 90.6 | 91.2 | **94.4** | 80.0 | 1.16 | 5 / 1 |
| **Idefics3 judge, every round** | 75.6 | 81.2 | 86.9 | 88.8 | 90.6 | **94.4** | 78.8 | 1.24 | 4 / **0** |
| Qwen 3B judge, rounds 1–10 only | 75.0 | 80.0 | 86.2 | 89.4 | 90.6 | 94.4 | 79.4 | 1.24 | 5 / 1 |
| **Idefics3 judge, rounds 1–10 only** | 75.0 | 80.6 | 86.2 | 88.1 | 90.0 | 93.8 | 78.8 | 1.31 | 3 / 0 |
| Idefics3 judge, round 0 only | 75.6 | 79.4 | 86.2 | 86.9 | 88.8 | 92.5 | 78.8 | 1.41 | 1 / 0 |

Paired differences (95% range):
- **Idefics3, every round, minus plain, Hits@10:** R1 +2.5 (+0.6, +5.0); R3 +2.5 (+0.6, +5.0); R10 **+2.5 (+0.6, +5.0)**.
- **Idefics3 minus Qwen 3B, every round, Hits@10:** R1 0.0 (−3.8, +3.1); R3 −1.9 (−5.6, +1.9); R10 **0.0 (−2.5, +2.5)**.
- **Rounds 1–10 only** (the rounds where the judge reads the user's answers, so a shared model family could matter): Idefics3 +1.9 (0.0, +4.4) vs Qwen 3B +2.5 (0.0, +5.6) at R10.

**Conclusion:** a judge from a different model family gets **the same final Hits@10 gain** as the Qwen judge (94.4 vs 94.4) and loses no targets. The Hits@10 gain therefore does **not** come from the judge sharing a model family with the simulated user.

**One difference:** Idefics3 is lenient. It accepts the target 84–96% of the time, but also 63–71% of wrong photos (Qwen 3B: 30–42%), and it says "partial" about 20% of the time. So it mainly removes clear mismatches, which helps Hits@10, but it **does not improve Hits@1** (78.8 = plain), while the Qwen judge gives +1.2. Its per-round acceptance after R1 covers only the targets still unsolved, because of early stopping.

![Run B: Idefics3 vs Qwen 3B judge, Hits@10 and Hits@1 by round](../results/figures/idefics_vs_qwen.png)

## 5. Caveats

- Everything is offline replay. With live reranking, a changed list could change later questions.
- "Rounds 3–10 only" was chosen after looking at targets 151–310. It needs new targets (311+) to confirm.
- Run A covers 117 of 119 targets (time cap); A2 covers all 119. The dialogue vs caption-only comparison is therefore not exactly paired (2 targets differ).
- In Run B, early stopping means acceptance rates after R1 are for unsolved targets only. Hits@k are exact.

## Files

| What | Path |
|---|---|
| My chats | `results/conversations/plugir_qwen_qwenuser_targets_151_250.json`, `results/vm_fetch_night1124/results/conversations/plugir_qwen_qwenuser_targets_251_plus.json` |
| Judgments | `results/vm_fetch_final/rerank_qwenuser/rerank_3b_qwenuser.jsonl`, `results/vm_fetch_night1124/runs/vlm_judge/rerank_3b_qwenuser251.jsonl` |
| Run A / A2 judgments (your chats) | `results/vm_fetch_devin119/rerank_3b_devin119.jsonl`, `results/vm_fetch_1127/rerank_3b_devin119_caption.jsonl` |
| Run B judgments (Idefics3) | `results/vm_fetch_1127/rerank_idefics3_qwenuser160_d20_idefics3.jsonl` |
| Scoring | `scripts/combine_qwenuser.py` (160 targets), `scripts/compare_devin.py <jsonl> <name> <label>` (A, A2), `scripts/compare_idefics.py` (B) |
| Figures | `results/figures/{qwen_user_160, devin119, devin119_caption, idefics_vs_qwen}.png` |
| Judge | `scripts/vlm_judge.py` (`rerank --model {3b,idefics3} --depth N [--caption-only] [--stop-rank1]`) |
