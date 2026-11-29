# Rerank every round vs. round 0 only, and both vs. plain PlugIR + Qwen

## Bottom line

- **On Hits@10, reranking every round is never below reranking only at round 0.** This holds for Hits@10 only. On your chats, Hits@1 at round 1 is 51.3 for every round vs 53.0 for round 0 only.
  - On our 160 targets, every round is +4.4 points higher at round 3 (95% CI +1.2 to +8.1) and +3.1 at round 10 (CI 0.0 to +6.2).
  - On your 117 chats the difference is not significant: +1.7 at round 3 (CI −1.7 to +5.1) and 0.0 at round 10. The baseline there is near its ceiling.
- **Reranking only at round 0 gives a better starting point and nothing more.** From round 1 on, its per-round Recall equals plain PlugIR. Its Hits gain is fixed after round 0.
- **Compared with plain PlugIR + Qwen:**
  - On our targets, reranking every round raises Hits@10 at round 10 from 91.9 to 95.6 and Hits@1 from 78.8 to 80.6.
  - On your chats, Hits@10 at round 10 is 99.1 for both, a gain of 0.0. This is corrected; see the next bullet. Hits@1 goes from 79.5 to 81.2.
- **Correction (thanks for catching it).** The plain row on your chats now uses the BLIP ranks saved in your conversation file.
  - Before, plain used the ranks we recomputed when judging. About 2.3% of those (30 of 1,287) differ by 1 to 6 positions.
  - One of them is `000000560666.jpg` at round 9: your saved rank is 10, our recomputed rank is 11. That dropped plain Hits@10 at round 10 to 98.3 (115 of 117), when it should be 99.1 (116 of 117).
  - Our 160 targets are unaffected: the recomputed ranks match the saved ones exactly.
  - The 2 targets cut by the time cap are `000000579642.jpg` and `000000580341.jpg`.
- **The one weak spot is round 1.** At round 1, the every-round arm's Recall@10 is about the same as the other arms. On your chats its Recall@1 is lower by −4.3 points (CI −10.3 to +0.9). From round 2 on, it is equal or ahead.
- **Caption-only and Idefics3 results** are already in `reports/rerank_results_for_devin.md`, sections 3c and 4.
  - Caption-only with the 3B judge on your chats lost 1 target, against 0 when the judge reads the dialogue. Its Hits@1 at round 10 is 77.3, below plain.
  - Idefics3-8B on our 160 targets reaches the same Hits@10 as the Qwen 3B judge at round 10 (94.4 vs 94.4), with 4 gained and 0 lost. It accepts 63–71% of wrong photos, so it gives no Hits@1 gain.

## Setup

| | |
|---|---|
| Retriever | BLIP (`blip-itm-large-coco`), 10 dialogue rounds after the caption (round 0) |
| Baseline ("PlugIR + Qwen") | PlugIR with the Qwen questioner and no rerank, on the **same chats** |
| Judge | Qwen2.5-VL-3B. It sees one photo at a time with the dialogue so far and answers accept / partial / reject. The label is read from next-token probabilities. |
| Rerank rule | Over BLIP's top 50, accepted photos move to the top. BLIP order is kept within the accepted photos and within the rest. The prompt and rule are unchanged from before. |
| Arms | **Round 0 only**: rerank the caption round, then plain BLIP order afterwards. **Every round**: rerank rounds 0–10. |
| Chats | **Ours**: 160 targets (151–310), Qwen2.5-VL-3B simulated user. **Yours**: 117 of your 119 targets (31–150), Qwen2.5-VL-7B simulated user. Two targets were cut by the run's time cap. |

**Metric definitions**
- Hits@k is cumulative: the target was in the top k at any round so far.
- Recall@k is per round: the target is in the top k at that round.
- CIs are paired bootstrap 95% intervals over targets (4,000 resamples).

## Hits@10 (cumulative)

| Chats | Arm | R0 | R1 | R3 | R5 | R10 |
|---|---|---|---|---|---|---|
| Ours (160) | PlugIR + Qwen | 75.0 | 78.8 | 86.2 | 88.1 | 91.9 |
| | Rerank round 0 only | 76.9 | 81.9 | 88.8 | 89.4 | 92.5 |
| | Rerank every round | 76.9 | 82.5 | **93.1** | **93.8** | **95.6** |
| Yours (117) | PlugIR + Qwen (your saved ranks) | 70.1 | 82.9 | 92.3 | 94.9 | 99.1 |
| | Rerank round 0 only | 74.4 | 84.6 | 93.2 | 95.7 | 99.1 |
| | Rerank every round | 74.4 | 85.5 | 94.9 | 97.4 | 99.1 |

## Recall@10 (per round)

| Chats | Arm | R0 | R1 | R3 | R5 | R10 | Mean R1–R10 |
|---|---|---|---|---|---|---|---|
| Ours (160) | PlugIR + Qwen | 75.0 | 76.2 | 83.8 | 81.9 | 85.6 | 82.1 |
| | Rerank round 0 only | 76.9 | 76.2 | 83.8 | 81.9 | 85.6 | 82.1 |
| | Rerank every round | 76.9 | 75.0 | 86.9 | 82.5 | 86.9 | 83.0 |
| Yours (117) | PlugIR + Qwen | 70.1 | 79.5 | 84.6 | 87.2 | 90.6 | 87.3 |
| | Rerank round 0 only | 74.4 | 79.5 | 84.6 | 87.2 | 90.6 | 87.3 |
| | Rerank every round | 74.4 | 81.2 | 89.7 | 91.5 | 91.5 | 89.9 |

## Hits@1 and Recall@1

| Chats | Arm | Hits@1 R0 | Hits@1 R1 | Hits@1 R3 | Hits@1 R10 | Recall@1 R10 |
|---|---|---|---|---|---|---|
| Ours (160) | PlugIR + Qwen | 44.4 | 53.8 | 66.2 | 78.8 | 59.4 |
| | Rerank round 0 only | 47.5 | 56.9 | 69.4 | 80.0 | 59.4 |
| | Rerank every round | 47.5 | 56.9 | 69.4 | 80.6 | 62.5 |
| Yours (117) | PlugIR + Qwen (your saved ranks) | 37.6 | 50.4 | 64.1 | 79.5 | 56.4 |
| | Rerank round 0 only | 40.2 | 53.0 | 65.0 | 79.5 | 56.4 |
| | Rerank every round | 40.2 | 51.3 | 69.2 | 81.2 | 59.0 |

## Every round minus round 0 only (paired, 95% CI)

| Metric | Ours (160) | Yours (117) |
|---|---|---|
| Recall@10, R1 | −1.2 (−5.6, +3.1) | +1.7 (−2.6, +6.8) |
| Recall@10, R3 | +3.1 (−0.6, +6.9) | **+5.1 (+1.7, +9.4)** |
| Recall@10, R10 | +1.2 (0.0, +3.1) | +0.9 (−1.7, +4.3) |
| Recall@1, R1 | 0.0 (−5.0, +5.0) | −4.3 (−10.3, +0.9) |
| Recall@1, R10 | +3.1 (−0.6, +7.5) | +2.6 (−1.7, +6.8) |
| Hits@10, R3 | **+4.4 (+1.2, +8.1)** | +1.7 (−1.7, +5.1) |
| Hits@10, R10 | +3.1 (0.0, +6.2) | 0.0 (0.0, 0.0) |

## Figure

Hits@10 is the solid line and Hits@1 the dashed line. The left panel is our chats; the right panel is yours.

![Every round vs round 0 only vs PlugIR + Qwen](../results/figures/every_round_vs_round0.png)

## Caveats

- **Sample size.** The samples are small (117–160 targets), and several confidence intervals touch 0. The clearest effects are Hits@10 at round 3 on our chats and Recall@10 at round 3 on yours.
- **Baseline.** "PlugIR + Qwen" here is plain PlugIR on the same simulated-user chats. It is not the earlier live run with the BLIP-2 answerer (Recall@10 62.2 / Hits@10 80.7 on 119 targets). That run used a different answerer, so its numbers are not directly comparable.
- **Rank noise on your chats.** The reranked arms use our recomputed BLIP ranks, which differ slightly from your saved ranks (2.3% of ranks, by 1 to 6 positions). Differences of one target on your chats are within this noise.
- **Your chats.** The baseline already reaches 99.1% Hits@10 by round 10, which leaves little room for gains late in the dialogue.
- **No new runs.** All numbers come from replaying the saved judge outputs offline.
  - Ours: `results/vm_fetch_final/rerank_qwenuser/rerank_3b_qwenuser.jsonl` and `results/vm_fetch_night1124/runs/vlm_judge/rerank_3b_qwenuser251.jsonl`
  - Yours: `results/vm_fetch_devin119/rerank_3b_devin119.jsonl`
- **Earlier results.** The fuller write-up, including the caption-only and Idefics3 independent-judge arms, is in `reports/rerank_results_for_devin.md`.
