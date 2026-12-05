# Results

All runs use the BLIP retriever (`blip-itm-large-coco`) over the same 50,000 COCO images,
Qwen3-4B as questioner and rewriter, and ten question rounds after the caption. Each
comparison changes one part of the loop and is paired: same targets, same round-0 ranking.

- **Hits@K(t)**: the target has been in the top K at some round up to t (main metric).
- **Recall@10(t)**: the target is in the top 10 at round t (diagnostic).
- Intervals are 95% paired bootstrap intervals over targets. "Gained / lost" counts targets
  that one arm finds and the other does not.

Section numbers refer to the report.

## Simulated user (5.4, Table 4)

Live PlugIR, only the answerer changes. `python scripts/compare_users.py`

| Targets | User | H@10 R1 | H@10 R10 | H@1 R10 | R@10 R10 |
|---|---|---:|---:|---:|---:|
| 31–150 (n=119) | BLIP-2 | 74.8 | 80.7 | 52.9 | 61.3 |
| | Qwen2.5-VL-7B | 83.2 | **99.2** | 79.8 | 90.8 |
| | difference | +8.4 [+2.5, +15.1] | **+18.5 [+11.8, +26.1]**, 23/1 | +26.9 [+18.5, +35.3] | |
| 151–250 (n=100) | BLIP-2 | 79.0 | 91.0 | 60.0 | 67.0 |
| | Qwen2.5-VL-3B | 80.0 | 93.0 | **81.0** | 87.0 |
| | difference | +1.0 [−3, +6] | +2.0 [−3, +7], 4/2 | **+21.0 [+12, +30]** | |

Data: `results/conversations/plugir_qwen_targets_31_150.json`, `plugir_qwen_vl_user_targets_31_150.json`,
`plugir_qwen_targets_151_250.json`, `plugir_qwen_qwenuser_targets_151_250.json`.
Answer and question types for all 4,390 live rounds: [results/question_types/](results/question_types/).

## Answer-Entropy Selection (5.5, Table 5)

Live, Qwen2.5-VL-3B user, targets 151–210. `python scripts/agent_probe_interim.py results/agent_probe/agent_probe_60.json`

| Metric | PlugIR | AES | Difference, gained/lost |
|---|---:|---:|---|
| Hits@10, R1 | 76.7 | **81.7** | +5.0 [0.0, +11.7], 3/0 |
| Hits@10, R3 | 85.0 | 83.3 | −1.7 [−5.0, 0.0], 0/1 |
| Hits@10, R10 | **93.3** | 88.3 | −5.0 [−11.7, 0.0], 0/3 |
| Hits@1, R10 | **76.7** | 68.3 | −8.3 [−21.7, +5.0], 6/11 |
| Repeated questions | 12.2% | 15.7% | |
| GPU time per round | 38 s | 65 s | |

With the BLIP-2 user (targets 31–149, n=119), AES did not pass its pre-set rule: Recall@10 at R10
59.7 vs 62.2 (−2.5 [−10.1, +5.0]). See [results/agent_v2_vlm_probe/](results/agent_v2_vlm_probe/).

## Vision reranking (5.6, Tables 6–7)

Qwen2.5-VL-3B judge over BLIP's top M, reading the caption and raw dialogue; accepted images move to
the front in BLIP order. Applied offline to saved PlugIR dialogues, targets 151–310 (n=160).
`python scripts/combine_qwenuser.py`, `python scripts/compare_idefics.py`

| Arm | H@10 R0 | R1 | R3 | R10 | H@1 R10 | gained/lost |
|---|---:|---:|---:|---:|---:|---|
| PlugIR, no rerank | 75.0 | 78.8 | 86.2 | 91.9 | 78.8 | |
| Round 0 only, M=50 | 76.9 | 81.9 | 88.8 | 92.5 | 80.0 | 1/0 |
| Every round, M=20 | 76.2 | 81.2 | 90.6 | 94.4 | 80.0 | 5/1 |
| Every round, M=50 | 76.9 | **82.5** | **93.1** | **95.6** | **80.6** | 7/1 |
| Idefics3-8B judge, every round, M=20 | 75.6 | 81.2 | 88.8 | 94.4 | 78.8 | 4/0 |

Every round, M=50 vs PlugIR at R10: +3.8 [+0.6, +7.5]. Depth (Table 7) and judge statistics
(accept rates by round and BLIP rank, negative feedback) come from `scripts/rerank_analysis.py`;
outputs in [results/rerank_analysis/qwen_user160/](results/rerank_analysis/qwen_user160/).

On the 7B-user dialogues (targets 31–150, 117 finished) the judge lost no targets at any depth and
raised Hits@10 at R1 by +4.3 [+0.9, +8.5] (`python scripts/compare_devin.py`). Reading only the
caption, it lost one target (`results/vlm_rerank/rerank_3b_devin119_caption.jsonl.gz`).

Round-0 pilot (200 captions, Qwen2.5-VL-7B on BLIP's top 30): filtering raised Recall@10 from 74.5
to 78.5 (+4.0 [+2.0, +6.5]); sorting by the model's score lowered it to 72.6.
`python rewrite_vision_numbers.py`, data in [results/vision_rerank/](results/vision_rerank/).

Side-by-side comparison agent (300 grids of the target and five look-alikes): target ranked first in
24.0% [19.3, 28.7] of trials vs 50.0% for the single-image judge. Code: `scripts/agent_rerank.py`.

## Fusing caption rewrites (5.7)

200 captions, round 0. Caption alone: 74.5% in the top 10. Best of 21 queries per target (oracle):
86.5%. Fusing all 21: +0.5 [−2.0, +3.0]. Best rule on the sample, z-max over paraphrases: +3.5
[+1.0, +6.0], but −0.3 [−1.3, +0.6] on all 2,064 captions. `python rewrite_vision_numbers.py`,
data in [results/rewrite_fusion/](results/rewrite_fusion/) and [results/paraphrase/](results/paraphrase/).

## Multi-agent debate (5.2–5.3, Figure 8)

The 99-target, two-round comparison in Section 5.2 was run with `scripts/run_hits10.py`; the
cake and giraffe pilots (Figure 4) are in [outputs/](outputs/).

The ten-round runs below use the same protocol as the other arms (Qwen2.5-VL-3B user, targets from
151). `python scripts/compare_arms.py --name debatefix_80 "Debate + fix=results/conversations/debate_fix_qwenuser_targets_151_250.json"`

| Debate + fix vs PlugIR, n=80 | R1 | R3 | R10 |
|---|---:|---:|---:|
| PlugIR, Hits@10 | 80.0 | 87.5 | **95.0** |
| Debate + fix, Hits@10 | 81.2 | 87.5 | 88.8 |
| PlugIR, Hits@1 | 52.5 | 67.5 | **81.2** |
| Debate + fix, Hits@1 | 42.5 | 50.0 | 62.5 |

Hits@10 R10: −6.2 [−12.5, 0.0], 1 gained / 6 lost. Hits@1 R10: −18.8 [−28.8, −8.8]. The fix cut
rounds with no question from 19% (original Debate, 45 targets) to 8%, with no repeated questions.
Per-target ranks: `results/arms/debatefix_80_ranks.csv`; the original Debate is in
[results/arms/DEBATE_RESULTS.md](results/arms/DEBATE_RESULTS.md).

## Cost

On one NVIDIA L4: a PlugIR round takes about 38 s of GPU time, an AES round 65 s and a Debate round
92 s. All experiments together took an estimated 165–175 GPU hours.
