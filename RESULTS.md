# AgentIR results so far (as of Nov 29, 2026)

All experiments use the same retriever, **BLIP `blip-itm-large-coco`, over the 50,000-photo COCO unlabeled2017 gallery**, and run for 10 dialogue rounds. Each one changes a single module of the PlugIR loop.

**Metrics:**
- **Hits@10 (main metric):** the target has been in the top 10 at *any* round up to t.
- **Hits@1:** the same, for rank 1.
- **Recall@10 (diagnostic only):** the target is in the top 10 *at* round t.

Every comparison is **paired**: the same targets and the same round-0 ranks. Ranges are 95% paired bootstrap intervals. "Gained / lost" counts targets that one arm finds and the other doesn't.

## 1. Headline: the Debate + fix run finished (new, Nov 29)

**Setup:**
- **Run:** live, 80 targets (151–230), 10 rounds, Qwen3-4B agents, Qwen2.5-VL-3B simulated user. It ran on `dl-val`, Nov 28 19:55 UTC to Nov 29 17:01 UTC.
- **Exits:** all 8 blocks of 10 targets exited with code 0, and every dialogue has all 11 states.
- **Why it ended at 230:** the run stopped at its planned 17:00 UTC cutoff, so targets 231–250 were never run.
- **The fix vs the original Debate:** proposals without caption support are allowed; only questions already asked are banned; and a last-resort proposal is used when the validator rejects everything.

**Debate + fix vs PlugIR + Qwen, 80 shared targets:**

| Round | 0 | 1 | 2 | 3 | 5 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| PlugIR + Qwen, Hits@10 | 76.2 | 80.0 | 86.2 | 87.5 | 91.2 | **95.0** |
| Debate + fix, Hits@10 | 76.2 | 81.2 | 82.5 | 87.5 | 87.5 | **88.8** |
| PlugIR + Qwen, Hits@1 | 40.0 | 52.5 | 62.5 | 67.5 | 71.2 | **81.2** |
| Debate + fix, Hits@1 | 40.0 | 42.5 | 45.0 | 50.0 | 56.2 | **62.5** |

| Paired difference (Debate + fix − PlugIR) | Difference | 95% range | Gained / lost |
|---|---:|---|---|
| Hits@10, round 1 | +1.2 | −2.5 to +6.2 | 2 / 1 |
| Hits@10, round 10 | **−6.2** | −12.5 to 0.0 | 1 / 6 |
| Hits@1, round 3 | **−17.5** | −27.5 to −7.5 | 3 / 17 |
| Hits@1, round 10 | **−18.8** | −28.8 to −8.8 | 3 / 18 |

| Behaviour | PlugIR + Qwen | Debate + fix |
|---|---:|---:|
| Rounds with no question asked | 0% | 8.3% |
| Repeated questions | 11.1% | 0% |
| Mean first top-10 round (lower is better) | 1.19 | 1.55 |
| Recall@10 at round 10 | 88.8 | 67.5 |

**What this means:**
- **The fix did what it was designed to do.** On the 40 targets both Debate runs share, rounds with no question fell from **18% to 7.5%**, and there are still no repeated questions.
- **It did not fix ranking quality.** Hits@1 is still about 19 points below PlugIR, and the interval excludes zero. At round 10, Hits@10 is 6.2 points lower: 6 targets lost and 1 gained, with an interval that reaches 0.0.
- **Recall@10 decays** from 76 to 67.5 over rounds while PlugIR's rises to 89. Debate questions pull the query away from the target after it has been found, which matches the pattern of the original Debate.
- **Conclusion for the talk:** debate removes repeats and, with the fix, most skipped rounds. Its text-only agents still converge on questions that don't separate the target from look-alikes.

**Four arms on the 40 targets they all share (151–190):**

| Arm | Hits@10 R1 | Hits@10 R10 | Hits@1 R3 | Hits@1 R10 | No-question rate |
|---|---:|---:|---:|---:|---:|
| PlugIR + Qwen | 75.0 | 92.5 | 60.0 | 72.5 | 0% |
| Debate (original) | 75.0 | 90.0 | 35.0 | 50.0 | 18.0% |
| Debate + fix | 77.5 | 90.0 | 37.5 | 55.0 | 7.5% |
| Agent Probe | **80.0** | 90.0 | 57.5 | 67.5 | 0% |

**Figures:**
- [`results/arms/debatefix_80.png`](results/arms/debatefix_80.png): Hits@10 solid, Hits@1 dashed.
- [`results/arms/debatefix_vs_arms_40.png`](results/arms/debatefix_vs_arms_40.png): the four arms.

**Data:**
- Dialogues: [`results/vm_fetch_debatefix/results/conversations/debate_fix_qwenuser_targets_151_250.json`](results/vm_fetch_debatefix/results/conversations/debate_fix_qwenuser_targets_151_250.json).
- Per-target ranks: `results/arms/debatefix_80_ranks.csv`.
- Logs: `results/vm_fetch_debatefix/logs/`.

![Debate + fix vs PlugIR, 80 targets](results/arms/debatefix_80.png)

## 2. All experiments at a glance

| # | Question | What changed | Targets (n) | Result |
|---|---|---|---|---|
| E1 | Does the simulated user matter? | BLIP-2 FlanT5-XL user → Qwen2.5-VL-7B user | 31–150 (119) | Hits@10 R10: **80.7 → 99.2 (+18.5, +10.9 to +26.1)**, 23 gained / 1 lost. Hits@1 R10: 52.9 → 79.8. This became our benchmark: every later arm uses a Qwen-VL user. |
| E2 | Vision filter, round 0 | Qwen2.5-VL checks the top 30 against the caption once | 31–150 (118) | Hits@1 R0 **+3.4 (+0.8 to +6.8)**, Hits@10 R10 +0.8, **0 lost**. |
| E2b | Vision rerank, every round (judge reads the dialogue) | 3B judge, top 50, offline on saved chats | 151–310 (160) | Hits@10 R10 **91.9 → 95.6 (+3.8, +0.6 to +7.5)**, 7 gained / 1 lost. Idefics3-8B judge: same 94.4 as the Qwen judge, so the gain isn't from a shared model family. |
| E2c | The same judge on Devin's 7B-user chats | 3B dialogue judge | 31–150 (117) | **0 targets lost** at any depth; Hits@10 R1 +4.3. |
| E3 | Agent Probe (pick the question with max answer entropy over the top 20) | Question selector | 151–210 (60) | Hits@10 R1 **+5.0 (0 to +11.7)**, 3 gained / 0 lost; R10 −5.0 (−11.7 to 0). Starts fast, finishes weaker. |
| E4 | Multi-agent debate (3 specialists + coordinator + validator) | Question selector | 151–195 (45) | Hits@10 R10 tie (−2.2); Hits@1 R10 **−24.4 (−40.0 to −8.9)**, 13 lost / 2 gained. Skipped 19.1% of rounds; all three specialists proposed the same question in 66% of cases after critique. |
| E4b | **Debate + fix** | as above, with the fix | 151–230 (80) | Section 1: no-question rate down to 8.3%, Hits@1 R10 **−18.8**, Hits@10 R10 −6.2. |
| — | Query construction (offline rescoring of saved live chats) | Rewrite vs caption mixes | 31–150 (119) | Caption only R@10 71.4. PlugIR rewrite: final R@10 62.2, H@10 80.7. **Caption mix (0.7 rewrite + 0.3 caption): R@10 68.1 (+6)**, H@10 79.8. Mixing in the caption fixes rewrite drift (Recall), not Hits@10. |

**Cost per dialogue round, one L4:** PlugIR 38 s, Agent Probe 65 s, Debate 92 s (2.4× PlugIR). The debate + fix run took about 15.7 min per target for 10 rounds.

## 3. Takeaways

1. **The answerer matters more than the questioner.** The user swap (+18.5 Hits@10) is larger than any selector effect (5 points or less).
2. **Looking at photos helps when it reorders results, not when it picks questions.** The vision rerank with the dialogue as input is the only intervention that raises final Hits@10 with almost no losses. Agent Probe helps only in round 1.
3. **Text-only debate hurts precision.** Both Debate versions lose about 19–24 Hits@1 points. The fix stopped the skipped rounds, but not the drift.
4. **Next steps:**
   - Give debate agents the candidate *photos* (not only captions).
   - Information-gain question selection (IG-Probe; see the deck backup).
   - Test the every-round rerank prospectively on targets 311+.

## 4. Where things are

- **Deck:** [`AgentIR_slides_v2.html`](AgentIR_slides_v2.html). Self-contained; open it in a browser and use ← → to move, N for speaker notes.
- **Reports:**
  - [`reports/rerank_results_for_devin.md`](reports/rerank_results_for_devin.md)
  - [`reports/every_round_vs_round0_for_devin.md`](reports/every_round_vs_round0_for_devin.md)
  - [`reports/Milestone 1 experiments and findings.md`](reports/Milestone%201%20experiments%20and%20findings.md)
- **Comparison script:** `python3 scripts/compare_arms.py --name NAME "Label=path/to/conversations.json" ...` writes JSON, a PNG/PDF figure and a per-target rank CSV to `results/arms/`.
- **Not in git (too large):**
  - Raw VM dumps (`results/vm_fetch_20261120`, `_final`, `_night1124`, `_devin119`, `_1127`; about 1.5 GB).
  - `results/conversations/plugir_qwen_qwenuser_targets_151_250.json` (69 MB): the PlugIR control dialogues that `compare_arms.py` reads.
  - The full Agent Probe JSONs (20–45 MB each).

  Ask Bilal for these. The per-target ranks for every comparison are in the `*_ranks.csv` files.
