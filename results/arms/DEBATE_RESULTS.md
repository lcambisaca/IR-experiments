# Live Debate results (3B user, targets 151–195)

## Setup

The setup is the same as our other live runs:
- matched targets from 151, in saved order;
- caption plus 10 rounds, with every round kept (no stopping at the first hit);
- Qwen3-4B for every agent, Qwen2.5-VL-3B as the simulated user, BLIP `blip-itm-large-coco` as the retriever.

The control is the saved live run of PlugIR + Qwen with the same user, `results/conversations/plugir_qwen_qwenuser_targets_151_250.json`. Round-0 ranks match the control for all 45 targets, so the arms differ only in the questions they ask.

The original Debate (`specialists_target_questions_v10`, unchanged) was stopped after 45 complete targets (151–195) so the GPU could run Debate + fix.

![Hits@10 and Hits@1 by round](debate_45.png)

## Results on the 45 shared targets

Values are Hits@10, with Hits@1 in brackets (%).

| | R0 | R1 | R2 | R3 | R5 | R10 |
|---|---|---|---|---|---|---|
| PlugIR + Qwen | 75.6 (26.7) | 77.8 (44.4) | 82.2 (57.8) | 84.4 (62.2) | 88.9 (66.7) | **93.3 (75.6)** |
| Agent Probe | 75.6 (26.7) | **82.2 (48.9)** | **84.4** (57.8) | 84.4 (60.0) | 88.9 (64.4) | 91.1 (68.9) |
| Debate v10 | 75.6 (26.7) | 77.8 (31.1) | 80.0 (33.3) | **86.7** (35.6) | 88.9 (44.4) | 91.1 (51.1) |

Debate minus PlugIR, paired, with 95% bootstrap CIs:

| | R3 | R10 |
|---|---|---|
| Hits@10 | +2.2 (−4.4 to +8.9), 2 targets gained, 1 lost | −2.2 (−11.1 to +4.4), 1 gained, 2 lost |
| Hits@1 | **−26.7 (−40.0 to −13.3)**, 0 gained, 12 lost | **−24.4 (−40.0 to −8.9)**, 2 gained, 13 lost |

- **Hits@10:** Debate is about even with PlugIR.
- **Hits@1:** Debate is clearly worse, and the difference is significant.
- **Repeats:** Debate never asks the same question twice. PlugIR repeats about 10% of the time.

## Why Hits@1 drops

In 86 of 450 rounds (19%), Debate asks no question (`skip_reason = no_valid_debate_question`). The search then doesn't move that round.

From the audit logs of those rounds, the rejections break down like this:

| Rejection | Count | Problem |
|---|---|---|
| `previously_rejected` | 179 | A question rejected once stays blocked for the whole dialogue. The 3 specialists usually converge on the coordinator's question, so the specialist fallback has nothing left. |
| `unsupported` | 61 | The filter rejects a question when no candidate caption mentions the detail. For example, it rejected "What colour is the bird?" because no caption mentions a colour. A detail the captions leave open is unknown, which Debate's own RULES say, and it's usually the best thing to ask. |
| `already_asked` / `already_known` | 48 / 36 | These rejections are reasonable. |

These counts cover targets 151–185, the targets finished when I ran the analysis.

Earlier pilots used at most 4 rounds and stopped at the first hit. That keeps the blocked list short, which is probably why the problem didn't show up there.

## Debate + fix (running now)

The fix is in `src/agentir/multagent_experiment/debate_fix.py`, with policy `specialists_target_questions_v10_fix1`. It makes three changes, and `debate.py` is untouched:
1. `unsupported` no longer rejects a question. Questions that refer to the candidates ("which photo …") are still rejected.
2. Only questions actually asked are blocked in later rounds.
3. Last resort: if nothing passes, it asks the first proposal that isn't already asked, already known, or about the candidates.

The prompts, roles, two discussion rounds, coordinator revision, answering, PlugIR's rewrite and ranking are all unchanged.

**Tests:** `tests/test_debate_fix.py` has 4 offline tests. They pass, and `tests/test_debate.py` still passes.

**Reporting:** the fix was designed after seeing targets 151–180, so it is reported as a separate arm. Targets 181 onward are its fair test.

**Run:** it runs from target 151 until the cutoff on Sunday Nov 29 at 12:00 EST.

## How to reproduce

```
PYTHONPATH=src python scripts/run_debate_live.py --start 150 --targets 10          # original Debate
PYTHONPATH=src python scripts/run_debate_live.py --fix --start 150 --targets 10    # Debate + fix
python3 scripts/compare_arms.py --name debate_45 Debate=results/conversations/debate_qwenuser_targets_151_250.json \
    "Agent Probe=results/conversations/agent_probe_qwenuser_targets_151_210.json"
```

The GCP launcher is `scripts/debate.sh`. It is resumable after a spot preemption.

## Files

- `results/arms/debate_45.json`: every metric above.
- `results/arms/debate_45_ranks.csv`: the rank of every target at every round, for all three arms.
