# Local screen of completed live conversations — 2026-11-14

Completed entirely on CPU, offline, using the pinned BLIP checkpoint and the existing 50,000-image cache. No new images, questions, answers or rewrites were generated. The cohort is the 119 targets shared by the newer PlugIR and agent-v2 runs, already inspected during development. These results are exploratory display-only rescoring, not a prospective test or evidence that a changed ranking improves question generation.

## Validation and reproduction

- All **2,618 rewrite-only target ranks** exactly match the saved live ranks.
- All seven fixed scoring methods use only the caption and information available at the current state. We did not sweep weights or discard losing methods.
- Input, model/cache, source and query-embedding identities are recorded. Text-vector cache reuse was verified with safe loading; final runner/method snapshots are retained with the run.
- Paired 95% percentile intervals use 5,000 resamples of complete target trajectories (seed 42). Comparisons are exploratory and are not corrected for multiple testing.
- Source suite: **49 tests passed**. Tests cover future-information isolation, shared initial state, metric edge cases, cohort alignment and safe embedding-cache reuse.

```bash
.venv/bin/python scripts/analyze_saved_live.py
.venv/bin/python scripts/run_local_replay.py
```

## All fixed methods

Recall/Hits are percentages. Questions include state-0 successes at zero and assign eleven to failures after ten questions. Lower questions and lower BRI are better. The original caption alone has R@10 = 71.4% on this cohort; that contextual baseline is not an additional generated dialogue.

| Conversation / scorer | Final R@10 | Hits@10 | Capped first-hit questions ↓ | BRI ↓ |
|---|---:|---:|---:|---:|
| plugir/rewrite | 62.2 | 80.7 | 2.395 | 1.177 |
| plugir/caption_mix | 68.1 | 79.8 | 2.462 | 1.200 |
| plugir/history_mean | 68.9 | 76.5 | 2.697 | 1.260 |
| plugir/history_mix | 72.3 | 77.3 | 2.647 | 1.285 |
| plugir/ema_mix | 67.2 | 77.3 | 2.622 | 1.239 |
| plugir/caption_qa | 72.3 | 74.8 | 2.891 | 1.309 |
| plugir/rewrite_qa | 68.9 | 79.8 | 2.462 | 1.193 |
| agent_v2/rewrite | 59.7 | 78.2 | 2.597 | 1.145 |
| agent_v2/caption_mix | 66.4 | 78.2 | 2.605 | 1.175 |
| agent_v2/history_mean | 71.4 | 79.8 | 2.429 | 1.218 |
| agent_v2/history_mix | 73.9 | 79.0 | 2.462 | 1.250 |
| agent_v2/ema_mix | 67.2 | 78.2 | 2.521 | 1.195 |
| agent_v2/caption_qa | 73.9 | 77.3 | 2.588 | 1.290 |
| agent_v2/rewrite_qa | 67.2 | 79.0 | 2.546 | 1.169 |

`rewrite` is the saved description. `caption_mix` uses 0.7 rewrite + 0.3 caption. `history_mean` averages all descriptions through the current state. `history_mix` normalizes that mean, then uses the same caption mix. `ema_mix` uses a normalized prefix average with decay 0.5, then caption mixing. `caption_qa` adds 0.5 times mean raw-Q/A vectors to the caption. `rewrite_qa` adds 0.25 times mean raw-Q/A vectors to the caption-mixed rewrite. Every final query is normalized. Raw Q/A vectors are **not** extracted or verified facts.

## Interpretation and decision

- Caption mixing reproduces the known retention benefit, but it does not establish fewer questions. The model-free reanalysis finds PlugIR mix minus rewrite = +0.067 capped questions [0.008, 0.151] and +0.023 BRI [0.003, 0.043]. Both directions are worse for efficiency.
- History plus caption mixing reaches R@10 72.3% on PlugIR conversations and 73.9% on agent-v2 conversations. On the agent histories its final-R gain over caption mixing is +7.6 points [3.4, 12.6], but its first-hit change is -0.143 questions [-0.420, 0.059], and BRI worsens by +0.075 [0.032, 0.121]. Final ranking and retrieval efficiency remain different outcomes.
- No newly screened method has a first-hit interval strictly below zero versus caption mixing. The history and caption-plus-Q/A methods worsen BRI on both conversation sets. Do not promote the highest final R@10 as a demonstrated user-effort improvement.
- The 60-row stratified audit sample is **unlabeled**. Answer length and normalized exact question repeats are flags, not semantic error measurements.
- Next: audit answer/rewrite fidelity, test an explicit fact ledger on development conversations, resolve live reporting/cache issues, then run the five-target cloud timing smoke. More fusion-weight sweeps are not the next priority.

## Detailed artifacts

- [Replay report, all intervals and provenance](../../runs/local_replay/20261114T053009862252Z/report.json)
- [Replay per-target ranks](../../runs/local_replay/20261114T053009862252Z/ranks.csv)
- [Replay per-round curves](../../runs/local_replay/20261114T053009862252Z/per_round.csv)
- [Model-free trajectory analysis](../../runs/local_analysis/20261114T052757095830Z/summary.json)
- [60-row manual audit sample](../../runs/local_analysis/20261114T052757095830Z/manual_audit_sample.csv)
- [Staged experiment plan](../../NEXT_EXPERIMENTS.md)

The compact summary here can be shared with the source. Detailed `runs/` outputs remain ignored by Git; export them deliberately when sharing. The replay report records full-cohort scoring wall time separately from the earlier model-free analysis and smoke run.
