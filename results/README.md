# Results

Saved outputs behind the report. Every analysis script reads these files on a CPU; see
[RESULTS.md](../RESULTS.md) for the numbers and the command that produces each one.

| Folder | Contents |
|---|---|
| [conversations/](conversations/) | Live dialogues with the target's rank at every round. PlugIR with the BLIP-2 user (`plugir_qwen_targets_*`), the Qwen2.5-VL-7B user (`plugir_qwen_vl_user_targets_31_150`) and the 3B user (`plugir_qwen_qwenuser_*`), Debate (`debate_qwenuser_*`, 45 targets), Debate + fix (`debate_fix_qwenuser_*`, 80 targets), AES with the BLIP-2 user (`agent_v2_probe_vlm_*`) and fact fusion (`facts_e2e_*`). |
| [agent_probe/](agent_probe/) | AES with the 3B user on targets 151–210: dialogues with every candidate question and predicted answer (`agent_probe_60.json`), the comparison with PlugIR (`interim_60.*`) and per-target ranks. |
| [agent_v2_vlm_probe/](agent_v2_vlm_probe/) | AES vs PlugIR with the BLIP-2 user, 119 targets. |
| [vlm_rerank/](vlm_rerank/) | Vision-judge outputs, one row per (target, round, image): Qwen 3B judge on the 3B-user dialogues (`rerank_3b_qwenuser*.jsonl.gz`, targets 151–310), Idefics3-8B on the same dialogues, the 3B judge on the 7B-user dialogues with and without the dialogue, on the BLIP-2-user dialogues (`rerank_3b.jsonl.gz`), and the target-vs-near-miss sanity sets. |
| [rerank_analysis/](rerank_analysis/) | Judge accept rates, rerank depth and the negative-feedback test, for the 3B-user (160 targets) and BLIP-2-user dialogues. |
| [arms/](arms/) | Debate and Debate + fix against PlugIR on shared targets, with per-target ranks. |
| [figures/](figures/) | Hits@10 and Hits@1 by round for the reranking experiments, with the numbers behind each plot in JSON. |
| [question_types/](question_types/) | Question and answer types for all 4,390 live rounds and the rank change for each type. |
| [questions_to_find/](questions_to_find/) | Questions asked before the target first reaches the top 10. |
| [vision_rerank/](vision_rerank/) | Round-0 pilot: BLIP top-30 shortlists, Qwen2.5-VL-7B answers and per-target ranks. |
| [paraphrase/](paraphrase/), [rewrite_fusion/](rewrite_fusion/) | Caption rewrites and the fusion rules (Section 5.7). |
| [baseline/](baseline/) | Saved-query baseline on all 2,064 targets: caption only, raw VisDial dialogue, and PlugIR's released queries. |
| [fact_fusion/](fact_fusion/), [fact_fusion_confirm/](fact_fusion_confirm/) | Caption mix and fact fusion (not in the report); see [docs/CAPTION_MIX_FACT_FUSION.md](../docs/CAPTION_MIX_FACT_FUSION.md). |

New runs write to `runs/`, which git ignores.
