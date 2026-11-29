#!/usr/bin/env bash
# Reconcile with Devin's run: rerank Devin's 119 saved chats (targets 31-150, Qwen2.5-VL-7B user) with our
# 3B single-photo judge (BLIP top 50, dialogue text), then start the Idefics3 independence test.
#   nohup bash scripts/gcp/judge_devin.sh &      (from ~/IR-experiments)
set -u
cd ~/IR-experiments
export PYTHONPATH=src HF_HUB_OFFLINE=1
LOG=logs/judge_devin.log
mkdir -p logs runs/vlm_judge
note() { echo "$(date -u '+%F %T') $*" >> "$LOG"; }
sudo shutdown -P +600 >/dev/null 2>&1
note "START 3B rerank on Devin's 119 chats, depth 50 (cap 300 min)"
timeout 300m .venv/bin/python scripts/vlm_judge.py rerank --model 3b --depth 50 --tag _devin119 \
  --conversations results/conversations/plugir_qwen_vl_user_targets_31_150.json >> logs/judge_devin_rerank.log 2>&1
note "DONE rerank exit=$?"
.venv/bin/python scripts/vlm_judge.py score --model 3b --depth 50 --tag _devin119 >> logs/judge_devin_rerank.log 2>&1
note "SCORED exit=$?; starting Idefics3 test"
unset HF_HUB_OFFLINE
bash scripts/gcp/judge_independent.sh idefics3
