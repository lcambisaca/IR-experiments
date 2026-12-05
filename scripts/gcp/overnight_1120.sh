#!/usr/bin/env bash
# Night of Nov 20: vision judge sanity test, every-round rerank, and the Qwen-user baseline. Run from ~/IR-experiments with nohup.
# 1. Vision judge sanity test: accept/partial/reject on target vs near misses vs random photos (3B, then 7B).
# 2. Rerank PlugIR's top 50 at every round of the saved PlugIR runs on targets 151-250 with the better judge.
# 3. PlugIR with Qwen2.5-VL as the simulated user (instead of BLIP-2), targets 151-250 in blocks of 10,
#    matched to the existing PlugIR + BLIP-2 run on the same targets. Runs until the VM's safety shutdown.
set -u
cd ~/IR-experiments
LOG=logs/overnight_matan.log
mkdir -p logs runs/vlm_judge
note() { echo "$(date -u '+%F %T') $*" >> "$LOG"; }
export PYTHONPATH=src
PY=.venv/bin/python
CONV=results/conversations/plugir_qwen_targets_151_250.json

note "START packing earlier results (arm B + paused pair)"
(cd ~ && tar czf /tmp/vm_results.tgz --exclude="*.jpg" --exclude="*.png" --exclude="*.pt" --exclude="*.npy" \
  IR-experiments-b/runs/live_upstream/9ad30303c801fd267d1b IR-experiments-b/logs \
  IR-experiments/runs/live_upstream/d47f0dc9c10d57261c73 IR-experiments/runs/live_upstream/06d35150c4ddf7b6459a \
  IR-experiments/logs 2>/dev/null)
note "packed $(du -h /tmp/vm_results.tgz | cut -f1)"

note "START sanity 3b"
HF_HUB_OFFLINE=1 $PY scripts/vlm_judge.py sanity --model 3b --conversations $CONV >> logs/judge_sanity_3b.log 2>&1
code=$?; note "DONE sanity 3b exit=$code"
if [ "$code" != 0 ]; then note "STOPPED: sanity 3b failed"; exit 1; fi

free=$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9)
if [ "$free" -gt 30 ]; then
  note "START sanity 7b (downloads ~16 GB once; free ${free}G)"
  HF_HUB_OFFLINE=0 timeout 90m $PY scripts/vlm_judge.py sanity --model 7b --conversations $CONV >> logs/judge_sanity_7b.log 2>&1
  note "DONE sanity 7b exit=$?"
else
  note "SKIP sanity 7b: only ${free}G free"
fi

$PY scripts/vlm_judge.py choose > runs/vlm_judge/choice.txt 2>&1
model=$($PY -c "import json;print(json.load(open('runs/vlm_judge/choice.json'))['chosen'])")
note "CHOSEN judge $model"

note "START rerank $model on 151-250"
HF_HUB_OFFLINE=1 timeout 270m $PY scripts/vlm_judge.py rerank --model "$model" --conversations $CONV >> logs/judge_rerank.log 2>&1
note "DONE rerank exit=$? (124 = time cap; partial targets still score)"
$PY scripts/vlm_judge.py score --model "$model" >> logs/judge_score.log 2>&1
note "SCORED rerank exit=$?"

for start in $(seq 150 10 240); do
  note "START qwen-user PlugIR targets $((start + 1))-$((start + 10))"
  $PY scripts/run_plugir_live.py --start "$start" --targets 10 --answerer qwen_vl >> logs/qwen_user_plugir.log 2>&1
  code=$?
  note "DONE qwen-user PlugIR targets $((start + 1))-$((start + 10)) exit=$code"
  if [ "$code" != 0 ]; then note "STOPPED: qwen-user PlugIR failed"; exit 1; fi
done
note "ALL DONE"
