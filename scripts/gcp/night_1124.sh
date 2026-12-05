#!/usr/bin/env bash
# Night of Nov 24 (10 h): more targets for the Qwen-user PlugIR baseline, then the single-photo vision rerank.
# 1. PlugIR + Qwen3-4B with Qwen2.5-VL-3B as the simulated user, targets 251-310 in blocks of 10
#    (same settings as targets 151-250; a block starts only if there is time left for it and the rerank).
# 2. Export the finished conversations and rerank PlugIR's top 50 at every round with the 3B judge.
# Run from ~/IR-experiments with nohup. The VM powers off at 10 h whatever happens.
set -u
cd ~/IR-experiments
export PYTHONPATH=src HF_HUB_OFFLINE=1
LOG=logs/night_1124.log
mkdir -p logs runs/vlm_judge
note() { echo "$(date -u '+%F %T') $*" >> "$LOG"; }
PY=.venv/bin/python
T0=$(date +%s)
mins() { echo $(( ($(date +%s) - T0) / 60 )); }
sudo shutdown -P +600 >/dev/null 2>&1
note "START night (safety shutdown in 600 min)"

for start in 250 260 270 280 290 300; do
  if [ "$(mins)" -gt 350 ]; then note "SKIP blocks from target $((start + 1)): $(mins) min used, keeping time for the rerank"; break; fi
  note "START qwen-user PlugIR targets $((start + 1))-$((start + 10))"
  $PY scripts/run_plugir_live.py --start "$start" --targets 10 --answerer qwen_vl >> logs/night_plugir.log 2>&1
  code=$?
  note "DONE qwen-user PlugIR targets $((start + 1))-$((start + 10)) exit=$code"
  if [ "$code" != 0 ]; then note "STOPPED blocks: PlugIR failed"; break; fi
done

CONV=results/conversations/plugir_qwen_qwenuser_targets_251_plus.json
$PY scripts/export_conversations.py --answerer qwen_vl \
  --exclude results/conversations/plugir_qwen_qwenuser_targets_151_250.json \
  --output $CONV --description "Live PlugIR + Qwen3-4B with Qwen2.5-VL-3B as simulated user, targets 251+" >> "$LOG" 2>&1
note "EXPORTED exit=$?"

left=$(( 585 - $(mins) ))
note "START rerank 3b on new targets (cap ${left} min)"
timeout "${left}m" $PY scripts/vlm_judge.py rerank --model 3b --tag _qwenuser251 --conversations $CONV >> logs/night_rerank.log 2>&1
note "DONE rerank exit=$? (124 = time cap; finished targets still score)"
$PY scripts/vlm_judge.py score --model 3b --tag _qwenuser251 >> logs/night_rerank.log 2>&1
note "SCORED rerank exit=$?"
note "ALL DONE after $(mins) min; powering off in 20 min"
sudo shutdown -P +20 >/dev/null 2>&1
