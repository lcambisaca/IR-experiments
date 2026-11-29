#!/usr/bin/env bash
# Validation on new targets 311-410 (never looked at). Same settings as targets 151-310:
# PlugIR + Qwen3-4B questioner, Qwen2.5-VL-3B simulated user, BLIP retriever; then the 3B single-photo judge
# over PlugIR's top 50 at every round (offline replay; arms are scored later with no GPU).
# Works in chunks of 50 targets: 5 blocks of 10 conversations, export, judge (the judge resumes finished rows),
# so each chunk is fully scored even if the run is stopped early.
#   nohup bash scripts/gcp/more_targets.sh [first_start=310] [last_start=400] &     (from ~/IR-experiments)
set -u
cd ~/IR-experiments
export PYTHONPATH=src HF_HUB_OFFLINE=1
FIRST=${1:-310}; LAST=${2:-400}
LOG=logs/more_targets.log
mkdir -p logs runs/vlm_judge
note() { echo "$(date -u '+%F %T') $*" >> "$LOG"; }
PY=.venv/bin/python
T0=$(date +%s)
mins() { echo $(( ($(date +%s) - T0) / 60 )); }
sudo shutdown -P +1320 >/dev/null 2>&1
note "START targets $((FIRST + 1))-$((LAST + 10)) (safety shutdown in 1320 min)"
CONV=results/conversations/plugir_qwen_qwenuser_targets_311_plus.json
OLD="results/conversations/plugir_qwen_qwenuser_targets_151_250.json results/conversations/plugir_qwen_qwenuser_targets_251_plus.json"

judge() {
  $PY scripts/export_conversations.py --answerer qwen_vl --exclude $OLD --output $CONV \
    --description "Live PlugIR + Qwen3-4B with Qwen2.5-VL-3B as simulated user, targets 311+ (validation)" >> "$LOG" 2>&1
  note "EXPORTED exit=$? ($(mins) min)"
  $PY scripts/vlm_judge.py rerank --model 3b --tag _qwenuser311 --conversations $CONV >> logs/more_rerank.log 2>&1
  note "JUDGED exit=$? ($(mins) min)"
}

n=0
for start in $(seq "$FIRST" 10 "$LAST"); do
  note "START PlugIR targets $((start + 1))-$((start + 10))"
  $PY scripts/run_plugir_live.py --start "$start" --targets 10 --answerer qwen_vl >> logs/more_plugir.log 2>&1
  code=$?
  note "DONE PlugIR targets $((start + 1))-$((start + 10)) exit=$code ($(mins) min)"
  if [ "$code" != 0 ]; then note "STOPPED: PlugIR failed"; break; fi
  n=$((n + 1))
  if [ $((n % 5)) = 0 ]; then judge; fi
done
judge
$PY scripts/vlm_judge.py score --model 3b --tag _qwenuser311 >> logs/more_rerank.log 2>&1
note "ALL DONE after $(mins) min; powering off in 20 min"
sudo shutdown -P +20 >/dev/null 2>&1
