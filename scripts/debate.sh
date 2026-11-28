#!/usr/bin/env bash
# Leo's Debate (v10) live on targets 151-250 in matched order; same protocol as Agent Probe (all 10 rounds kept).
# Waits for the last Agent Probe block to finish and exports it first. Resumable (startup script reruns it).
# No new block after the cutoff (Sun Nov 29 12:00 EST = 17:00 UTC).   nohup bash scripts/debate.sh &   (from ~/IR-debate)
set -u
cd ~/IR-debate
export PYTHONPATH=src HF_HUB_OFFLINE=1
mkdir -p logs
LOG=logs/debate.log
[ -f logs/debate.lock ] && kill -0 "$(cat logs/debate.lock)" 2>/dev/null && exit 0
echo $$ > logs/debate.lock
note() { echo "$(date -u '+%F %T') $*" >> "$LOG"; }
PY=.venv/bin/python
CUTOFF=$(date -d '2026-11-29 17:00 UTC' +%s)
note "START (boot or rerun); cutoff $(date -u -d @$CUTOFF)"
sudo shutdown -c >/dev/null 2>&1; sudo shutdown -P +2160 >/dev/null 2>&1   # safety cap 36 h

# 1. Finish Agent Probe: wait for its last block, then export the 60 targets.
while pgrep -f "run_plugir_live.py.*probe_vlm|run_debate_live.py" >/dev/null; do sleep 60; done   # also a block left by an older copy of this script
if [ ! -f logs/agent_probe_exported ]; then
  (cd ~/IR-experiments && PYTHONPATH=src .venv/bin/python scripts/export_conversations.py --answerer qwen_vl --selection probe_vlm \
     --output results/conversations/agent_probe_qwenuser_targets_151_250.json \
     --description "Live Agent Probe (probe_vlm, Qwen2.5-VL-3B probe on top 20) + Qwen3-4B questioner, Qwen2.5-VL-3B user, targets 151-210") >> "$LOG" 2>&1
  touch logs/agent_probe_exported
fi

# 2. Debate + fix from 151 to the cutoff.
run_block() {  # $1 arm flag ("" or --fix), $2 start, $3 n
  if [ "$(date +%s)" -gt "$CUTOFF" ]; then note "CUTOFF reached: no new block from target $(($2 + 1)) ${1:-}"; return 2; fi
  note "START Debate${1:+ (fix)} targets $(($2 + 1))-$(($2 + $3))"
  t0=$(date +%s)
  $PY scripts/run_debate_live.py $1 --start "$2" --targets "$3" >> logs/debate_run.log 2>&1
  code=$?
  note "DONE${1:+ (fix)} targets $(($2 + 1))-$(($2 + $3)) exit=$code in $(( ($(date +%s) - t0) / 60 )) min; $(grep -o 'exported [0-9]* conversations' logs/debate_run.log | tail -1)"
  if [ "$code" != 0 ]; then note "STOPPED: run failed (see logs/debate_run.log)"; rm -f logs/debate.lock; exit 1; fi
}
# Original Debate stopped by request on Nov 28 19:5x UTC after 45 complete targets (151-195); the GPU went to Debate + fix.
# for spec in 150:1 151:9 160:10 170:10 180:10 190:10 200:10; do run_block "" ${spec%:*} ${spec#*:} || break; done
for spec in 150:10 160:10 170:10 180:10 190:10 200:10 210:10 220:10 230:10 240:10; do run_block --fix ${spec%:*} ${spec#*:} || break; done
touch logs/debate_done
note "ALL DONE; powering off in 30 min"
rm -f logs/debate.lock
sudo shutdown -c >/dev/null 2>&1; sudo shutdown -P +30 >/dev/null 2>&1
