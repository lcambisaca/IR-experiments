#!/usr/bin/env bash
# Agent Probe (answer-entropy question selection, probe = Qwen2.5-VL-3B on the current top 20) with the
# Qwen2.5-VL-3B simulated user, live, on targets 151-250 in the fixed saved order (blocks of 10, no picking).
# Control: the saved plain PlugIR + Qwen run with the same user (results/conversations/plugir_qwen_qwenuser_targets_151_250.json).
# Only question selection differs. Every round is kept (no stopping at the first hit).
# Resumable: rerunning continues from checkpoints (also started by the VM's startup script after a spot preemption).
# No new block starts after the cutoff (Sun Nov 29 12:00 EST = 17:00 UTC); finished targets form the reported prefix.
#   nohup bash scripts/gcp/agent_probe.sh &      (from ~/IR-experiments)
set -u
cd ~/IR-experiments
export PYTHONPATH=src HF_HUB_OFFLINE=1
LOG=logs/agent_probe.log
mkdir -p logs
[ -f logs/agent_probe.lock ] && kill -0 "$(cat logs/agent_probe.lock)" 2>/dev/null && exit 0
echo $$ > logs/agent_probe.lock
note() { echo "$(date -u '+%F %T') $*" >> "$LOG"; }
PY=.venv/bin/python
CUTOFF=$(date -d '2026-11-29 17:00 UTC' +%s)
OUT=results/conversations/agent_probe_qwenuser_targets_151_250.json
note "START (boot or rerun); cutoff $(date -u -d @$CUTOFF)"
sudo shutdown -P +2700 >/dev/null 2>&1   # safety cap 45 h from this start

export_done() {
  $PY scripts/export_conversations.py --answerer qwen_vl --selection probe_vlm --output $OUT \
    --description "Live Agent Probe (probe_vlm, Qwen2.5-VL-3B probe on top 20) + Qwen3-4B questioner, Qwen2.5-VL-3B user, targets 151-250" >> "$LOG" 2>&1
}

for start in 150 155 $(seq 160 10 240); do
  n=$([ "$start" -lt 160 ] && echo 5 || echo 10)   # first two blocks of 5: early timing check
  if [ "$(date +%s)" -gt "$CUTOFF" ]; then note "CUTOFF reached: no new block from target $((start + 1))"; break; fi
  note "START Agent Probe targets $((start + 1))-$((start + n))"
  t0=$(date +%s)
  $PY scripts/run_plugir_live.py --start "$start" --targets "$n" --selection probe_vlm --answerer qwen_vl >> logs/agent_probe_run.log 2>&1
  code=$?
  note "DONE targets $((start + 1))-$((start + n)) exit=$code in $(( ($(date +%s) - t0) / 60 )) min"
  export_done
  if [ "$code" != 0 ]; then note "STOPPED: run failed (see logs/agent_probe_run.log)"; rm -f logs/agent_probe.lock; exit 1; fi
done
touch logs/agent_probe_done
note "ALL DONE; powering off in 30 min"
rm -f logs/agent_probe.lock
sudo shutdown -P +30 >/dev/null 2>&1
