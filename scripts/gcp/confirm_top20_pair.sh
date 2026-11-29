#!/usr/bin/env bash
# Overnight queue on the GPU VM (run from ~/IR-experiments with nohup). See results/retrieval_selector/PROTOCOL.md.
# 1. Arm B pilot again with the question filter (3 targets, 3 rounds, separate checkout ~/IR-experiments-b).
# 2. Confirmation of the top-20 pair on untouched targets 251-350, alternating arms in blocks of 10 targets,
#    so an interrupted night still leaves matched pairs. Same identity across blocks = one run folder per arm.
set -u
cd ~/IR-experiments
LOG=logs/confirm_top20.log
mkdir -p logs
note() { echo "$(date -u '+%F %T') $*" >> "$LOG"; }

if [ "${SKIP_PILOT:-0}" != 1 ]; then
note "START arm B pilot (filtered)"
(cd ~/IR-experiments-b && PYTHONPATH=src .venv/bin/python scripts/run_plugir_live.py --start 30 --targets 3 --states 4 \
   --search facts --selection probe_vlm_written > logs/pilot_probe_vlm_written_filtered.log 2>&1)
note "arm B pilot exit=$?"
fi

for start in $(seq 250 10 340); do
  for arm in probe_vlm probe_retrieval; do
    note "START $arm targets $((start + 1))-$((start + 10))"
    PYTHONPATH=src .venv/bin/python scripts/run_plugir_live.py --start "$start" --targets 10 --search facts \
      --selection "$arm" >> "logs/confirm_${arm}.log" 2>&1
    code=$?
    note "DONE $arm targets $((start + 1))-$((start + 10)) exit=$code"
    if [ "$code" != 0 ]; then note "STOPPED: $arm failed, see logs/confirm_${arm}.log"; exit 1; fi
  done
done
note "ALL DONE"
