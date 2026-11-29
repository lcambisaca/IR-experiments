#!/usr/bin/env bash
# Arm B (probe_vlm_written) on untouched targets 251-350, blocks of 10, from ~/IR-experiments-b. Stops at the first failure.
set -u
cd ~/IR-experiments-b
LOG=logs/arm_b.log
mkdir -p logs
note() { echo "$(date -u '+%F %T') $*" >> "$LOG"; }
for start in $(seq 250 10 340); do
  note "START probe_vlm_written targets $((start + 1))-$((start + 10))"
  PYTHONPATH=src .venv/bin/python scripts/run_plugir_live.py --start "$start" --targets 10 --search facts \
    --selection probe_vlm_written >> logs/arm_b_probe_vlm_written.log 2>&1
  code=$?
  note "DONE targets $((start + 1))-$((start + 10)) exit=$code"
  if [ "$code" != 0 ]; then note "STOPPED: see logs/arm_b_probe_vlm_written.log"; exit 1; fi
done
note "ALL DONE"
