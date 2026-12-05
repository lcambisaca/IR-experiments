#!/usr/bin/env bash
# Runs after judge_devin.sh (3B, dialogue text, on the 7B-user chats). Three steps, same prompt and accept_first rule:
#  1. Caption-only arm with the 3B judge on the 7B-user chats (separates model from input; each photo judged once per target).
#  2. Idefics3 check: 20 targets, round 0, top 20. Stop if it doesn't answer the labels or rejects the target
#     (a failure there would reflect the prompt, not the model family).
#  3. Independent judge: Idefics3-8B (Llama 3.1 + SigLIP) on our 160 Qwen-3B-user chats (151-310), top 20, rounds 0-10,
#     skipping later rounds once the judge puts the target at rank 1 (cumulative Hits cannot change).
#   nohup bash scripts/gcp/judge_independent.sh [idefics3|7b] &      (from ~/IR-experiments)
set -u
cd ~/IR-experiments
export PYTHONPATH=src
MODEL=${1:-idefics3}
TAG=_qwenuser160_d20_$MODEL
LOG=logs/judge_$MODEL.log
mkdir -p logs runs/vlm_judge
note() { echo "$(date -u '+%F %T') $*" >> "$LOG"; }
PY=.venv/bin/python
T0=$(date +%s)
mins() { echo $(( ($(date +%s) - T0) / 60 )); }
sudo shutdown -P +660 >/dev/null 2>&1
note "START (safety shutdown in 660 min)"

# 1. Caption-only 3B arm on the 7B-user chats.
note "START 3B caption-only on the 7B-user chats, depth 50 (cap 120 min)"
HF_HUB_OFFLINE=1 timeout 120m $PY scripts/vlm_judge.py rerank --model 3b --depth 50 --caption-only --tag _devin119_caption \
  --conversations results/conversations/plugir_qwen_vl_user_targets_31_150.json >> logs/judge_devin_caption.log 2>&1
note "DONE caption-only exit=$?"

n=$(ls data/images/unlabeled2017 | wc -l)
note "COCO images on disk: $n"
if [ "$n" -lt 120000 ]; then
  note "downloading COCO unlabeled2017"
  wget -q -O ~/unlabeled2017.zip http://images.cocodataset.org/zips/unlabeled2017.zip && \
  (cd data/images && $PY -c "import zipfile,os;z=zipfile.ZipFile(os.path.expanduser('~/unlabeled2017.zip'));[z.extract(m,'.') for m in z.namelist() if m.endswith('.jpg') and not os.path.exists(m)]") && \
  rm -f ~/unlabeled2017.zip
  note "COCO images now: $(ls data/images/unlabeled2017 | wc -l)"
fi

$PY -c "import sys;sys.path.insert(0,'scripts');from vlm_judge import MODELS;from huggingface_hub import snapshot_download;print(snapshot_download(MODELS['$MODEL']))" >> "$LOG" 2>&1
note "model download exit=$?"
export HF_HUB_OFFLINE=1

CONV="results/conversations/plugir_qwen_qwenuser_targets_151_250.json results/conversations/plugir_qwen_qwenuser_targets_251_plus.json"

# 2. Check: 20 targets at round 0 (same tag, so the full run reuses these rows).
note "START check: $MODEL, 20 targets, round 0, top 20"
$PY scripts/vlm_judge.py rerank --model $MODEL --depth 20 --rounds 0 --limit 20 --tag $TAG --conversations $CONV >> logs/judge_${MODEL}_rerank.log 2>&1
note "check exit=$?"
$PY - "$TAG" "$MODEL" >> "$LOG" 2>&1 <<'EOF'
import json, sys, collections
tag, model = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(f"runs/vlm_judge/rerank_{model}{tag}.jsonl") if '"round": 0,' in l]
tgt = [r for r in rows if r["kind"] == "target"]; other = [r for r in rows if r["kind"] == "other"]
acc = lambda xs: sum(r["label"] == "accept" for r in xs) / max(len(xs), 1)
mass = sum(r["label_mass"] for r in rows) / max(len(rows), 1)
print(f"CHECK rows {len(rows)} labels {dict(collections.Counter(r['label'] for r in rows))} target accept {acc(tgt):.2f} "
      f"(n={len(tgt)}) wrong accept {acc(other):.2f} mean label_mass {mass:.2f}")
ok = len(tgt) >= 5 and acc(tgt) >= 0.5 and acc(other) <= 0.8 and mass >= 0.3
print("CHECK PASSED" if ok else "CHECK FAILED"); open("logs/check_ok", "w").write("1" if ok else "0")
EOF
if [ "$(cat logs/check_ok 2>/dev/null)" != 1 ]; then
  note "CHECK FAILED: not running the full $MODEL rerank; powering off in 20 min"
  sudo shutdown -P +20 >/dev/null 2>&1; exit 1
fi

# 3. Full run.
left=$(( 640 - $(mins) ))
note "START rerank $MODEL depth 20, stop at rank 1 (cap ${left} min)"
timeout "${left}m" $PY scripts/vlm_judge.py rerank --model $MODEL --depth 20 --stop-rank1 --tag $TAG --conversations $CONV >> logs/judge_${MODEL}_rerank.log 2>&1
note "DONE rerank exit=$? (124 = time cap; finished targets still score)"
note "ALL DONE after $(mins) min; powering off in 20 min"
sudo shutdown -P +20 >/dev/null 2>&1
