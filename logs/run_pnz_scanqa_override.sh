#!/bin/bash
# User-requested (2026-12-13 17:4x) exploratory ScanQA test run of PnZ in parallel with the dev calibration, overriding
# the dev gate. Config pnz0.5,2 = best mean KL among PnZ configs on the dev cells available (SQA3D val); P from the
# ScanQA dev median question length (10 rows).
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/pnz.log
echo "scanqa-override start $(date '+%m-%d %H:%M') pid $$ (gate override, exploratory, config pnz0.5,2)" >> $L
for attempt in 1 2 3 4 5; do
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 18000 ] && break
    sleep 60
  done
  echo "scanqa-override attempt $attempt $(date '+%m-%d %H:%M') (free ${free} MiB)" >> $L
  if python scripts/eval_pnz.py --config pnz0.5,2 --nq_median 10 --budgets 394,787 --seeds 0 \
       --out results/emq/pnz/pnz_scanqa.jsonl >> logs/pnz_scanqa.log 2>&1; then
    echo "scanqa-override DONE $(date '+%m-%d %H:%M')" >> $L
    exit 0
  fi
  echo "scanqa-override FAILED attempt $attempt $(date '+%m-%d %H:%M')" >> $L
  grep -q "pre-check failed" logs/pnz_scanqa.log && { echo "scanqa-override PRECHECK FAILED" >> $L; exit 1; }
  sleep 120
done
echo "scanqa-override GAVE UP $(date '+%m-%d %H:%M')" >> $L
