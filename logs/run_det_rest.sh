#!/bin/bash
# Queued after logs/run_det_grid.sh: the configuration chosen on the dev splits (results/det_grid_decision.json), one
# deterministic run per budget, on the two remaining budgets of each dataset:
#   ScanQA val 40% / 54% (3,499 / 4,724 tokens), SQA3D test 43% / 56% (3,762 / 4,899 tokens).
# Starts only after "DET ALL_DONE" (the grid's test runs have exited); aborts if the decision failed.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/det_rest.log
echo "queued $(date '+%m-%d %H:%M'), waiting for DET ALL_DONE in logs/det_grid.log" >> $L
until grep -qE "DET ALL_DONE|DECIDE FAILED" logs/det_grid.log 2>/dev/null; do sleep 60; done
if grep -q "DECIDE FAILED" logs/det_grid.log; then echo "ABORT: decision failed $(date +%H:%M)" >> $L; exit 1; fi
CH=$(python -c "import json;print(json.load(open('results/det_grid_decision.json'))['variant'])") || { echo "ABORT: no decision" >> $L; exit 1; }
echo "REST start $(date +%H:%M) variant=$CH" >> $L
SQA="--dataset sqa --json_path data/SQA/SQA_test.json"
trun () {   # tag args budgets
  echo "rest $1 start $(date +%H:%M)" >> $L
  python scripts/emq_lab.py $2 --budgets $3 --settle_s 0 --pca_seed 0 --diag --out results/emq/diem/final_$1.jsonl \
    --variants "$CH" >> logs/final_$1.log 2>&1 || echo "rest $1 FAILED $(date +%H:%M)" >> $L
  echo "rest $1 DONE $(date +%H:%M)" >> $L
}
( trun scanqa_hi "" 3499,4724 ) &
( trun sqa_hi "$SQA" 3762,4899 ) &
wait
echo "REST ALL_DONE $(date +%H:%M)" >> $L
