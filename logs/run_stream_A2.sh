#!/bin/bash
# Stream A2 (user correction: SQA3D budgets are CoVeR's 8/17/26%, i.e. 700/1487/2274 of 8,748 tokens).
# Waits for the running ScanQA 14% DIEM-Q job (pid 3496652), then SQA3D 8% and 26%; then waits for stream B2.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
R="wem:pool=full:fill=1:rel=none"; Q="wem:pool=full:fill=1:rel=l0:diem=128"
SQA="--dataset sqa --json_path data/SQA/SQA_test.json"
while kill -0 3496652 2>/dev/null; do sleep 30; done
echo "scanqa_q_1225 DONE $(date +%H:%M)" >> logs/sweep.log
for K in 700 2274; do
  echo "sqa_$K start $(date +%H:%M)" >> logs/sweep.log
  python scripts/emq_lab.py $SQA --budgets $K --settle_s 0 --pca_seed 0 --diag --out results/emq/diem/sqa_$K.jsonl --variants "cover,$R:diem=128,$Q" >> logs/sweep_sqa_$K.log 2>&1
  echo "sqa_$K DONE $(date +%H:%M)" >> logs/sweep.log
done
until grep -q "sqa_1487 DONE" logs/sweep.log; do sleep 60; done
echo "SWEEP ALL_DONE $(date +%H:%M)" >> logs/sweep.log
