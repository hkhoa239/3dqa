#!/bin/bash
# Stream B2: after the running ScanQA 23% job (stream B) finishes, SQA3D 17% (1,487 tokens).
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
R="wem:pool=full:fill=1:rel=none"; Q="wem:pool=full:fill=1:rel=l0:diem=128"
SQA="--dataset sqa --json_path data/SQA/SQA_test.json"
until grep -q "scanqa_2012 DONE" logs/sweep.log; do sleep 60; done
echo "sqa_1487 start $(date +%H:%M)" >> logs/sweep.log
python scripts/emq_lab.py $SQA --budgets 1487 --settle_s 0 --pca_seed 0 --diag --out results/emq/diem/sqa_1487.jsonl --variants "cover,$R:diem=128,$Q" >> logs/sweep_sqa_1487.log 2>&1
echo "sqa_1487 DONE $(date +%H:%M)" >> logs/sweep.log
