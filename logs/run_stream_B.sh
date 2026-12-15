#!/bin/bash
# Stream B (parallel, user request): ScanQA 23%, CoVeR + DIEM + DIEM-Q in the same job.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
R="wem:pool=full:fill=1:rel=none"; Q="wem:pool=full:fill=1:rel=l0:diem=128"
echo "scanqa_2012 start $(date +%H:%M)" >> logs/sweep.log
python scripts/emq_lab.py --budgets 2012 --settle_s 0 --pca_seed 0 --diag --out results/emq/diem/scanqa_2012.jsonl --variants "cover,$R:diem=128,$Q" >> logs/sweep_scanqa_2012.log 2>&1
echo "scanqa_2012 DONE $(date +%H:%M)" >> logs/sweep.log
