#!/bin/bash
# Stream A (parallel, user request): wait for the running ScanQA 9% job (pid 3258713), then ScanQA 14% DIEM-Q,
# then resume SQA3D 23%. Finally wait for stream B and write SWEEP ALL_DONE (the timing benchmark waits for it).
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
R="wem:pool=full:fill=1:rel=none"; Q="wem:pool=full:fill=1:rel=l0:diem=128"
SQA="--dataset sqa --json_path data/SQA/SQA_test.json"
while kill -0 3258713 2>/dev/null; do sleep 30; done
echo "scanqa_787 DONE $(date +%H:%M)" >> logs/sweep.log
echo "scanqa_q_1225 start $(date +%H:%M)" >> logs/sweep.log
python scripts/emq_lab.py --budgets 1225 --settle_s 0 --pca_seed 0 --diag --out results/emq/diem/scanqa_q_1225.jsonl --variants "cover,$Q" >> logs/sweep_scanqa_q_1225.log 2>&1
echo "scanqa_q_1225 DONE $(date +%H:%M)" >> logs/sweep.log
echo "sqa_2012 start (resume) $(date +%H:%M)" >> logs/sweep.log
python scripts/emq_lab.py $SQA --budgets 2012 --settle_s 0 --pca_seed 0 --diag --out results/emq/diem/sqa_2012.jsonl --variants "cover,$R:diem=128,$Q" >> logs/sweep_sqa_2012.log 2>&1
echo "sqa_2012 DONE $(date +%H:%M)" >> logs/sweep.log
until grep -q "scanqa_2012 DONE" logs/sweep.log; do sleep 60; done
echo "SWEEP ALL_DONE $(date +%H:%M)" >> logs/sweep.log
