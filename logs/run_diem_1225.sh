#!/bin/bash
# DIEM primary experiment (docs/diem_results.md): SQA3D full test split (3,519 questions), budget 1225, seed 0.
# CoVeR, original question-free EMQ and DIEM (rank 128, lam 1, equal K/V after trace normalization) in the SAME job.
# Question-free, training-free, no LLM forward before selection. --diag: per-variant peak memory + selection hash.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
R="wem:pool=full:fill=1:rel=none"
WAIT_FOR_FULL=${WAIT_FOR_FULL:-0}
if [ "$WAIT_FOR_FULL" = "1" ]; then until grep -q "full sqa DONE" logs/full.log; do sleep 60; done; fi
echo "diem 1225 start $(date +%H:%M)" >> logs/diem.log
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 1225 --settle_s 0 --pca_seed 0 --diag \
  --out results/emq/diem/sqa_1225.jsonl --variants "cover,$R,$R:diem=128" >> logs/diem_1225.log 2>&1
echo "diem 1225 DONE $(date +%H:%M)" >> logs/diem.log
