#!/bin/bash
# DIEM on ScanQA val (4,675 questions), budget 3499, seed 0. CoVeR and DIEM (rank 128, lam 1) in the SAME job.
# Same fixed DIEM configuration as the SQA3D runs (docs/diem_results.md). Question-free, training-free,
# no LLM forward before selection. Plain question-free EMQ not included (user rule).
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
R="wem:pool=full:fill=1:rel=none"
echo "diem scanqa 3499 start $(date +%H:%M)" >> logs/diem_sq.log
python scripts/emq_lab.py --budgets 3499 --settle_s 0 --pca_seed 0 --diag \
  --out results/emq/diem/scanqa_3499.jsonl --variants "cover,$R:diem=128" >> logs/diem_sq_3499.log 2>&1
echo "diem scanqa 3499 DONE $(date +%H:%M)" >> logs/diem_sq.log
