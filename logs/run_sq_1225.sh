#!/bin/bash
# ScanQA val (4,675), budget 1225, seed 0: the two SQA3D winners of the 8-idea study (docs/emq_math.md §9.14) plus CoVeR in
# the same job. Both question-free with no LLM before selection (rel=none): sal=0.5 (best at 14%), bal=1 (best at 40%).
cd /mnt/data1/cover
echo $$ > logs/run_sq_1225.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
R="wem:pool=full:fill=1:rel=none"
echo "scanqa 1225 start $(date +%H:%M)" >> logs/sq.log
python scripts/emq_lab.py --budgets 1225 --settle_s 0 --pca_seed 0 --out results/emq/s8/scanqa_1225.jsonl \
  --variants "cover,$R:sal=0.5,$R:bal=1" >> logs/sq_1225.log 2>&1
echo "scanqa 1225 DONE $(date +%H:%M)" >> logs/sq.log
