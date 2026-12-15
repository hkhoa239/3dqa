#!/bin/bash
# EMQ at 23% (2,012 tokens) on the full ScanQA val and SQA3D test splits. Skips every question that already has
# wem@2012: the subset runs (s8) and the first 1,758 new ScanQA questions (run at all 7 budgets). Resumable.
cd /mnt/data1/cover
echo $$ > logs/run_full_emq23.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
V="wem:pool=full:fill=1"
python scripts/emq_lab.py --budgets 2012 --tag full_emq23 --variants "$V" --settle_s 0 \
  --skip_from results/emq/s8_scanqa_hibud_scanqa.jsonl,results/emq/full_emq_scanqa.jsonl >> logs/full_emq23_scanqa.log 2>&1
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 2012 --tag full_emq23 --variants "$V" \
  --settle_s 0 --skip_from results/emq/s8_sqa_hibud_sqa.jsonl,results/emq/full_emq_sqa.jsonl >> logs/full_emq23_sqa.log 2>&1
echo ALL_DONE >> logs/full_emq23_sqa.log
