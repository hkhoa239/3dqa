#!/bin/bash
# CoVeR on the full SQA3D test split at 9/14/40/54% (787/1225/3499/4724 tokens), paired with full-split EMQ.
# Sync-free FPS (--cover_nosync) selects the same tokens as the released code; skips the 1,173-question subset.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 787,1225,3499,4724 \
  --tag full_cover --variants cover --cover_nosync \
  --skip_from results/emq/s7_sqa_lowbud_sqa.jsonl,results/emq/s8_sqa_hibud_sqa.jsonl >> logs/full_cover_sqa.log 2>&1
echo ALL_DONE >> logs/full_cover_sqa.log
