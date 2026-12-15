#!/bin/bash
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
V="cover,top:pool=full:e=0,wem:pool=full:fill=1"
# ScanQA val, same 1169 questions (every 4th); 1225 already done in s4
python scripts/emq_lab.py --budgets 2012,3499,4724 --stride 4 --tag s8_scanqa_hibud --variants "$V" \
  > logs/s8_scanqa_hibud.log 2>&1
echo ALL_DONE >> logs/s8_scanqa_hibud.log
# SQA3D test, same 1173 questions (every 3rd), official prompt
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 1225,2012,3499,4724 --stride 3 \
  --tag s8_sqa_hibud --variants "$V" > logs/s8_sqa_hibud.log 2>&1
echo ALL_DONE >> logs/s8_sqa_hibud.log
