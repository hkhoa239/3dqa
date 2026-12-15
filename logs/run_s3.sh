#!/bin/bash
cd /mnt/data1/cover
source .venv/bin/activate
# wait for the 24-view ScanQA run to release the GPU
until grep -qE "ALL_DONE" logs/s2b_k1225_f24.log; do sleep 30; done
# SQA3D test (paper protocol: eval_sqa.py prompt, situation+question with no space), 12 views, 1225 tokens
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 1225 --stride 3 --tag s3_sqa_k1225 \
  --variants "cover,emq0:fill=1,top:pool=p5x:e=0,wem:pool=p5x:fill=1,top:e=0:fill=1,wem:fill=1,wem:fill=1:q=last" \
  > logs/s3_sqa_k1225.log 2>&1
# CoVeR at 40% on the same questions (reference point)
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 3499 --stride 3 --tag s3_sqa_k3499 \
  --variants "cover,emq0:fill=1" > logs/s3_sqa_k3499.log 2>&1
echo ALL_DONE >> logs/s3_sqa_k3499.log
