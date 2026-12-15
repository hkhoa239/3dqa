#!/bin/bash
# Answer the ScanNet questions the last round skipped (frames written seconds before; all prepared now).
cd /mnt/data1/cover
echo $$ > logs/run_openeqa_finish.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python scripts/emq_lab.py --dataset openeqa --budgets 700,1487,2274,3762,4899 --tag full \
  --variants "cover,wem:pool=full:fill=1" --settle_s 0
echo ALL_DONE
