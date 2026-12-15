#!/bin/bash
# OpenEQA (EM-EQA), ScanNet episodes (1,079 questions in 89 episodes, 12 views from scripts/openeqa_prepare.py; the HM3D
# episodes have no depth/pose here): the configuration chosen on the dev splits, one deterministic run per budget, at the
# SQA3D / published OpenEQA budgets 8/17/26/43/56% = 700/1487/2274/3762/4899 tokens. Free-form answers are stored for
# LLM-Match scoring later (scripts/openeqa_export.py + logs/run_openeqa_lmatch.sh); CoVeR's answers at the same budgets
# are already in results/emq/full_openeqa.jsonl.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/openeqa_det.log
CH=$(python -c "import json;print(json.load(open('results/det_grid_decision.json'))['variant'])") || { echo "ABORT: no decision" >> $L; exit 1; }
echo "OPENEQA start $(date '+%m-%d %H:%M') variant=$CH" >> $L
orun () {   # tag budgets
  echo "openeqa $1 start $(date +%H:%M)" >> $L
  python scripts/emq_lab.py --dataset openeqa --budgets $2 --settle_s 0 --pca_seed 0 --diag \
    --out results/emq/diem/final_$1.jsonl --variants "$CH" >> logs/final_$1.log 2>&1 || echo "openeqa $1 FAILED $(date +%H:%M)" >> $L
  echo "openeqa $1 DONE $(date +%H:%M)" >> $L
}
( orun openeqa 700,1487,2274 ) &
( orun openeqa_hi 3762,4899 ) &
wait
echo "OPENEQA ALL_DONE $(date +%H:%M)" >> $L
