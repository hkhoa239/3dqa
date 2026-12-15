#!/bin/bash
# SQA3D screen 2 (same 1,173 questions as screen 1), 23%, seed 0, no relevance: how EMQ spends the budget.
# app=1 appearance equalization; vrel=b view-level SigLIP prior; lam appearance-vs-geometry weight; vox coverage voxel.
cd /mnt/data1/cover
echo $$ > logs/run_sqa_screen2.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
B="wem:pool=full:fill=1:rel=none"
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 2012 --settle_s 0 --pca_seed 0 \
  --stride 3 --out results/emq/rel23/sqa_screen2.jsonl \
  --variants "$B:app=1,$B:vrel=0.5,$B:vrel=1,$B:lam=2,$B:lam=0.5,$B:vox=0.2,$B:vox=0.05" \
  >> logs/sqa_screen2.log 2>&1
echo ALL_DONE >> logs/sqa_screen2.log
