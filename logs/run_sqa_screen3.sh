#!/bin/bash
# SQA3D screen 3 (same 1,173 questions), 23%, seed 0. Question-independent only (nothing reads the question).
# Follows screen 2's lead (coverage voxel 0.2 m: +14 vs 0.1 m): larger voxels, and 0.2 m combined with
# lam (appearance weight), app (appearance equalization), sal (SigLIP pooling saliency), cov (prior exponent).
cd /mnt/data1/cover
echo $$ > logs/run_sqa_screen3.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
B="wem:pool=full:fill=1:rel=none"
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 2012 --settle_s 0 --pca_seed 0 \
  --stride 3 --out results/emq/rel23/sqa_screen3.jsonl \
  --variants "$B:vox=0.3,$B:vox=0.4,$B:vox=0.2:lam=0.5,$B:vox=0.2:app=2,$B:vox=0.2:sal=0.5,$B:vox=0.2:cov=1.5,$B:sal=0.5" \
  >> logs/sqa_screen3.log 2>&1
echo ALL_DONE >> logs/sqa_screen3.log
