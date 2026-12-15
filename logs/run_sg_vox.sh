#!/bin/bash
# SigLIP relevance + appearance equalization (rel=sgL:app=1) with the coverage prior at fixed 0.3 / 0.4 m and
# adaptive c=0.4 / 1 (avox: ~c*K occupied voxels), 23% = 2,012 tokens, seed 0, full splits.
# Reference (fixed 0.1 m): ScanQA rel23/full_seeded.jsonl, SQA3D rel23/sqa_seeded.jsonl.
# Queued: starts when logs/run_avox.sh (question-free voxel comparison) has finished.
cd /mnt/data1/cover
echo $$ > logs/run_sg_vox.pid
while ps -p $(cat logs/run_avox.pid) >/dev/null 2>&1; do sleep 30; done
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
B="wem:pool=full:fill=1:rel=sgL:app=1"
V="$B:vox=0.3,$B:vox=0.4,$B:avox=0.4,$B:avox=1"
echo "start $(date +%H:%M)" >> logs/sg_vox.log
python scripts/emq_lab.py --budgets 2012 --settle_s 0 --pca_seed 0 --out results/emq/rel23/scanqa_sg_vox.jsonl \
  --variants "$V" >> logs/sg_vox.log 2>&1
echo "SCANQA_DONE $(date +%H:%M)" >> logs/sg_vox.log
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 2012 --settle_s 0 --pca_seed 0 \
  --out results/emq/rel23/sqa_sg_vox.jsonl --variants "$V" >> logs/sg_vox.log 2>&1
echo "ALL_DONE $(date +%H:%M)" >> logs/sg_vox.log
