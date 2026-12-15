#!/bin/bash
# Question-free EMQ improvements at 23% (2,012 tokens), seed 0, full splits, with ablations:
#   A    sal=0.5        SigLIP pooling-probe saliency weight, w = w_cov * s^0.5 (question-free)
#   B    anc=0.4        anchored e-means: coverage skeleton (one 1-medoid per voxel at ~0.4K occupied voxels) frozen,
#                       e-means places the remaining centroids
#   A+B  sal=0.5:anc=0.4
# Reference (no relevance, fixed 0.1 m prior): ScanQA rel23/full_seeded.jsonl, SQA3D rel23/sqa_seeded.jsonl.
# Parameters fixed before any accuracy result. Queued: starts when logs/run_sg_vox.sh has finished.
cd /mnt/data1/cover
echo $$ > logs/run_anchor.pid
while ps -p $(cat logs/run_sg_vox.pid) >/dev/null 2>&1; do sleep 30; done
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
echo "start $(date +%H:%M)" >> logs/anchor.log
# pre-check (3 mesh scenes): empty skeleton-grid cells under plain EMQ vs anchored
python scripts/check_avox_sel.py --anchor --out results/anchor_check.json >> logs/anchor_check.log 2>&1
echo "PRECHECK_DONE $(date +%H:%M) (exit $?)" >> logs/anchor.log
B="wem:pool=full:fill=1:rel=none"
V="$B:sal=0.5,$B:anc=0.4,$B:sal=0.5:anc=0.4"
python scripts/emq_lab.py --budgets 2012 --settle_s 0 --pca_seed 0 --out results/emq/rel23/scanqa_anchor.jsonl \
  --variants "$V" >> logs/anchor.log 2>&1
echo "SCANQA_DONE $(date +%H:%M)" >> logs/anchor.log
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 2012 --settle_s 0 --pca_seed 0 \
  --out results/emq/rel23/sqa_anchor.jsonl --variants "$V" >> logs/anchor.log 2>&1
echo "ALL_DONE $(date +%H:%M)" >> logs/anchor.log
