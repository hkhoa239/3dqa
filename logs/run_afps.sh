#!/bin/bash
# CoVeR-anchored e-means on QUESTION-FREE EMQ (rel=none: no LLM before selection, no question), seed 0, full splits.
#   afps=alpha: round(alpha*K) anchors = CoVeR's geometric selection (voxel skeleton + 3D FPS) over EMQ's valid
#   tokens, frozen; e-means places the remaining (1-alpha)K (docs/emq_math.md §9.11).
#   alpha = 0.75 is the label-free pick (smallest alpha with 3D tail coverage within ~5% of CoVeR's on 7 scenes);
#   alpha = 0.5 is run alongside for the dose-response. 9% + 14% first (user request).
cd /mnt/data1/cover
echo $$ > logs/run_afps.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
mkdir -p results/emq/afps
R="wem:pool=full:fill=1:rel=none"
echo "start $(date +%H:%M)" >> logs/afps.log
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 787,1225 --settle_s 0 --pca_seed 0 \
  --out results/emq/afps/sqa_low.jsonl --variants "$R:afps=0.75,$R:afps=0.5" >> logs/afps_sqa_low.log 2>&1
echo "SQA_LOW_DONE $(date +%H:%M)" >> logs/afps.log
python scripts/emq_lab.py --budgets 787,1225 --settle_s 0 --pca_seed 0 --out results/emq/afps/scanqa_low.jsonl \
  --variants "$R:afps=0.75,$R:afps=0.5" >> logs/afps_scanqa_low.log 2>&1
echo "ALL_DONE $(date +%H:%M)" >> logs/afps.log
