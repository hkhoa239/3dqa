#!/bin/bash
# Full-split check of the question-free coverage voxel (seed 0, 23% = 2,012 tokens, no relevance, nothing reads
# the question). SQA3D: only the 2,346 questions not used by the screens (held out), then all ScanQA val.
cd /mnt/data1/cover
echo $$ > logs/run_vox_full.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
B="wem:pool=full:fill=1:rel=none"
V="$B:vox=0.3,$B:vox=0.4"
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 2012 --settle_s 0 --pca_seed 0 \
  --skip_from results/emq/rel23/sqa_screen3.jsonl --out results/emq/rel23/sqa_vox_heldout.jsonl --variants "$V" \
  >> logs/vox_full.log 2>&1
echo SQA_DONE >> logs/vox_full.log
python scripts/emq_lab.py --budgets 2012 --settle_s 0 --pca_seed 0 --out results/emq/rel23/scanqa_vox.jsonl \
  --variants "$V" >> logs/vox_full.log 2>&1
echo ALL_DONE >> logs/vox_full.log
