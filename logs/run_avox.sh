#!/bin/bash
# Fixed vs adaptive coverage voxel, question-free EMQ (no relevance), 23% = 2,012 tokens, seed 0.
# avox=c: voxel edge chosen per scene so that ~c*K voxels are occupied (c fixed in advance: 0.4 and 1).
# Checked before this run (scripts/check_avox*.py): bisection within +-5% of c*K, Lemma 1 exact.
# 1) ScanQA val (4,675): fixed 0.3 m, adaptive c=0.4, adaptive c=1 (fixed 0.1 m: rel23/full_seeded.jsonl)
# 2) SQA3D test (3,519): adaptive c=0.4 / 1 (fixed 0.1: sqa_seeded; fixed 0.3/0.4: sqa_screen3 + sqa_vox_heldout)
cd /mnt/data1/cover
echo $$ > logs/run_avox.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
B="wem:pool=full:fill=1:rel=none"
python scripts/emq_lab.py --budgets 2012 --settle_s 0 --pca_seed 0 --out results/emq/rel23/scanqa_vox.jsonl \
  --variants "$B:vox=0.3,$B:avox=0.4,$B:avox=1" >> logs/avox.log 2>&1
echo SCANQA_DONE >> logs/avox.log
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 2012 --settle_s 0 --pca_seed 0 \
  --out results/emq/rel23/sqa_avox.jsonl --variants "$B:avox=0.4,$B:avox=1" >> logs/avox.log 2>&1
echo ALL_DONE >> logs/avox.log
