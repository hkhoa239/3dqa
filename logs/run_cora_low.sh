#!/bin/bash
# CORA's two lowest budgets, which our runs did not cover: ScanQA 4.5% (K = 394) and SQA3D 4% (K = 350), 8,748 tokens.
# The report's seed version (wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4), seeds 0/1/2, plus our CoVeR run
# (cover) for paired tests. Question-free and prefill-free: rel=none, no probe. One dataset at a time (shared GPU,
# ~16 GB peak per stream). Outputs: results/emq/diem/xd_{sqa_350,scanqa_394}.jsonl
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/cora_low.log
B="wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
V="$B,$B:seed=1,$B:seed=2,cover"
srun () {   # dataset-args ds K
  echo "$2 $3 start $(date '+%m-%d %H:%M')" >> $L
  python scripts/emq_lab.py $1 --budgets $3 --settle_s 0 --pca_seed 0 --diag --out results/emq/diem/xd_$2_$3.jsonl \
    --variants "$V" >> logs/xd_$2_$3.log 2>&1 || echo "$2 $3 FAILED $(date +%H:%M)" >> $L
  echo "$2 $3 DONE $(date '+%m-%d %H:%M')" >> $L
}
srun "--dataset sqa --json_path data/SQA/SQA_test.json" sqa 350
srun "" scanqa 394
echo "CORA_LOW ALL_DONE $(date '+%m-%d %H:%M')" >> $L
