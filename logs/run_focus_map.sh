#!/bin/bash
# DIEM-exact + dynamic voxel + focus set from the distilled LLM-attention predictor (MAP-3D, results/map/predictor.pt).
# beta = 0.25 on both datasets (same pre-declared value as the SigLIP focus run; not tuned). Seeds 0/1/2.
# Launched only if the held-out check (scripts/check_map_signal.py, SQA3D val) shows the predictor keeping more
# question-specific attention than SigLIP at the top 2.25% and top 9%.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/focus_map.log
FM="wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4:foc=0.25:fsrc=map"
V="$FM,$FM:seed=1,$FM:seed=2"
SQA="--dataset sqa --json_path data/SQA/SQA_test.json"
run () {
  echo "$1 start $(date +%H:%M)" >> $L
  python scripts/emq_lab.py $2 --budgets $3 --settle_s 0 --pca_seed 0 --diag --out results/emq/diem/fm_$1.jsonl \
    --variants "$V" >> logs/fm_$1.log 2>&1 || echo "$1 FAILED $(date +%H:%M)" >> $L
  echo "$1 DONE $(date +%H:%M)" >> $L
}
( run scanqa_787 "" 787; run sqa_1487 "$SQA" 1487; run scanqa_2012 "" 2012 ) &
( run sqa_700 "$SQA" 700; run scanqa_1225 "" 1225; run sqa_2274 "$SQA" 2274 ) &
wait
echo "FOCUS_MAP ALL_DONE $(date +%H:%M)" >> $L
