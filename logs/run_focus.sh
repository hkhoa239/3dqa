#!/bin/bash
# DIEM-exact + dynamic voxel + SigLIP focus set (foc=0.25 pre-declared; fsrc=llava, ftxt=full chosen label-free on
# the SQA3D val split, results/focus_signal_check.json). Seeds 0/1/2 in one invocation per budget.
# Budgets ScanQA 9/14/23%, SQA3D 8/17/26%; two parallel streams; CoVeR paired from the existing runs.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/focus.log
FO="wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4:foc=0.25:fsrc=llava:ftxt=full"
V="$FO,$FO:seed=1,$FO:seed=2"
SQA="--dataset sqa --json_path data/SQA/SQA_test.json"
run () {
  echo "$1 start $(date +%H:%M)" >> $L
  python scripts/emq_lab.py $2 --budgets $3 --settle_s 0 --pca_seed 0 --diag --out results/emq/diem/fo_$1.jsonl \
    --variants "$V" >> logs/fo_$1.log 2>&1 || echo "$1 FAILED $(date +%H:%M)" >> $L
  echo "$1 DONE $(date +%H:%M)" >> $L
}
( run scanqa_787 "" 787; run sqa_1487 "$SQA" 1487; run scanqa_2012 "" 2012 ) &
( run scanqa_1225 "" 1225; run sqa_700 "$SQA" 700; run sqa_2274 "$SQA" 2274 ) &
wait
echo "FOCUS ALL_DONE $(date +%H:%M)" >> $L
