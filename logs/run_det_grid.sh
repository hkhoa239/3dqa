#!/bin/bash
# Deterministic e-means grid on the dev splits (ScanQA dev = ScanQA-train scenes; SQA3D val subsample), pre-declared
# rule in scripts/det_grid_decide.py; then the chosen config, one deterministic run per budget, on ScanQA val and
# SQA3D test (the main table), paired with the existing CoVeR runs.
# Restarted 2026-11-29 after the interleaved-batch fix in emeans.py (the first run's partial outputs are archived as
# *_tailbug.*); reference entries (A seed 0, B seed 0, CoVeR; code paths untouched by the fix) already computed in that
# run are reused through --skip_from results/emq/diem/detgrid_<tag>_refs.jsonl.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/det_grid.log
B="wem:pool=full:fill=1:rel=none:diem=1024:rv=ns"
V="$B:avox=0.4:det=1,$B:avox=0.4:foc=0.15:fsrc=llava:ftxt=full:det=1,$B:avox=0.4:foc=0.25:fsrc=llava:ftxt=full:det=1,$B:avox=0.8:det=1,$B:avox=0.8:foc=0.15:fsrc=llava:ftxt=full:det=1,$B:avox=0.4,$B:avox=0.4:foc=0.25:fsrc=llava:ftxt=full,cover"
DEV="--json_path data/ScanQA/ScanQA_dev.json --frames_root data/scannetv2/ScanQA_dev12"
SQV="--dataset sqa --json_path data/SQA/SQA_val_dev.json"
run () {   # tag args budgets
  echo "$1 start $(date +%H:%M)" >> $L
  SK=""; [ -f results/emq/diem/detgrid_$1_refs.jsonl ] && SK="--skip_from results/emq/diem/detgrid_$1_refs.jsonl"
  python scripts/emq_lab.py $2 --budgets $3 --settle_s 0 --pca_seed 0 --diag $SK --out results/emq/diem/detgrid_$1.jsonl \
    --variants "$V" >> logs/detgrid_$1.log 2>&1 || echo "$1 FAILED $(date +%H:%M)" >> $L
  echo "$1 DONE $(date +%H:%M)" >> $L
}
( run scanqadev "$DEV" 787,1225,2012; run sqaval_b "$SQV" 2274 ) &
run sqaval_a "$SQV" 700,1487 &
wait
python scripts/det_grid_decide.py >> $L 2>&1 || { echo "DECIDE FAILED" >> $L; exit 1; }
CH=$(python -c "import json;print(json.load(open('results/det_grid_decision.json'))['variant'])")
echo "TEST start $(date +%H:%M) variant=$CH" >> $L
SQA="--dataset sqa --json_path data/SQA/SQA_test.json"
trun () {
  echo "test $1 start $(date +%H:%M)" >> $L
  python scripts/emq_lab.py $2 --budgets $3 --settle_s 0 --pca_seed 0 --diag --out results/emq/diem/final_$1.jsonl \
    --variants "$CH" >> logs/final_$1.log 2>&1 || echo "test $1 FAILED $(date +%H:%M)" >> $L
  echo "test $1 DONE $(date +%H:%M)" >> $L
}
( trun scanqa "" 787,1225,2012 ) &
( trun sqa "$SQA" 700,1487,2274 ) &
wait
echo "DET ALL_DONE $(date +%H:%M)" >> $L
