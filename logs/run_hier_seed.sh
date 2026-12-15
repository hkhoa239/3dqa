#!/bin/bash
# Hierarchical e-means, seed version (hier=0.4: R = 0.4K compact 3D regions, exact water-filling allocation, batched
# within-region k-medoids; seeded level 1 and level-2 initialization), seeds 0/1/2, on the full test splits at the three
# lowest budgets: ScanQA val 9/14/23% (787/1225/2012), SQA3D test 8/17/26% (700/1487/2274). Paired by question id with
# the main method's runs (results/emq/diem/xd_*.jsonl).
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/hier_seed.log
H="wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4:hier=0.4"
V="$H,$H:seed=1,$H:seed=2"
hrun () {   # tag dataset-args budgets
  echo "$1 start $(date +%H:%M)" >> $L
  python scripts/emq_lab.py $2 --budgets $3 --settle_s 0 --pca_seed 0 --diag --out results/emq/diem/hier_$1.jsonl \
    --variants "$V" >> logs/hier_$1.log 2>&1 || echo "$1 FAILED $(date +%H:%M)" >> $L
  echo "$1 DONE $(date +%H:%M)" >> $L
}
( hrun scanqa "" 787,1225,2012 ) &
( hrun sqa "--dataset sqa --json_path data/SQA/SQA_test.json" 700,1487,2274 ) &
wait
echo "HIER ALL_DONE $(date +%H:%M)" >> $L
