#!/bin/bash
# DIEM-exact + dynamic voxel, seeds 1 and 2 (seed 0 = results/emq/diem/xd_*.jsonl), same implementation as seed 0
# (rv=ns). Target budgets ScanQA 9/14/23%, SQA3D 8/17/26%; both seeds per invocation; two parallel streams.
# Starts immediately; logs/run_bench_exact.sh waits for "XD SEEDS ALL_DONE".
cd /mnt/data1/cover
# (user request: start now; the timing benchmark runs after these seeds)
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/xd_seeds.log
XD="wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
V="$XD:seed=1,$XD:seed=2"
SQA="--dataset sqa --json_path data/SQA/SQA_test.json"
run () {
  echo "$1 start $(date +%H:%M)" >> $L
  python scripts/emq_lab.py $2 --budgets $3 --settle_s 0 --pca_seed 0 --diag --out results/emq/diem/xd_seeds_$1.jsonl \
    --variants "$V" >> logs/xd_seeds_$1.log 2>&1 || echo "$1 FAILED $(date +%H:%M)" >> $L
  echo "$1 DONE $(date +%H:%M)" >> $L
}
( run scanqa_787 "" 787; run scanqa_2012 "" 2012; run sqa_1487 "$SQA" 1487 ) &
( run scanqa_1225 "" 1225; run sqa_700 "$SQA" 700; run sqa_2274 "$SQA" 2274 ) &
wait
echo "XD SEEDS ALL_DONE $(date +%H:%M)" >> $L
