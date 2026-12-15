#!/bin/bash
# DIEM-exact + dynamic voxel (user request): question-free DIEM, exact metric r=1024, sync-free revival, coverage prior
# at a budget-adaptive voxel edge (avox=0.4: ~0.4K occupied voxels, CoVeR's stage-1 ratio). Starts after the
# DIEM-exact + voxel skeleton runs; runs scripts/check_dynvox.py first and aborts unless its checks pass.
# Seed 0. ScanQA 9/14/23% then SQA3D 8/17/26%, two parallel streams; CoVeR paired by question id.
cd /mnt/data1/cover
until grep -q "XA ALL_DONE" logs/xa.log; do sleep 60; done
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/dynvox.log
echo "check start $(date +%H:%M)" >> $L
if ! python scripts/check_dynvox.py > logs/dynvox_check.log 2>&1; then echo "DYNVOX CHECK FAILED $(date +%H:%M)" >> $L; exit 1; fi
grep "^CHECKS" logs/dynvox_check.log >> $L
echo "DYNVOX CHECK OK $(date +%H:%M)" >> $L
XD="wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
SQA="--dataset sqa --json_path data/SQA/SQA_test.json"
run () {
  echo "$1 start $(date +%H:%M)" >> $L
  python scripts/emq_lab.py $2 --budgets $3 --settle_s 0 --pca_seed 0 --diag --out results/emq/diem/xd_$1.jsonl --variants "$XD" >> logs/xd_$1.log 2>&1
  echo "$1 DONE $(date +%H:%M)" >> $L
}
( run scanqa_787 "" 787; run scanqa_2012 "" 2012; run sqa_1487 "$SQA" 1487 ) &
( run scanqa_1225 "" 1225; run sqa_700 "$SQA" 700; run sqa_2274 "$SQA" 2274 ) &
wait
echo "DYNVOX ALL_DONE $(date +%H:%M)" >> $L
