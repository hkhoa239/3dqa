#!/bin/bash
# DIEM-exact + voxel skeleton (user request): question-free DIEM, exact decoder metric r=1024, sync-free revival,
# 40% of K frozen as one joint-space voxel medoid per occupied voxel (anchor=0.4, voxel edge chosen per scene so that
# about 0.4K voxels are occupied), e-means places the rest. Chosen by the pre-declared label-free rule
# (results/coverage_search2.json). Seed 0. ScanQA 9/14/23% then SQA3D 8/17/26%, two parallel streams.
# CoVeR deterministic and complete at these budgets -> paired by question id.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
XA="wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:anc=0.4"
SQA="--dataset sqa --json_path data/SQA/SQA_test.json"
L=logs/xa.log
run () {
  echo "$1 start $(date +%H:%M)" >> $L
  python scripts/emq_lab.py $2 --budgets $3 --settle_s 0 --pca_seed 0 --diag --out results/emq/diem/xa_$1.jsonl --variants "$XA" >> logs/xa_$1.log 2>&1
  echo "$1 DONE $(date +%H:%M)" >> $L
}
( run scanqa_787 "" 787; run scanqa_2012 "" 2012; run sqa_1487 "$SQA" 1487 ) &
( run scanqa_1225 "" 1225; run sqa_700 "$SQA" 700; run sqa_2274 "$SQA" 2274 ) &
wait
echo "XA ALL_DONE $(date +%H:%M)" >> $L
