#!/bin/bash
# DIEM-exact (user: "we need improve"): question-free DIEM with the full decoder metric, r = rank(M) = 1024
# (key + value projections, 512 dims each; Prop. 4 truncation gap = 0), sync-free revival, seed 0.
# Target budgets: ScanQA 9/14/23% (787/1225/2012), SQA3D 8/17/26% (700/1487/2274). ScanQA first, two parallel streams.
# CoVeR is deterministic and already complete at these budgets: paired by question id (scanqa_*.jsonl, ns_sqa_*.jsonl).
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
X="wem:pool=full:fill=1:rel=none:diem=1024:rv=ns"
SQA="--dataset sqa --json_path data/SQA/SQA_test.json"
L=logs/exact.log
run () {
  echo "$1 start $(date +%H:%M)" >> $L
  python scripts/emq_lab.py $2 --budgets $3 --settle_s 0 --pca_seed 0 --diag --out results/emq/diem/ex_$1.jsonl --variants "$X" >> logs/ex_$1.log 2>&1
  echo "$1 DONE $(date +%H:%M)" >> $L
}
( run scanqa_787 "" 787; run scanqa_2012 "" 2012; run sqa_1487 "$SQA" 1487 ) &
( run scanqa_1225 "" 1225; run sqa_700 "$SQA" 700; run sqa_2274 "$SQA" 2274 ) &
wait
echo "EXACT ALL_DONE $(date +%H:%M)" >> $L
