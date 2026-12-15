#!/bin/bash
# Extra seeds (user request): DIEM and DIEM-Q at e-means seeds 1 and 2, at the target budgets
# (ScanQA 9/14/23% = 787/1225/2012; SQA3D 8/17/26% = 700/1487/2274), two parallel streams.
# CoVeR is deterministic in this pipeline (no randomness in its selection, greedy decoding; identical scores across
# jobs), so it is not rerun: seed runs are paired by question id with the seed-0 jobs' CoVeR.
# Starts after everything queued before it (accuracy sweep, then the timing benchmark).
cd /mnt/data1/cover
until grep -q "bench scanqa DONE" logs/sweep.log; do sleep 120; done
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
R="wem:pool=full:fill=1:rel=none"; Q="wem:pool=full:fill=1:rel=l0:diem=128"
V="$R:diem=128:seed=1,$Q:seed=1,$R:diem=128:seed=2,$Q:seed=2"
SQA="--dataset sqa --json_path data/SQA/SQA_test.json"
run () {   # tag dataset-args budget out
  echo "seeds $1 start $(date +%H:%M)" >> logs/sweep.log
  python scripts/emq_lab.py $2 --budgets $3 --settle_s 0 --pca_seed 0 --diag --out $4 --variants "$V" >> logs/seeds_$1.log 2>&1
  echo "seeds $1 DONE $(date +%H:%M)" >> logs/sweep.log
}
( run scanqa_787  ""     787  results/emq/diem/seeds_scanqa_787.jsonl
  run scanqa_2012 ""     2012 results/emq/diem/seeds_scanqa_2012.jsonl
  run sqa_1487    "$SQA" 1487 results/emq/diem/seeds_sqa_1487.jsonl ) &
( run scanqa_1225 ""     1225 results/emq/diem/seeds_scanqa_1225.jsonl
  run sqa_700     "$SQA" 700  results/emq/diem/seeds_sqa_700.jsonl
  run sqa_2274    "$SQA" 2274 results/emq/diem/seeds_sqa_2274.jsonl ) &
wait
echo "SEEDS ALL_DONE $(date +%H:%M)" >> logs/sweep.log
