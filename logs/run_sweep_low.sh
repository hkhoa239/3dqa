#!/bin/bash
# Budget sweep for the 9/14/23% target (user decision): CoVeR, DIEM (question-free) and DIEM-Q (layer-0 question
# relevance, no LLM run) in the SAME job per dataset x budget, fixed configuration, seed 0, run SEQUENTIALLY.
# Other baselines come from CoVeR's published Table 2 (9/14/23% are all published). SQA3D 14% is already complete
# (results/emq/diem/sqa_1225.jsonl, sqa_q_1225.jsonl); ScanQA 14% DIEM is complete (scanqa_1225.jsonl).
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
R="wem:pool=full:fill=1:rel=none"; Q="wem:pool=full:fill=1:rel=l0:diem=128"
SQA="--dataset sqa --json_path data/SQA/SQA_test.json"
run () {   # tag dataset-args budget variants out
  echo "$1 start $(date +%H:%M)" >> logs/sweep.log
  python scripts/emq_lab.py $2 --budgets $3 --settle_s 0 --pca_seed 0 --diag --out $5 --variants "$4" >> logs/sweep_$1.log 2>&1
  echo "$1 DONE $(date +%H:%M)" >> logs/sweep.log
}
run sqa_787     "$SQA" 787  "cover,$R:diem=128,$Q" results/emq/diem/sqa_787.jsonl
run sqa_2012    "$SQA" 2012 "cover,$R:diem=128,$Q" results/emq/diem/sqa_2012.jsonl
run scanqa_787  ""     787  "cover,$R:diem=128,$Q" results/emq/diem/scanqa_787.jsonl
run scanqa_q_1225 ""   1225 "cover,$Q"             results/emq/diem/scanqa_q_1225.jsonl
run scanqa_2012 ""     2012 "cover,$R:diem=128,$Q" results/emq/diem/scanqa_2012.jsonl
echo "SWEEP ALL_DONE $(date +%H:%M)" >> logs/sweep.log
