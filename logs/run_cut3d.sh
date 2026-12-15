#!/bin/bash
# Geometry-corrected question cut (scripts/eval_cut3d.py), full test splits, ScanQA 4.5/9% and SQA3D 4/8%, 3 seeds,
# with our pool + CORA's cut as the direct baseline and the report's method at ScanQA 4.5%. Two streams; each waits
# for >= 18 GB free GPU memory (so they run in parallel only when memory allows), is resumable, and is retried.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/cut3d.log
stream () {   # name, args...
  local name=$1; shift
  for attempt in 1 2 3 4 5; do
    while true; do
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
      [ "$free" -ge 18000 ] && break
      sleep 60
    done
    echo "$name start attempt $attempt $(date '+%m-%d %H:%M') (free ${free} MiB)" >> $L
    if python scripts/eval_cut3d.py "$@" >> logs/cut3d_$name.log 2>&1; then
      echo "$name DONE $(date '+%m-%d %H:%M')" >> $L
      return 0
    fi
    echo "$name FAILED attempt $attempt $(date '+%m-%d %H:%M')" >> $L
    sleep 120
  done
  echo "$name GAVE UP $(date '+%m-%d %H:%M')" >> $L
}
stream sqa --dataset sqa --json_path data/SQA/SQA_test.json --budgets 350,700 --out results/emq/cut3d/c3_sqa.jsonl &
sleep 300     # let the first stream load before the second checks free memory
stream scanqa --budgets 394,787 --single 394 --out results/emq/cut3d/c3_scanqa.jsonl &
wait
echo "CUT3D ALL_DONE $(date '+%m-%d %H:%M')" >> $L
