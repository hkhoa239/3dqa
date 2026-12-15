#!/bin/bash
# Two-level track, step 2: test splits, question-free two-level (tl16:gf1), seeds 0/1/2, CORA's budgets, plus the
# report's single-stage method at the two new budgets (ScanQA 394, SQA3D 350). Two streams (one per dataset), each
# resumable, retried up to 5 times; each waits for >= 18 GB free GPU memory. Outputs: results/emq/two_level/tl_{ds}.jsonl
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/two_level_test.log
stream () {   # name, eval args...
  local name=$1; shift
  for attempt in 1 2 3 4 5; do
    while true; do
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
      [ "$free" -ge 18000 ] && break
      sleep 60
    done
    echo "$name start attempt $attempt $(date '+%m-%d %H:%M') (free ${free} MiB)" >> $L
    if python scripts/eval_two_level.py "$@" >> logs/two_level_test_$name.log 2>&1; then
      echo "$name DONE $(date '+%m-%d %H:%M')" >> $L
      return 0
    fi
    echo "$name FAILED attempt $attempt $(date '+%m-%d %H:%M')" >> $L
    sleep 120
  done
  echo "$name GAVE UP $(date '+%m-%d %H:%M')" >> $L
}
stream sqa --dataset sqa --json_path data/SQA/SQA_test.json --budgets 350,700,1487,2274 --single 350 \
  --out results/emq/two_level/tl_sqa.jsonl &
sleep 240     # stagger model loading
stream scanqa --budgets 394,787,1225,2012 --single 394 --out results/emq/two_level/tl_scanqa.jsonl &
wait
echo "TEST ALL_DONE $(date '+%m-%d %H:%M')" >> $L
