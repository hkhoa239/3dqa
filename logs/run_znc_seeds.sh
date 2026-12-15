#!/bin/bash
# ZnC test seeds 1-2 (seed 0 beat our pool + CORA's cut on both target cells; plan: 3-seed mean). Detached.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/znc.log
echo "SEEDS start $(date '+%m-%d %H:%M') pid $$" >> $L
run () {
  local name=$1; shift
  for attempt in 1 2 3; do
    while true; do
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
      [ "$free" -ge 18000 ] && break
      sleep 60
    done
    if python scripts/eval_znc.py "$@" >> logs/znc_$name.log 2>&1; then echo "$name DONE $(date '+%m-%d %H:%M')" >> $L; return 0; fi
    echo "$name FAILED attempt $attempt $(date '+%m-%d %H:%M')" >> $L; sleep 120
  done
}
run seeds_sqa --mode test --dataset sqa --json_path data/SQA/SQA_test.json --budgets 350 --seeds 1,2 --out results/emq/znc/znc_sqa_s12.jsonl &
sleep 240
run seeds_scanqa --mode test --budgets 394 --seeds 1,2 --out results/emq/znc/znc_scanqa_s12.jsonl &
wait
echo "SEEDS ALL_DONE $(date '+%m-%d %H:%M')" >> $L
