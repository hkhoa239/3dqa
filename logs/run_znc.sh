#!/bin/bash
# ZnC pipeline (detached): dev gate on large dev sets (2 parallel streams) -> pre-declared failure check -> test splits,
# seed 0 (2 parallel streams). Target: clear win over CORA at ScanQA 4.5% / SQA3D 4% (EM@1).
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/znc.log
echo "PIPELINE start $(date '+%m-%d %H:%M') pid $$" >> $L
stream () {
  local name=$1; shift
  for attempt in 1 2 3 4 5; do
    while true; do
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
      [ "$free" -ge 18000 ] && break
      sleep 60
    done
    echo "$name start attempt $attempt $(date '+%m-%d %H:%M') (free ${free} MiB)" >> $L
    if python scripts/eval_znc.py "$@" >> logs/znc_$name.log 2>&1; then echo "$name DONE $(date '+%m-%d %H:%M')" >> $L; return 0; fi
    echo "$name FAILED attempt $attempt $(date '+%m-%d %H:%M')" >> $L
    grep -q "pre-check failed" logs/znc_$name.log && { echo "$name PRECHECK FAILED" >> $L; return 1; }
    sleep 120
  done
  echo "$name GAVE UP $(date '+%m-%d %H:%M')" >> $L; return 1
}
stream dev_sqa --mode dev --dataset sqa --budgets 350 --seeds 0 --out results/znc/dev_sqa.jsonl &
sleep 240
stream dev_scanqa --mode dev --budgets 394 --seeds 0 --out results/znc/dev_scanqa.jsonl &
wait
if python scripts/znc_gate.py >> $L 2>&1; then
  echo "DEV GATE PASS $(date '+%m-%d %H:%M')" >> $L
  stream test_sqa --mode test --dataset sqa --json_path data/SQA/SQA_test.json --budgets 350 --seeds 0 --out results/emq/znc/znc_sqa.jsonl &
  sleep 240
  stream test_scanqa --mode test --budgets 394 --seeds 0 --out results/emq/znc/znc_scanqa.jsonl &
  wait
  echo "TEST DONE $(date '+%m-%d %H:%M')" >> $L
else
  echo "DEV GATE FAIL $(date '+%m-%d %H:%M'): test not run" >> $L
fi
echo "PIPELINE end $(date '+%m-%d %H:%M')" >> $L
