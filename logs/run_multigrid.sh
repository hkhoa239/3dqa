#!/bin/bash
# Question-guided multigrid prefill: dev screen, then test runs with the pre-declared ell* (results/multigrid/dev_summary.json).
# One process at a time (shared GPU: another user's job holds ~24 GB); each step waits for >= 18 GB free, is resumable
# and is retried up to 5 times. Logs: logs/multigrid.log (+ per-step logs).
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/multigrid.log
step () {   # name, args...
  local name=$1; shift
  for attempt in 1 2 3 4 5; do
    while true; do
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
      [ "$free" -ge 18000 ] && break
      sleep 60
    done
    echo "$name start attempt $attempt $(date '+%m-%d %H:%M') (free ${free} MiB)" >> $L
    if python scripts/eval_multigrid.py "$@" >> logs/multigrid_$name.log 2>&1; then
      echo "$name DONE $(date '+%m-%d %H:%M')" >> $L
      return 0
    fi
    echo "$name FAILED attempt $attempt $(date '+%m-%d %H:%M')" >> $L
    sleep 120
  done
  echo "$name GAVE UP $(date '+%m-%d %H:%M')" >> $L
  return 1
}
step dev --mode dev || exit 1
ELL=$(python -c "import json; print(json.load(open('results/multigrid/dev_summary.json'))['rule']['ell_star'])")
echo "ell* = $ELL" >> $L
step test_sqa --mode test --dataset sqa --json_path data/SQA/SQA_test.json --budgets 350,700 --ell $ELL \
  --out results/emq/multigrid/mg_sqa.jsonl
step test_scanqa --mode test --budgets 394,787 --ell $ELL --single 394 --out results/emq/multigrid/mg_scanqa.jsonl
echo "MULTIGRID ALL_DONE $(date '+%m-%d %H:%M')" >> $L
