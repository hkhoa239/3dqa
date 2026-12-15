#!/bin/bash
# PnZ gate G2: full test splits, seed 0, configuration from results/pnz/calib_summary.json (rule.chosen).
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/pnz.log
python -c "import json,sys; sys.exit(0 if json.load(open('results/pnz/calib_summary.json'))['rule']['chosen'] else 1)" \
  || { echo "G2 NOT RUN: dev rule did not pass $(date '+%m-%d %H:%M')" >> $L; exit 1; }
stream () {
  local name=$1; shift
  for attempt in 1 2 3 4 5; do
    while true; do
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
      [ "$free" -ge 18000 ] && break
      sleep 60
    done
    echo "$name start attempt $attempt $(date '+%m-%d %H:%M') (free ${free} MiB)" >> $L
    if python scripts/eval_pnz.py "$@" >> logs/pnz_$name.log 2>&1; then
      echo "$name DONE $(date '+%m-%d %H:%M')" >> $L
      return 0
    fi
    echo "$name FAILED attempt $attempt $(date '+%m-%d %H:%M')" >> $L
    grep -q "pre-check failed" logs/pnz_$name.log && { echo "$name PRECHECK FAILED" >> $L; return 1; }
    sleep 120
  done
  echo "$name GAVE UP $(date '+%m-%d %H:%M')" >> $L
}
stream sqa --dataset sqa --json_path data/SQA/SQA_test.json --budgets 350,700 --seeds 0 --out results/emq/pnz/pnz_sqa.jsonl &
sleep 300
stream scanqa --budgets 394,787 --seeds 0 --out results/emq/pnz/pnz_scanqa.jsonl &
wait
echo "PNZ TEST ALL_DONE $(date '+%m-%d %H:%M')" >> $L
