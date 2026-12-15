#!/bin/bash
# VDA gate G2: full test splits, seed 0, vdaq (in-LLM) and vda0 (question-free), config from results/vda/calib_summary.json.
# Two streams; each waits for >= 18 GB free GPU memory, is resumable and retried.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/vda.log
stream () {
  local name=$1; shift
  for attempt in 1 2 3 4 5; do
    while true; do
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
      [ "$free" -ge 18000 ] && break
      sleep 60
    done
    echo "$name start attempt $attempt $(date '+%m-%d %H:%M') (free ${free} MiB)" >> $L
    if python scripts/eval_vda.py "$@" >> logs/vda_$name.log 2>&1; then
      echo "$name DONE $(date '+%m-%d %H:%M')" >> $L
      return 0
    fi
    echo "$name FAILED attempt $attempt $(date '+%m-%d %H:%M')" >> $L
    grep -q "pre-check failed" logs/vda_$name.log && { echo "$name PRECHECK FAILED" >> $L; return 1; }
    sleep 120
  done
  echo "$name GAVE UP $(date '+%m-%d %H:%M')" >> $L
}
stream sqa --dataset sqa --json_path data/SQA/SQA_test.json --budgets 350,700 --seeds 0 --out results/emq/vda/vda_sqa.jsonl &
sleep 300
stream scanqa --budgets 394,787 --seeds 0 --out results/emq/vda/vda_scanqa.jsonl &
wait
echo "VDA TEST ALL_DONE $(date '+%m-%d %H:%M')" >> $L
