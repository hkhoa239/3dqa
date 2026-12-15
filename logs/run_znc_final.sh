#!/bin/bash
# ZnC final test run of the dev-grid choice (results/znc/grid_select.json: r0.65g2l16, i.e. rho 0.65, gamma 2, cut at 16).
# One run, seed 0 only (user, 2026-12-14), both datasets in parallel, ScanQA 4.5 % (K 394) and SQA3D 4 % (K 350). Keys znc:r0.65g2l16[:seed=s]@K. Detached.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/znc.log
echo "FINAL start $(date '+%m-%d %H:%M') pid $$" >> $L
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
run final_sqa --mode test --dataset sqa --json_path data/SQA/SQA_test.json --budgets 350 --seeds 0 --grid r0.65g2l16 --out results/emq/znc/znc_final_sqa.jsonl &
run final_scanqa --mode test --budgets 394 --seeds 0 --grid r0.65g2l16 --out results/emq/znc/znc_final_scanqa.jsonl &
wait
echo "FINAL ALL_DONE $(date '+%m-%d %H:%M')" >> $L
