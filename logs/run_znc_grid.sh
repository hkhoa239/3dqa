#!/bin/bash
# ZnC dev grid (detached): waits for the seeds job, then ScanQA devL and SQA3D val in parallel, then the pre-declared
# selection (scripts/znc_grid_select.py). No test evaluation here.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/znc.log
until grep -q "SEEDS ALL_DONE" $L; do sleep 60; done
G=r0.5g2l16,r0.65g2l16,r0.35g2l16,r0.5g1l16,r0.5g4l16,r0.5g2l12,r0.65g1l16
echo "GRID start $(date '+%m-%d %H:%M') pid $$ configs $G" >> $L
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
run grid_scanqa --mode dev --json_path data/ScanQA/ScanQA_devL.json --frames_root data/scannetv2/ScanQA_devL12 --budgets 394 --seeds 0 --grid $G --out results/znc/grid_scanqa.jsonl &
sleep 240
run grid_sqa --mode dev --dataset sqa --json_path data/SQA/SQA_val.json --budgets 350 --seeds 0 --grid $G --out results/znc/grid_sqa.jsonl &
wait
python scripts/znc_grid_select.py >> $L 2>&1
echo "GRID ALL_DONE $(date '+%m-%d %H:%M')" >> $L
