#!/bin/bash
# Two-level track, round 2 of the label-free check: greedy facility-location solver (TL_SOLVER=greedy, TL_TAG=phase2).
# Starts after round 1 ends (logs/two_level_p1.log), waits for >= 18 GB free GPU memory, resumable, up to 5 attempts.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TL_SOLVER=greedy TL_TAG=phase2
L=logs/two_level_p2.log
echo "queued $(date '+%m-%d %H:%M'); waiting for round 1" >> $L
until grep -q "TWO_LEVEL_P1 END" logs/two_level_p1.log; do sleep 60; done
for attempt in 1 2 3 4 5; do
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 18000 ] && break
    sleep 60
  done
  echo "start attempt $attempt $(date '+%m-%d %H:%M') (free ${free} MiB)" >> $L
  if python scripts/check_two_level.py >> $L 2>&1; then
    echo "TWO_LEVEL_P2 END ok $(date '+%m-%d %H:%M')" >> $L
    exit 0
  fi
  echo "FAILED attempt $attempt $(date '+%m-%d %H:%M')" >> $L
  sleep 120
done
echo "TWO_LEVEL_P2 END gave up $(date '+%m-%d %H:%M')" >> $L
