#!/bin/bash
# Two-level track, label-free check (scripts/check_two_level.py, resumable per scene). Waits until the shared GPU has
# >= 18 GB free (other users' jobs hold ~30 GB of 48 GB; the check peaks at ~17-18 GB), runs, and retries up to
# 4 times after a failure (e.g. out of memory), waiting for memory again each time. Log: logs/two_level_p1.log
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/two_level_p1.log
echo "queued $(date '+%m-%d %H:%M') (threshold 18 GB, resumable)" >> $L
for attempt in 1 2 3 4 5; do
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 18000 ] && break
    sleep 60
  done
  echo "start attempt $attempt $(date '+%m-%d %H:%M') (free ${free} MiB)" >> $L
  if python scripts/check_two_level.py >> $L 2>&1; then
    echo "TWO_LEVEL_P1 END ok $(date '+%m-%d %H:%M')" >> $L
    exit 0
  fi
  echo "FAILED attempt $attempt $(date '+%m-%d %H:%M')" >> $L
  sleep 120
done
echo "TWO_LEVEL_P1 END gave up $(date '+%m-%d %H:%M')" >> $L
