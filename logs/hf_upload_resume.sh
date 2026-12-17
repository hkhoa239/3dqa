#!/bin/bash
# Resume the hk239/3dqa upload (staged in .hf_stage/3dqa) with Xet high-performance mode and 16 workers
# (2026-12-16: the default run reached ~1.3 MB/s over 2 streams at ~237 ms RTT; raw uplink ~20 MB/s). Detached.
cd /mnt/data1/cover
LOG=logs/hf_upload.log
export HF_XET_HIGH_PERFORMANCE=1
source .venv/bin/activate
echo "UPLOAD resume (high-performance, 16 workers) $(date '+%m-%d %H:%M') pid $$" >> $LOG
for attempt in 1 2 3 4 5; do
  if hf upload-large-folder hk239/3dqa .hf_stage/3dqa --repo-type dataset --num-workers 16 --no-bars >> logs/hf_upload_detail.log 2>&1; then echo "UPLOAD DONE $(date '+%m-%d %H:%M')" >> $LOG; exit 0; fi
  echo "UPLOAD attempt $attempt failed $(date '+%m-%d %H:%M'); retrying (resumable)" >> $LOG; sleep 300
done
echo "UPLOAD FAILED after 5 attempts $(date '+%m-%d %H:%M')" >> $LOG
