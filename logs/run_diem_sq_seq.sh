#!/bin/bash
# Sequential follow-up (user request): wait for the ScanQA 14% DIEM job, then resume the 40% job
# (emq_lab skips question ids already in results/emq/diem/scanqa_3499.jsonl).
cd /mnt/data1/cover
until grep -q "diem scanqa 1225 DONE" logs/diem_sq.log; do sleep 60; done
bash logs/run_diem_sq_3499.sh
