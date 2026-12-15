#!/bin/bash
# [MAP-3D] after the distillation data build: train the predictor, then the held-out agreement check.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/map.log
until grep -q "^DONE" logs/map_build.log; do sleep 30; done
echo "train start $(date +%H:%M)" >> $L
python scripts/map_train.py --epochs 8 > logs/map_train.log 2>&1 || { echo "TRAIN FAILED $(date +%H:%M)" >> $L; exit 1; }
echo "check start $(date +%H:%M)" >> $L
python scripts/check_map_signal.py > logs/map_check.log 2>&1 || { echo "CHECK FAILED $(date +%H:%M)" >> $L; exit 1; }
echo "MAP ALL_DONE $(date +%H:%M)" >> $L
