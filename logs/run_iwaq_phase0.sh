#!/bin/bash
# [IWAQ] phase 0 kill check (no test data): does a log-mass attention bias move pruned models toward the full model?
# SQA3D val + ScanQA dev, 15 scenes x <=20 questions each, 2 budgets each. Pre-declared rule in scripts/check_mass_bias.py.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
echo "phase0 start $(date +%H:%M)" >> logs/iwaq.log
python scripts/check_mass_bias.py > logs/iwaq_phase0.log 2>&1 && echo "PHASE0 DONE $(date +%H:%M)" >> logs/iwaq.log || echo "PHASE0 FAILED $(date +%H:%M)" >> logs/iwaq.log
