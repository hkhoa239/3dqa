#!/bin/bash
# OT e-means (ot=1) on QUESTION-FREE EMQ (rel=none: no LLM before selection, no question), seed 0, full splits.
#   Balanced semi-discrete OT inside the e-means loop: power assignment argmin ||z - c_k||^2 - g_k, EMA centroid step,
#   one dual-ascent price step per mini-batch; finalization by dual ascent on the cached distances (emq_math §9.10).
# Order (user request): 9% + 14% first, then 40% + 54%; SQA3D then ScanQA in each phase.
# Pre-run checks: unit tests (scratchpad test_ot*.py), real scenes results/ot_check.json (40/54%) and
# results/ot_check_low.json (9/14%); smoke test: no scene_t_pool_* record, probe time ~0, exact K.
cd /mnt/data1/cover
echo $$ > logs/run_ot.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
mkdir -p results/emq/ot
V="wem:pool=full:fill=1:rel=none:ot=1"
SQA="--dataset sqa --json_path data/SQA/SQA_test.json"
echo "LOW start $(date +%H:%M)" >> logs/ot.log
python scripts/emq_lab.py $SQA --budgets 787,1225 --settle_s 0 --pca_seed 0 --out results/emq/ot/sqa_low.jsonl \
  --variants "$V" >> logs/ot_sqa_low.log 2>&1
echo "SQA_LOW_DONE $(date +%H:%M)" >> logs/ot.log
python scripts/emq_lab.py --budgets 787,1225 --settle_s 0 --pca_seed 0 --out results/emq/ot/scanqa_low.jsonl \
  --variants "$V" >> logs/ot_scanqa_low.log 2>&1
echo "SCANQA_LOW_DONE $(date +%H:%M)" >> logs/ot.log
python scripts/emq_lab.py $SQA --budgets 3499,4724 --settle_s 0 --pca_seed 0 --out results/emq/ot/sqa_high.jsonl \
  --variants "$V" >> logs/ot_sqa_high.log 2>&1
echo "SQA_HIGH_DONE $(date +%H:%M)" >> logs/ot.log
python scripts/emq_lab.py --budgets 3499,4724 --settle_s 0 --pca_seed 0 --out results/emq/ot/scanqa_high.jsonl \
  --variants "$V" >> logs/ot_scanqa_high.log 2>&1
echo "ALL_DONE $(date +%H:%M)" >> logs/ot.log
