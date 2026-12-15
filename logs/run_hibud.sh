#!/bin/bash
# High-budget variants of the report EMQ (LLM-probe relevance), seed 0, 40% (3,499) and 54% (4,724), full splits.
#   base     wem:pool=full:fill=1          the report method, seed 0 (paired reference)
#   rp=auto  D^s seeding + r-power objective, s = 4 (K - 2012) / (4724 - 2012): 2.19 at 40%, 4 at 54%
#            (docs/emq_math.md §9.9; unchanged below 23%)
#   bv=1     best-view emission, penalized medoid with eta = 1/Delta (docs/emq_math.md §10.6)
# The two variants are separate (not combined); each is paired with base on the same questions in one pass.
# Pre-run checks: scripts/check_rpow_bv.py -> results/rpow_bv_check.json; unit tests in the scratchpad.
cd /mnt/data1/cover
echo $$ > logs/run_hibud.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
mkdir -p results/emq/hibud
B="wem:pool=full:fill=1"
echo "SQA3D start $(date +%H:%M)" >> logs/hibud.log
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 3499,4724 --settle_s 0 --pca_seed 0 \
  --out results/emq/hibud/sqa.jsonl --variants "$B,$B:rp=auto,$B:bv=1" >> logs/hibud_sqa.log 2>&1
echo "SQA_DONE $(date +%H:%M)" >> logs/hibud.log
python scripts/emq_lab.py --budgets 3499,4724 --settle_s 0 --pca_seed 0 --out results/emq/hibud/scanqa.jsonl \
  --variants "$B,$B:rp=auto,$B:bv=1" >> logs/hibud_scanqa.log 2>&1
echo "ALL_DONE $(date +%H:%M)" >> logs/hibud.log
