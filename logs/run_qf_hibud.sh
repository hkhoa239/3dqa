#!/bin/bash
# rp and bv on QUESTION-FREE EMQ (rel=none: no LLM before selection, no question), seed 0, 40% and 54%, full splits.
#   rp=auto  D^s seeding + r-power objective, s = 4 (K - 2012) / 2712: 2.19 at 40%, 4 at 54% (docs/emq_math.md §9.9)
#   bv=1     best-view emission, eta = 1/Delta (docs/emq_math.md §10.6)
# The two are separate variants (not combined). Verified before launch: no scene_t_pool_* record (no prefill) and the
# rel=none branch runs no model call before quantize.
cd /mnt/data1/cover
echo $$ > logs/run_qf_hibud.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
mkdir -p results/emq/hibud_qf
R="wem:pool=full:fill=1:rel=none"
echo "SQA3D start $(date +%H:%M)" >> logs/qf_hibud.log
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 3499,4724 --settle_s 0 --pca_seed 0 \
  --out results/emq/hibud_qf/sqa.jsonl --variants "$R:rp=auto,$R:bv=1" >> logs/qf_hibud_sqa.log 2>&1
echo "SQA_DONE $(date +%H:%M)" >> logs/qf_hibud.log
python scripts/emq_lab.py --budgets 3499,4724 --settle_s 0 --pca_seed 0 --out results/emq/hibud_qf/scanqa.jsonl \
  --variants "$R:rp=auto,$R:bv=1" >> logs/qf_hibud_scanqa.log 2>&1
echo "ALL_DONE $(date +%H:%M)" >> logs/qf_hibud.log
