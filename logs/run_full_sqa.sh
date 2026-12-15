#!/bin/bash
# Move 0 (docs/sota_code_survey.md §4): ceiling measurement. The UNPRUNED 8,748-token LLaVA-OV on all 3,519 SQA3D test
# questions (variant "all": plain fresh full prompt, no selection, no prefix cache), with CoVeR at 40% in the same job
# for a paired comparison. Seed 0. Reference only, not a method.
cd /mnt/data1/cover
echo $$ > logs/run_full_sqa.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
echo "full sqa start $(date +%H:%M)" >> logs/full.log
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 3499 --settle_s 0 --pca_seed 0 \
  --out results/emq/full/sqa_full.jsonl --variants "cover,all" >> logs/full_sqa.log 2>&1
echo "full sqa DONE $(date +%H:%M)" >> logs/full.log
