#!/bin/bash
# Screening of LLM-free relevance at 23% (2,012 tokens) on the ScanQA subset (every 4th question, 1,169), seeded PCA.
cd /mnt/data1/cover
echo $$ > logs/run_rel_screen.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
B="wem:pool=full:fill=1"
python scripts/emq_lab.py --budgets 2012 --stride 4 --settle_s 0 --pca_seed 0 --out results/emq/rel23/screen_subset.jsonl \
  --variants "$B:rel=none,$B,$B:rel=sgL,$B:rel=sgL:tau=2,$B:rel=none:app=1,$B:rel=sgL:app=1" >> logs/rel_screen.log 2>&1
echo ALL_DONE >> logs/rel_screen.log
