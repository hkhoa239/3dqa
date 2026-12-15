#!/bin/bash
# Full ScanQA val (4,675) at 23% (2,012 tokens), seeded PCA: prefill-free EMQ variants vs the LLM-probe reference.
cd /mnt/data1/cover
echo $$ > logs/run_rel_full.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
B="wem:pool=full:fill=1"
python scripts/emq_lab.py --budgets 2012 --settle_s 0 --pca_seed 0 --out results/emq/rel23/full_seeded.jsonl \
  --variants "$B:rel=none,$B:rel=sgL,$B:rel=sgL:app=1,$B" >> logs/rel_full.log 2>&1
echo ALL_DONE >> logs/rel_full.log
