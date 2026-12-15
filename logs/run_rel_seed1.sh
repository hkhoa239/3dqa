#!/bin/bash
# Confirmation run, second PCA seed: full ScanQA val at 23% (2,012 tokens). LLM-free variants only (no scene prefill):
# no relevance, SigLIP relevance + appearance equalization, and appearance equalization alone (disentangles the two).
cd /mnt/data1/cover
echo $$ > logs/run_rel_seed1.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
B="wem:pool=full:fill=1"
python scripts/emq_lab.py --budgets 2012 --settle_s 0 --pca_seed 1 --out results/emq/rel23/full_seed1.jsonl \
  --variants "$B:rel=none,$B:rel=sgL:app=1,$B:rel=none:app=1" >> logs/rel_seed1.log 2>&1
echo ALL_DONE >> logs/rel_seed1.log
