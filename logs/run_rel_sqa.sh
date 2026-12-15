#!/bin/bash
# SQA3D test (3,519) at 23% (2,012 tokens), PCA seed 0 (same seed as the ScanQA comparison):
# SigLIP relevance + appearance equalization (LLM-free), no relevance, and the LLM-probe EMQ reference.
cd /mnt/data1/cover
echo $$ > logs/run_rel_sqa.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
B="wem:pool=full:fill=1"
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 2012 --settle_s 0 --pca_seed 0 \
  --out results/emq/rel23/sqa_seeded.jsonl \
  --variants "$B:rel=sgL:app=1,$B:rel=none,$B" >> logs/rel_sqa.log 2>&1
echo ALL_DONE >> logs/rel_sqa.log
