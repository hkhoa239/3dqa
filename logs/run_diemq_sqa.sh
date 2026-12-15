#!/bin/bash
# DIEM-Q (docs/diem_math.md §11): DIEM metric + layer-0 question relevance computed from parameters only
# (embedding lookup, RMSNorm_0, layer-0 q/k projections; no decoder layer, no prefill). SQA3D test, 3,519 questions,
# seed 0, CoVeR in the same job. Budgets run SEQUENTIALLY (user request): 14% then 40%.
# DIEM (question-free) is deterministic and already complete in results/emq/diem/sqa_{1225,3499}.jsonl.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
Q="wem:pool=full:fill=1:rel=l0:diem=128"
for K in 1225 3499; do
  echo "diemq sqa $K start $(date +%H:%M)" >> logs/diemq.log
  python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets $K --settle_s 0 --pca_seed 0 \
    --diag --out results/emq/diem/sqa_q_$K.jsonl --variants "cover,$Q" >> logs/diemq_sqa_$K.log 2>&1
  echo "diemq sqa $K DONE $(date +%H:%M)" >> logs/diemq.log
done
