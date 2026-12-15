#!/bin/bash
# 8-idea study (docs/emq_math.md §9.14), SQA3D test, 14% (1,225) and 40% (3,499), seed 0, all question-free with no LLM
# before selection (rel=none), CoVeR in group A for paired comparison on all 3,519 questions.
#   1 tilt=2 robust optimization | 2 bal=1 multi-view learning | 3 rp=4 quantization theory | 4 bv=1 imaging physics
#   5 obj=1 object-centric | 6 ego=1 egocentric | 7 gsp=1 graph signal processing | 8 sal=0.5 visual saliency
cd /mnt/data1/cover
echo $$ > logs/run_s8_A.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
R="wem:pool=full:fill=1:rel=none"
echo "group A start $(date +%H:%M)" >> logs/s8.log
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 1225,3499 --settle_s 0 --pca_seed 0 \
  --out results/emq/s8/sqa_A.jsonl --variants "cover,$R:tilt=2,$R:bal=1,$R:rp=4,$R:bv=1" >> logs/s8_A.log 2>&1
echo "group A DONE $(date +%H:%M)" >> logs/s8.log
