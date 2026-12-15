#!/bin/bash
# Region-tilted e-means on QUESTION-FREE EMQ (rel=none: no LLM before selection, no question), seed 0.
#   tilt=2: objective (1/t) log sum_g pi_g exp(t D_g) over 3D regions (voxels with ~0.4K occupied), t = 2 / Dbar;
#   in-loop token reweighting by exp(t D_g) (docs/emq_math.md §9.12).
# Diagnostic run (user-approved): SQA3D only, 9% and 14%. Question: does closing the largest 3D holes (proxy check:
# largest gap 0.91 -> 0.65 m at 9%, CoVeR 0.61; k-means distortion unchanged) recover CoVeR's SQA3D accuracy?
cd /mnt/data1/cover
echo $$ > logs/run_tilt.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
mkdir -p results/emq/tilt
echo "start $(date +%H:%M)" >> logs/tilt.log
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 787,1225 --settle_s 0 --pca_seed 0 \
  --out results/emq/tilt/sqa_low.jsonl --variants "wem:pool=full:fill=1:rel=none:tilt=2" >> logs/tilt_sqa_low.log 2>&1
echo "ALL_DONE $(date +%H:%M)" >> logs/tilt.log
