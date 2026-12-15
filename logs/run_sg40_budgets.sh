#!/bin/bash
# SigLIP relevance + appearance equalization with a fixed 0.4 m coverage voxel (rel=sgL:app=1:vox=0.4), seed 0,
# full ScanQA val and SQA3D test at 9 / 14 / 40 / 54 % (787 / 1,225 / 3,499 / 4,724 tokens). 23% is in
# rel23/scanqa_sg_vox.jsonl and rel23/sqa_sg_vox.jsonl.
# ScanQA starts at once; SQA3D runs in parallel if >= 24 GB of GPU memory is still free after 5 min, else after ScanQA.
cd /mnt/data1/cover
echo $$ > logs/run_sg40_budgets.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
V="wem:pool=full:fill=1:rel=sgL:app=1:vox=0.4"
BUD="787,1225,3499,4724"
echo "start $(date +%H:%M)" >> logs/sg40_budgets.log
python scripts/emq_lab.py --budgets $BUD --settle_s 0 --pca_seed 0 --out results/emq/sg40/scanqa_budgets.jsonl \
  --variants "$V" >> logs/sg40_scanqa.log 2>&1 &
P1=$!
sleep 300
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
echo "free after 5 min: ${FREE} MiB" >> logs/sg40_budgets.log
if [ "$FREE" -lt 24000 ]; then echo "SQA3D waits for ScanQA" >> logs/sg40_budgets.log; wait $P1; fi
echo "SQA3D start $(date +%H:%M)" >> logs/sg40_budgets.log
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets $BUD --settle_s 0 --pca_seed 0 \
  --out results/emq/sg40/sqa_budgets.jsonl --variants "$V" >> logs/sg40_sqa.log 2>&1
echo "SQA_DONE $(date +%H:%M)" >> logs/sg40_budgets.log
wait $P1
echo "ALL_DONE $(date +%H:%M)" >> logs/sg40_budgets.log
