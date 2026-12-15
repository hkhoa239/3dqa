#!/bin/bash
# ZnC low-latency zoom (docs/znc_fast.md): timing with both zooms (idle GPU, datasets in sequence), then the exactness
# check on every test question (both datasets in parallel). Detached.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/znc.log
echo "FAST start $(date '+%m-%d %H:%M') pid $$" >> $L
for d in sqa scanqa; do
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader > logs/bench_znc_${d}_gpu.txt
  if python scripts/bench_znc.py --dataset $d --n 100 > logs/bench_znc_$d.log 2>&1; then echo "bench_$d DONE $(date '+%m-%d %H:%M')" >> $L; else echo "bench_$d FAILED $(date '+%m-%d %H:%M')" >> $L; fi
done
python scripts/eval_znc.py --mode zoomcheck --grid r0.65g2l16 --budgets 394 > logs/zoomcheck_scanqa.log 2>&1 && echo "zoomcheck_scanqa DONE $(date '+%m-%d %H:%M')" >> $L || echo "zoomcheck_scanqa FAILED" >> $L &
python scripts/eval_znc.py --mode zoomcheck --grid r0.65g2l16 --dataset sqa --json_path data/SQA/SQA_test.json --budgets 350 > logs/zoomcheck_sqa.log 2>&1 && echo "zoomcheck_sqa DONE $(date '+%m-%d %H:%M')" >> $L || echo "zoomcheck_sqa FAILED" >> $L &
wait
echo "FAST ALL_DONE $(date '+%m-%d %H:%M')" >> $L
