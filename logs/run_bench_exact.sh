#!/bin/bash
# No-reuse timing benchmark incl. DIEM-exact and DIEM-exact + dynamic voxel (scripts/bench_time_diem.py), all six
# methods in one session, 100 questions, CoVeR's budgets: SQA3D 8/17/26/43/56%, ScanQA 9/14/23/40/54%. Sequential.
cd /mnt/data1/cover
until grep -q "XD SEEDS ALL_DONE" logs/xd_seeds.log; do sleep 60; done   # runs after the dynvox seed runs
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/bench_exact.log
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 5 > logs/bench_exact_gpu.csv &
SMI=$!
echo "sqa start $(date +%H:%M)" >> $L
python scripts/bench_time_diem.py --dataset sqa --n 100 --warmup 3 --budgets 700,1487,2274,3762,4899 \
  --out results/timing/bench_exact_sqa > logs/bench_exact_sqa.log 2>&1 || echo "sqa FAILED" >> $L
echo "sqa DONE $(date +%H:%M)" >> $L
python scripts/bench_time_diem.py --dataset scanqa --n 100 --warmup 3 --budgets 787,1225,2012,3499,4724 \
  --out results/timing/bench_exact_scanqa > logs/bench_exact_scanqa.log 2>&1 || echo "scanqa FAILED" >> $L
echo "BENCH ALL_DONE $(date +%H:%M)" >> $L
kill $SMI
