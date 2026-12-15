#!/bin/bash
# No-reuse inference-time benchmark (scripts/bench_time_diem.py), 100 questions per benchmark, each at CoVeR's own
# budgets: SQA3D 8/17/26/43/56% (700/1487/2274/3762/4899) and ScanQA 9/14/23/40/54% (787/1225/2012/3499/4724).
# Waits for the accuracy sweep so the GPU is not shared with our own jobs; logs GPU load during the run.
cd /mnt/data1/cover
until grep -q "SWEEP ALL_DONE" logs/sweep.log; do sleep 120; done
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
mkdir -p results/timing
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 5 > logs/bench_diem_gpu.csv &
SMI=$!
echo "bench sqa start $(date +%H:%M)" >> logs/sweep.log
python scripts/bench_time_diem.py --dataset sqa --n 100 --warmup 3 --budgets 700,1487,2274,3762,4899 \
  --out results/timing/bench_diem_sqa > logs/bench_diem_sqa.log 2>&1
echo "bench sqa DONE $(date +%H:%M)" >> logs/sweep.log
python scripts/bench_time_diem.py --dataset scanqa --n 100 --warmup 3 --budgets 787,1225,2012,3499,4724 \
  --out results/timing/bench_diem_scanqa > logs/bench_diem_scanqa.log 2>&1
echo "bench scanqa DONE $(date +%H:%M)" >> logs/sweep.log
kill $SMI
