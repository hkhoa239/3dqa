#!/bin/bash
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 5 > logs/bench_time_gpu.csv &
MON=$!
python scripts/bench_time.py --scenes 6 --qps 3 --out results/timing/bench_time.jsonl > logs/bench_time.log 2>&1
kill $MON
