#!/bin/bash
# Latency benchmark of the two-level track (scripts/bench_two_level.py), after the test runs end, on an idle GPU
# (waits until GPU utilization < 10% and >= 30 GB free, i.e. no other heavy job), both datasets, CORA's budgets.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/two_level_bench.log
echo "queued $(date '+%m-%d %H:%M'); waiting for the test runs" >> $L
until grep -q "TEST ALL_DONE" logs/two_level_test.log; do sleep 120; done
while true; do
  u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
  f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$u" -lt 10 ] && [ "$f" -ge 30000 ] && break
  sleep 120
done
echo "start $(date '+%m-%d %H:%M') (util $u%, free $f MiB)" >> $L
python scripts/bench_two_level.py --dataset sqa --budgets 350,700,1487,2274 --n 100 >> logs/bench_tl_sqa.log 2>&1 \
  || echo "bench sqa FAILED" >> $L
python scripts/bench_two_level.py --dataset scanqa --budgets 394,787,1225,2012 --n 100 >> logs/bench_tl_scanqa.log 2>&1 \
  || echo "bench scanqa FAILED" >> $L
echo "BENCH ALL_DONE $(date '+%m-%d %H:%M')" >> $L
