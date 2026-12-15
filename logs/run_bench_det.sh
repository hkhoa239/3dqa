#!/bin/bash
# Queued after logs/run_det_rest.sh (GPU alone): (1) real-scene equivalence of the low-latency deterministic e-means,
# (2) latency benchmark, no reuse, 100 questions per dataset: CoVeR (released selector) vs DIEM-det (the configuration
# chosen on the dev splits, low-latency implementation), all five budgets of each dataset.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/bench_det.log
echo "queued $(date '+%m-%d %H:%M'), waiting for REST ALL_DONE in logs/det_rest.log" >> $L
until grep -qE "REST ALL_DONE|ABORT" logs/det_rest.log 2>/dev/null; do sleep 60; done
if grep -q "ABORT" logs/det_rest.log; then echo "ABORT: remaining-budget job aborted $(date +%H:%M)" >> $L; exit 1; fi
echo "check start $(date +%H:%M)" >> $L
python scripts/check_det_fast.py --real > logs/det_fast_check_real.log 2>&1 || echo "check FAILED $(date +%H:%M)" >> $L
echo "check DONE $(date +%H:%M): $(grep 'selection identical' logs/det_fast_check_real.log)" >> $L
python scripts/bench_time_diem.py --dataset sqa --n 100 --budgets 700,1487,2274,3762,4899 --methods CoVeR,DIEM-det \
  --out results/timing/bench_det_sqa > logs/bench_det_sqa.log 2>&1 || echo "bench sqa FAILED $(date +%H:%M)" >> $L
echo "bench sqa DONE $(date +%H:%M)" >> $L
python scripts/bench_time_diem.py --dataset scanqa --n 100 --budgets 787,1225,2012,3499,4724 --methods CoVeR,DIEM-det \
  --out results/timing/bench_det_scanqa > logs/bench_det_scanqa.log 2>&1 || echo "bench scanqa FAILED $(date +%H:%M)" >> $L
echo "BENCH ALL_DONE $(date +%H:%M)" >> $L
