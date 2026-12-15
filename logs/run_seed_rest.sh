#!/bin/bash
# The seed (random-init) version chosen for the report, wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4,
# seeds 0/1/2, on the remaining budgets (ScanQA 40/54% = 3499/4724, SQA3D 43/56% = 3762/4899); outputs named like the
# target-budget runs (results/emq/diem/xd_<ds>_<K>.jsonl, all three seeds in one file). Then the latency benchmark
# (GPU alone): CoVeR vs the seed version's low-latency path (bit-identical to the accuracy runs), all five budgets.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/seed_rest.log
BP=1620589
echo "queued $(date '+%m-%d %H:%M'); waiting for the HM3D build (pid $BP) to exit" >> $L
while [ -n "$BP" ] && kill -0 $BP 2>/dev/null; do sleep 30; done
B="wem:pool=full:fill=1:rel=none:diem=1024:rv=ns"
V="$B:avox=0.4,$B:avox=0.4:seed=1,$B:avox=0.4:seed=2"
srun () {   # dataset-args ds K
  echo "$2 $3 start $(date +%H:%M)" >> $L
  python scripts/emq_lab.py $1 --budgets $3 --settle_s 0 --pca_seed 0 --diag --out results/emq/diem/xd_$2_$3.jsonl \
    --variants "$V" >> logs/xd_$2_$3.log 2>&1 || echo "$2 $3 FAILED $(date +%H:%M)" >> $L
  echo "$2 $3 DONE $(date +%H:%M)" >> $L
}
SQA="--dataset sqa --json_path data/SQA/SQA_test.json"
( srun "" scanqa 3499; srun "" scanqa 4724 ) &
( srun "$SQA" sqa 3762; srun "$SQA" sqa 4899 ) &
wait
echo "ACC DONE $(date +%H:%M)" >> $L
python scripts/bench_time_diem.py --dataset sqa --n 100 --budgets 700,1487,2274,3762,4899 --methods CoVeR,DIEM-exact+dynvox-fast \
  --out results/timing/bench_seed_sqa > logs/bench_seed_sqa.log 2>&1 || echo "bench sqa FAILED" >> $L
python scripts/bench_time_diem.py --dataset scanqa --n 100 --budgets 787,1225,2012,3499,4724 --methods CoVeR,DIEM-exact+dynvox-fast \
  --out results/timing/bench_seed_scanqa > logs/bench_seed_scanqa.log 2>&1 || echo "bench scanqa FAILED" >> $L
echo "SEED ALL_DONE $(date +%H:%M)" >> $L
