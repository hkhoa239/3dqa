#!/bin/bash
# Final runs with the sync-free e-means revival (variant option rv=ns; emeans._revive_nosync), user request to win
# on inference time. Targets: ScanQA 9/14/23% (787/1225/2012), SQA3D 8/17/26% (700/1487/2274).
# ScanQA: DIEM-ns + DIEM-Q-ns (CoVeR is deterministic and already complete at these budgets -> paired by question id).
# SQA3D: CoVeR + DIEM-ns + DIEM-Q-ns (CoVeR never run at these budgets). Then the no-reuse timing benchmark, then seeds 1,2.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
RN="wem:pool=full:fill=1:rel=none:diem=128:rv=ns"; QN="wem:pool=full:fill=1:rel=l0:diem=128:rv=ns"
SQA="--dataset sqa --json_path data/SQA/SQA_test.json"
L=logs/nosync.log
run () {   # tag dataset-args budget variants out
  echo "$1 start $(date +%H:%M)" >> $L
  python scripts/emq_lab.py $2 --budgets $3 --settle_s 0 --pca_seed 0 --diag --out $5 --variants "$4" >> logs/ns_$1.log 2>&1
  echo "$1 DONE $(date +%H:%M)" >> $L
}
# 1. wait for the old ScanQA 14% job, then smoke-test the rv=ns pipeline
while kill -0 3496652 2>/dev/null; do sleep 30; done
echo "scanqa_q_1225 DONE $(date +%H:%M)" >> logs/sweep.log
rm -f results/emq/diem/ns_smoke.jsonl
python scripts/emq_lab.py --budgets 787 --settle_s 0 --pca_seed 0 --diag --limit 30 --out results/emq/diem/ns_smoke.jsonl \
  --variants "$RN,$QN" >> logs/ns_smoke.log 2>&1
python - <<'PY' >> $L 2>&1 || { echo "NOSYNC SMOKE FAILED $(date +%H:%M)" >> $L; exit 1; }
import json, collections
rows=[json.loads(l) for l in open("results/emq/diem/ns_smoke.jsonl")]; rows=[r for r in rows if not r.get("_summary")]
RN="wem:pool=full:fill=1:rel=none:diem=128:rv=ns@787"; QN="wem:pool=full:fill=1:rel=l0:diem=128:rv=ns@787"
assert len(rows)==30, len(rows)
assert all(r["res"][k]["kept"]==787 for r in rows for k in (RN,QN))
h=collections.defaultdict(set)
for r in rows: h[r["scene_id"]].add(r["res"][RN]["sel_hash"])
assert all(len(v)==1 for v in h.values()), "DIEM-ns selection not constant within a scene"
assert len({r["res"][QN]["sel_hash"] for r in rows})>1, "DIEM-Q-ns not question-dependent"
print("NOSYNC SMOKE OK: 30 questions, exact K, DIEM-ns constant per scene, DIEM-Q-ns question-dependent,",
      "mean sel ms DIEM-Q-ns", round(sum(r["res"][QN]["t_sel"] for r in rows)/30,1))
PY
# 2. two parallel streams
( run ns_scanqa_787 ""     787  "$RN,$QN"       results/emq/diem/ns_scanqa_787.jsonl
  run ns_sqa_700    "$SQA" 700  "cover,$RN,$QN" results/emq/diem/ns_sqa_700.jsonl
  run ns_sqa_2274   "$SQA" 2274 "cover,$RN,$QN" results/emq/diem/ns_sqa_2274.jsonl ) &
( until grep -q "scanqa_2012 DONE" logs/sweep.log; do sleep 60; done
  run ns_scanqa_1225 ""     1225 "$RN,$QN"       results/emq/diem/ns_scanqa_1225.jsonl
  run ns_scanqa_2012 ""     2012 "$RN,$QN"       results/emq/diem/ns_scanqa_2012.jsonl
  run ns_sqa_1487    "$SQA" 1487 "cover,$RN,$QN" results/emq/diem/ns_sqa_1487.jsonl ) &
wait
echo "NOSYNC ALL_DONE $(date +%H:%M)" >> $L
# 3. no-reuse timing benchmark (our jobs finished; GPU load logged)
mkdir -p results/timing
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 5 > logs/bench_diem_gpu.csv &
SMI=$!
echo "bench sqa start $(date +%H:%M)" >> $L
python scripts/bench_time_diem.py --dataset sqa --n 100 --warmup 3 --budgets 700,1487,2274,3762,4899 \
  --out results/timing/bench_diem_sqa > logs/bench_diem_sqa.log 2>&1
echo "bench sqa DONE $(date +%H:%M)" >> $L
python scripts/bench_time_diem.py --dataset scanqa --n 100 --warmup 3 --budgets 787,1225,2012,3499,4724 \
  --out results/timing/bench_diem_scanqa > logs/bench_diem_scanqa.log 2>&1
echo "bench scanqa DONE $(date +%H:%M)" >> $L
kill $SMI
# 4. seeds 1 and 2 (sync-free variants), paired with the seed-0 runs' CoVeR
V="$RN:seed=1,$QN:seed=1,$RN:seed=2,$QN:seed=2"
( run ns_seeds_scanqa_787  ""     787  "$V" results/emq/diem/ns_seeds_scanqa_787.jsonl
  run ns_seeds_scanqa_2012 ""     2012 "$V" results/emq/diem/ns_seeds_scanqa_2012.jsonl
  run ns_seeds_sqa_1487    "$SQA" 1487 "$V" results/emq/diem/ns_seeds_sqa_1487.jsonl ) &
( run ns_seeds_scanqa_1225 ""     1225 "$V" results/emq/diem/ns_seeds_scanqa_1225.jsonl
  run ns_seeds_sqa_700     "$SQA" 700  "$V" results/emq/diem/ns_seeds_sqa_700.jsonl
  run ns_seeds_sqa_2274    "$SQA" 2274 "$V" results/emq/diem/ns_seeds_sqa_2274.jsonl ) &
wait
echo "ALL FINAL DONE $(date +%H:%M)" >> $L
