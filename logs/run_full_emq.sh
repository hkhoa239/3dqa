#!/bin/bash
# Full-split EMQ (wem:pool=full:fill=1) on ScanQA val and SQA3D test.
# Skips variant@budget entries already in the earlier subset runs (--skip_from), resumes from its own
# output, and skips scenes whose frames are not complete yet; while any are missing it waits and retries.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
V="wem:pool=full:fill=1"
B="787,1225,3499,4724"   # 9%, 14%, 40%, 54% (earlier records keep all 7 budgets)
SQ="results/emq/s6_lowbud_scanqa.jsonl,results/emq/s4_full_k1225_scanqa.jsonl,results/emq/s8_scanqa_hibud_scanqa.jsonl"
SS="results/emq/s7_sqa_lowbud_sqa.jsonl,results/emq/s8_sqa_hibud_sqa.jsonl"
for round in $(seq 1 96); do
  echo "=== round $round $(date)" | tee -a logs/full_emq_scanqa.log logs/full_emq_sqa.log
  python scripts/emq_lab.py --budgets $B --tag full_emq --variants "$V" --skip_from "$SQ" >> logs/full_emq_scanqa.log 2>&1
  python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets $B --tag full_emq \
    --variants "$V" --skip_from "$SS" >> logs/full_emq_sqa.log 2>&1
  a=$(tail -n 5 logs/full_emq_scanqa.log | grep PENDING_MISSING | cut -d= -f2)
  b=$(tail -n 5 logs/full_emq_sqa.log | grep PENDING_MISSING | cut -d= -f2)
  if [ "${a:-1}" = "0" ] && [ "${b:-1}" = "0" ]; then echo ALL_DONE | tee -a logs/full_emq_scanqa.log logs/full_emq_sqa.log; exit 0; fi
  echo "frames still missing (scanqa=$a sqa=$b), retrying in 30 min"; sleep 1800
done
