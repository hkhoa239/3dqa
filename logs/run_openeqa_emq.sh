#!/bin/bash
# OpenEQA (EM-EQA), ScanNet episodes: EMQ and CoVeR (re-run, corrected intrinsic) at the published OpenEQA
# budgets 8/17/26/43/56% = 700/1487/2274/3762/4899 tokens. Loops while the .sens download is running:
# prepare newly downloaded episodes (12 views), then answer every ready question not yet answered (resumable).
# HM3D episodes have no depth/pose here and are skipped. Answers go to results/emq/full_openeqa.jsonl.
cd /mnt/data1/cover
echo $$ > logs/run_openeqa_emq.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for round in $(seq 1 60); do
  echo "=== round $round $(date)"
  python scripts/openeqa_prepare.py | tail -1
  waiting=$(python scripts/openeqa_prepare.py | tail -1 | sed -n 's/.*WAITING=\([0-9]*\).*/\1/p')
  dl_done=$(grep -c ALL_DONE logs/openeqa_scannet_download.log)
  python scripts/emq_lab.py --dataset openeqa --budgets 700,1487,2274,3762,4899 --tag full \
    --variants "cover,wem:pool=full:fill=1" --settle_s 0
  if [ "$dl_done" -ge 1 ] && [ "${waiting:-1}" = "0" ]; then echo ALL_DONE; exit 0; fi
  sleep 600
done
