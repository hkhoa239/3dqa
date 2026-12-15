#!/bin/bash
# EMQ without the scene prefill, 23% (2,012 tokens), full ScanQA val: relevance from a one-pass probe at layer 0
# (no transformer layer at all) and at layer 2 (two layers). Into results/emq/abl23/<name>.jsonl (resumable).
cd /mnt/data1/cover
echo $$ > logs/run_noprefill23.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="wem:pool=full:fill=1"
for item in "probe_l0|$B:pd=0" "probe_l2|$B:pd=2"; do
  name="${item%%|*}"; v="${item#*|}"
  echo "=== $name ($v) start $(date +%H:%M)"
  python scripts/emq_lab.py --budgets 2012 --variants "$v" --settle_s 0 --out results/emq/abl23/$name.jsonl >> logs/abl23_$name.log 2>&1
  echo "=== $name done $(date +%H:%M): $(grep -c . results/emq/abl23/$name.jsonl) questions"
done
echo ALL_DONE
