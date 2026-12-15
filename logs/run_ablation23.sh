#!/bin/bash
# Ablation at 23% (2,012 tokens) on the full ScanQA val split (4,675 questions), one pass per variant, each into
# results/emq/abl23/<name>.jsonl (resumable: a re-run skips questions already in that file).
cd /mnt/data1/cover
echo $$ > logs/run_ablation23.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="wem:pool=full:fill=1"
VARIANTS=(
  "kmeans|$B:algo=lloyd"
  "noweight|$B:w=none"
  "geo_only|$B:lam=0"
  "vis_only|$B:geo=0"
  "emq_rerun|$B"
  "no_relevance|$B:g=0"
  "no_prior|$B:vox=0"
  "no_smooth|$B:e=0"
  "mean_emit|$B:emit=mean"
  "revive_count|$B:rev=N"
  "no_floor|$B:f=0"
  "no_3d|$B:geo=0:vox=0:e=0"
  "random|rand:fill=1"
)
for item in "${VARIANTS[@]}"; do
  name="${item%%|*}"; v="${item#*|}"
  echo "=== $name ($v) start $(date +%H:%M)"
  python scripts/emq_lab.py --budgets 2012 --variants "$v" --settle_s 0 \
    --out results/emq/abl23/$name.jsonl >> logs/abl23_$name.log 2>&1
  echo "=== $name done $(date +%H:%M): $(grep -c . results/emq/abl23/$name.jsonl) questions"
done
echo ALL_DONE
