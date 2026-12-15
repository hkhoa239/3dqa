#!/bin/bash
# OpenEQA HM3D episodes: (1) build the 63 episodes (pose recovery of the mirror frames against the HM3D val meshes,
# 12 sampled views rendered as square 1080 hfov-90 RGB + depth; scripts/hm3d_build_episodes.py, .venv-habitat);
# (2) the 557 HM3D questions; (3) our chosen configuration and CoVeR (released selector) at the SQA3D / OpenEQA budgets
# 8/17/26/43/56% = 700/1487/2274/3762/4899, answers stored for LLM-Match (results/emq/diem/final_openeqa_hm3d*.jsonl).
cd /mnt/data1/cover
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/openeqa_hm3d.log
echo "BUILD start $(date '+%m-%d %H:%M')" >> $L
.venv-habitat/bin/python scripts/hm3d_build_episodes.py >> logs/hm3d_build.log 2>&1 || { echo "BUILD FAILED $(date +%H:%M)" >> $L; exit 1; }
echo "BUILD DONE $(date +%H:%M)" >> $L
.venv/bin/python - <<'EOF'
import json
a = json.load(open("third_party/open-eqa/data/open-eqa-v0.json"))
h = [x for x in a if "hm3d" in x["episode_history"]]
json.dump(h, open("data/openeqa/open-eqa-v0-hm3d.json", "w"))
print(len(h), "HM3D questions")
EOF
source .venv/bin/activate
CH=$(python -c "import json;print(json.load(open('results/det_grid_decision.json'))['variant'])")
echo "QA start $(date +%H:%M) variants=cover,$CH" >> $L
qrun () {   # tag budgets
  python scripts/emq_lab.py --dataset openeqa --json_path data/openeqa/open-eqa-v0-hm3d.json --budgets $2 --settle_s 0 \
    --pca_seed 0 --diag --out results/emq/diem/final_$1.jsonl --variants "cover,$CH" >> logs/final_$1.log 2>&1 \
    || echo "qa $1 FAILED $(date +%H:%M)" >> $L
  echo "qa $1 DONE $(date +%H:%M)" >> $L
}
( qrun openeqa_hm3d 700,1487,2274 ) &
( qrun openeqa_hm3d_hi 3762,4899 ) &
wait
echo "HM3D ALL_DONE $(date +%H:%M)" >> $L
