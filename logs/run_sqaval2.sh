#!/bin/bash
# SQA3D *validation* split, focus-set fixes (pre-declared rule in scripts/sqaval2_decide.py):
# content-word SigLIP text x cross-view dedup {off, 0.1 m} x beta {0.15, 0.25}, at 8% (700) and 17% (1487), seed 0,
# plus no focus. Reused from logs/run_sqaval.sh: no focus and content/0.25 at 1487.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/sqaval2.log
B="wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
C15="$B:foc=0.15:fsrc=llava:ftxt=content"; C25="$B:foc=0.25:fsrc=llava:ftxt=content"
VAL="--dataset sqa --json_path data/SQA/SQA_val.json"
run () {   # tag budget variants
  echo "$1 start $(date +%H:%M)" >> $L
  python scripts/emq_lab.py $VAL --budgets $2 --settle_s 0 --pca_seed 0 --diag --out results/emq/diem/sqaval2_$1.jsonl \
    --variants "$3" >> logs/sqaval2_$1.log 2>&1 || echo "$1 FAILED $(date +%H:%M)" >> $L
  echo "$1 DONE $(date +%H:%M)" >> $L
}
run A_700 700 "$B,$C15,$C25,$C15:fdd=0.1" &
( run B_700 700 "$C25:fdd=0.1"; run B_1487 1487 "$C15,$C15:fdd=0.1,$C25:fdd=0.1" ) &
wait
echo "SQAVAL2 ALL_DONE $(date +%H:%M)" >> $L
