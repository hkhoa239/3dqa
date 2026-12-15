#!/bin/bash
# SQA3D *validation* split (held out; no scene overlap with SQA3D test): choose the focus-set text mode / beta for
# SQA3D. Pre-declared rule: highest val EM at 17% (1487 tokens), seed 0, among
#   beta=0 (no focus), {question, content} x {0.10, 0.25}, and full/0.25 (the current config, sanity reference);
#   ties -> smaller beta; if no focus config beats beta=0, SQA3D uses no focus set.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/sqaval.log
B="wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
VA="$B,$B:foc=0.1:fsrc=llava:ftxt=question,$B:foc=0.25:fsrc=llava:ftxt=question"
VB="$B:foc=0.25:fsrc=llava:ftxt=full,$B:foc=0.1:fsrc=llava:ftxt=content,$B:foc=0.25:fsrc=llava:ftxt=content"
VAL="--dataset sqa --json_path data/SQA/SQA_val.json"
run () {
  echo "$1 start $(date +%H:%M)" >> $L
  python scripts/emq_lab.py $VAL --budgets 1487 --settle_s 0 --pca_seed 0 --diag --out results/emq/diem/sqaval_$1_1487.jsonl \
    --variants "$2" >> logs/sqaval_$1.log 2>&1 || echo "$1 FAILED $(date +%H:%M)" >> $L
  echo "$1 DONE $(date +%H:%M)" >> $L
}
run A "$VA" &
run B "$VB" &
wait
echo "SQAVAL ALL_DONE $(date +%H:%M)" >> $L
