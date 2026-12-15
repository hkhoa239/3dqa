#!/bin/bash
# Question-conditioned selection (qsel) vs CoVeR on ScanQA val.
#
#   bash scripts/run_qsel_sweep.sh full     # full val set (4675 q), ~1-1.5 h per run  -> results/qsel_full/
#   bash scripts/run_qsel_sweep.sh sub      # 500-question subset, ~7-15 min per run    -> results/qsel_sub500/
#
# Compare runs with:  python scripts/compare_qsel.py results/qsel_full
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
MODE=${1:-full}
if [ "$MODE" = "sub" ]; then
  JSON=files/scanqa_val_sub500.json; OUT=results/qsel_sub500
else
  JSON=data/ScanQA/ScanQA_v1.0_val.json; OUT=results/qsel_full
fi
mkdir -p "$OUT"
COMMON="--frames_root data/scannetv2/ScanQA_uniform12 --json_path $JSON --out_path $OUT"

run() { name=$1; shift
  if [ -s "$OUT/$name.jsonl" ]; then echo "### $name (exists, skip)"; return; fi
  echo "### $name"
  $PY -W ignore scripts/eval_scanqa.py $COMMON --out_fname "$name.jsonl" "$@" 2>&1 | grep -E "^(Accuracy|Avg kept|Avg generate)"
}

# ---- CoVeR baselines (same corrected intrinsic as qsel) ----------------------
run cover_787              --method cover --visual_token_num 787  --fix_intrinsic on
run cover_1225             --method cover --visual_token_num 1225 --fix_intrinsic on
run cover_3499             --method cover --visual_token_num 3499 --fix_intrinsic on

# ---- qsel: question->token attention from LLM layer 20, per-view normalised ---
run qsel_787_L20           --method qsel --visual_token_num 787  --qsel_layers 20 --qsel_alloc viewnorm
run qsel_1225_L20          --method qsel --visual_token_num 1225 --qsel_layers 20 --qsel_alloc viewnorm
run qsel_3499_L20          --method qsel --visual_token_num 3499 --qsel_layers 20 --qsel_alloc viewnorm

# ---- qsel ablations at 1225 (run after the above) -------------------------------
run qsel_1225_L14          --method qsel --visual_token_num 1225 --qsel_layers 14 --qsel_alloc viewnorm
run qsel_1225_L24          --method qsel --visual_token_num 1225 --qsel_layers 24 --qsel_alloc viewnorm
run qsel_1225_L14-20-24    --method qsel --visual_token_num 1225 --qsel_layers 14,20,24 --qsel_alloc viewnorm
run qsel_1225_L20_global   --method qsel --visual_token_num 1225 --qsel_layers 20 --qsel_alloc global
run qsel_1225_L20_cov50    --method qsel --visual_token_num 1225 --qsel_layers 20 --qsel_alloc viewnorm --qsel_cov_ratio 0.5
echo "### DONE"
