#!/bin/bash
# ZnC dev grid round 2 (user request 2026-12-14: prefix share 0.7 and 0.8). ScanQA devL and SQA3D val in parallel,
# then the pre-declared selection (scripts/znc_grid2_select.py) against r0.65g2l16; if it picks a new config, one
# seed-0 test run of it on both datasets (logged in docs/test_eval_log.md). Detached.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/znc.log
G=r0.7g2l16,r0.8g2l16
echo "GRID2 start $(date '+%m-%d %H:%M') pid $$ configs $G" >> $L
run () {
  local name=$1; shift
  for attempt in 1 2 3; do
    while true; do
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
      [ "$free" -ge 18000 ] && break
      sleep 60
    done
    if python scripts/eval_znc.py "$@" >> logs/znc_$name.log 2>&1; then echo "$name DONE $(date '+%m-%d %H:%M')" >> $L; return 0; fi
    echo "$name FAILED attempt $attempt $(date '+%m-%d %H:%M')" >> $L; sleep 120
  done
  return 1
}
run grid2_scanqa --mode dev --json_path data/ScanQA/ScanQA_devL.json --frames_root data/scannetv2/ScanQA_devL12 --budgets 394 --seeds 0 --grid $G --skip_cut --out results/znc/grid2_scanqa.jsonl &
sleep 120
run grid2_sqa --mode dev --dataset sqa --json_path data/SQA/SQA_val.json --budgets 350 --seeds 0 --grid $G --skip_cut --out results/znc/grid2_sqa.jsonl &
wait
python scripts/znc_grid2_select.py >> $L 2>&1
C=$(tail -1 $L | sed -n 's/^chosen: //p')
echo "GRID2 selection done $(date '+%m-%d %H:%M'): chosen ${C:-?}" >> $L
if [ -n "$C" ] && [ "$C" != "r0.65g2l16" ]; then
  echo "| $(date '+%Y-%m-%d') | ZnC ($C), chosen by the pre-declared round-2 dev rule (results/znc/grid2_select.json) | ScanQA 4.5%, SQA3D 4% | 0 | results/emq/znc/znc_final2_{scanqa,sqa}.jsonl | Round-2 test run (prefix share 0.7 / 0.8 requested by the user); 9 configurations tried on dev in total |" >> docs/test_eval_log.md
  run final2_sqa --mode test --dataset sqa --json_path data/SQA/SQA_test.json --budgets 350 --seeds 0 --grid $C --out results/emq/znc/znc_final2_sqa.jsonl &
  run final2_scanqa --mode test --budgets 394 --seeds 0 --grid $C --out results/emq/znc/znc_final2_scanqa.jsonl &
  wait
fi
echo "GRID2 ALL_DONE $(date '+%m-%d %H:%M')" >> $L
