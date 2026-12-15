#!/bin/bash
# PnZ gates G0 (unit tests) and G1 (dev calibration); papers/proposal_peek_zoom.md section 8.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/pnz.log
echo "unit start $(date '+%m-%d %H:%M')" >> $L
python scripts/check_pnz_unit.py > logs/pnz_unit.log 2>&1
python -c "import json,sys; sys.exit(0 if json.load(open('results/pnz/unit.json'))['all_pass'] else 1)" || { echo "UNIT FAILED $(date '+%m-%d %H:%M')" >> $L; exit 1; }
echo "unit pass $(date '+%m-%d %H:%M')" >> $L
for attempt in 1 2 3; do
  if python scripts/calib_pnz.py >> logs/pnz_calib.log 2>&1; then echo "CALIB DONE $(date '+%m-%d %H:%M')" >> $L; exit 0; fi
  echo "calib FAILED attempt $attempt $(date '+%m-%d %H:%M')" >> $L
  grep -q "pre-check failed" logs/pnz_calib.log && exit 1
  sleep 60
done
echo "CALIB GAVE UP $(date '+%m-%d %H:%M')" >> $L
