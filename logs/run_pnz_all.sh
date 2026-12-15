#!/bin/bash
# Detached PnZ pipeline: G0 unit tests + G1 dev calibration (resumes saved scenes), then G2 full test splits only if the
# pre-declared dev rule chose a configuration (run_pnz_test.sh checks results/pnz/calib_summary.json itself).
cd /mnt/data1/cover
echo "PIPELINE start $(date '+%m-%d %H:%M') pid $$" >> logs/pnz.log
bash logs/run_pnz_calib.sh || { echo "PIPELINE stop: calibration did not finish $(date '+%m-%d %H:%M')" >> logs/pnz.log; exit 1; }
bash logs/run_pnz_test.sh
echo "PIPELINE end $(date '+%m-%d %H:%M')" >> logs/pnz.log
