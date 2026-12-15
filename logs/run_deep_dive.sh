#!/bin/bash
# Deep-dive analysis (GPU part) after the no-reuse timing benchmark: smoke (1 scene per set), full selection +
# attention diagnostic, aggregation tables/figures, qualitative figures.
cd /mnt/data1/cover
# (user request: run now; the timing benchmark was stopped)
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/deep_dive.log
echo "smoke start $(date +%H:%M)" >> $L
DD_LIMIT=1 python scripts/deep_dive_sel.py > logs/deep_dive_smoke.log 2>&1 || { echo "SMOKE FAILED $(date +%H:%M)" >> $L; exit 1; }
echo "full start $(date +%H:%M)" >> $L
python scripts/deep_dive_sel.py > logs/deep_dive_sel.log 2>&1 || { echo "SEL FAILED $(date +%H:%M)" >> $L; exit 1; }
python scripts/deep_dive_agg.py > results/deep_dive/agg_tables.md 2>&1 || echo "AGG FAILED $(date +%H:%M)" >> $L
python scripts/deep_dive_qual.py > logs/deep_dive_qual.log 2>&1 || echo "QUAL FAILED $(date +%H:%M)" >> $L
echo "DEEP DIVE ALL_DONE $(date +%H:%M)" >> $L
