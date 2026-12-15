#!/bin/bash
# regenerate the qualitative figure for the seed version once the SQA3D 56% run has freed GPU memory
cd /mnt/data1/cover
until grep -q "sqa 4899 DONE" logs/seed_rest.log; do sleep 60; done
.venv/bin/python scripts/qual_vis.py > logs/qual_vis_seed.log 2>&1 && echo "QUAL DONE $(date +%H:%M)" >> logs/seed_rest.log || echo "QUAL FAILED" >> logs/seed_rest.log
.venv/bin/python scripts/paper_tables_dv.py > logs/paper_tables_dv.log 2>&1
