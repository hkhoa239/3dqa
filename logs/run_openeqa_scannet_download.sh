#!/bin/bash
# OpenEQA (EM-EQA) ScanNet episodes: download the .sens of the 89 scenes into data/scannetv2/scans{,_test}/<id>/.
# Resumable: scenes whose .sens already exists are skipped (the downloader writes to a temp file and renames).
# The two stdin answers are: confirm the ScanNet terms of use (already accepted for the earlier download), keep .sens.
cd /mnt/data1/cover
echo $$ > logs/run_openeqa_scannet_download.pid
source .venv/bin/activate
SCENES=$(python3 -I -c "import json; print(' '.join(sorted({x['episode_history'].split('-')[-1] for x in json.load(open('third_party/open-eqa/data/open-eqa-v0.json')) if 'scannet' in x['episode_history']})))")
echo "$(echo $SCENES | wc -w) scenes"
for s in $SCENES; do
  for attempt in 1 2 3; do
    if [ -s data/scannetv2/scans/$s/$s.sens ] || [ -s data/scannetv2/scans_test/$s/$s.sens ]; then echo "have $s"; break; fi
    echo "=== $s attempt $attempt $(date +%H:%M:%S)"
    printf '\n\n' | python scripts/download_data.py -o data/scannetv2 --id $s --type .sens
    sleep 5
  done
done
missing=0
for s in $SCENES; do [ -s data/scannetv2/scans/$s/$s.sens ] || [ -s data/scannetv2/scans_test/$s/$s.sens ] || missing=$((missing+1)); done
echo "MISSING=$missing"
echo ALL_DONE
