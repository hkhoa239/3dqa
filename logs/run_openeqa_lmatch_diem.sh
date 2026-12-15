#!/bin/bash
# OpenEQA LLM-Match (official prompt, GPT-4o judge via scripts/openeqa_score.py) for DIEM's ScanNet answers
# (results/openeqa/preds/diem_*.json), plus a judge-drift check: CoVeR's 8% answers re-scored into metrics_recheck/ and
# compared with the cached scores of 2026-11-24. Sends each question, reference and prediction to the OpenAI API.
# Key, first found: $OPENAI_API_KEY, the project's .env (OPENAI_API_KEY=...), ~/.openai_key (never printed).
cd /mnt/data1/cover/third_party/open-eqa
source /mnt/data1/cover/.venv/bin/activate
if [ -z "$OPENAI_API_KEY" ] && [ -s /mnt/data1/cover/.env ]; then
  OPENAI_API_KEY="$(sed -n 's/^[[:space:]]*\(export[[:space:]]\+\)\?OPENAI_API_KEY[[:space:]]*=[[:space:]]*["'\'']\?\([^"'\''[:space:]]*\).*/\2/p' /mnt/data1/cover/.env | tail -1)"
fi
if [ -z "$OPENAI_API_KEY" ] && [ -s ~/.openai_key ]; then OPENAI_API_KEY="$(tr -d '[:space:]' < ~/.openai_key)"; fi
[ -n "$OPENAI_API_KEY" ] || { echo "no OpenAI key"; exit 1; }
export OPENAI_API_KEY
OUT=/mnt/data1/cover/results/openeqa
LOG=/mnt/data1/cover/logs
L=$LOG/lmatch_diem.log
python /mnt/data1/cover/scripts/openeqa_score.py --model gpt-4o $OUT/preds/diem_8.json --dataset $OUT/questions_answered.json \
  --output-directory $OUT/metrics_dryrun_diem --dry-run > $LOG/lmatch_dryrun_diem.log 2>&1 || { echo "DRY RUN FAILED" >> $L; tail -5 $LOG/lmatch_dryrun_diem.log >> $L; exit 1; }
echo "dry run ok $(date +%H:%M): $(grep 'final score' $LOG/lmatch_dryrun_diem.log)" >> $L
for f in $OUT/preds/diem_*.json; do
  python /mnt/data1/cover/scripts/openeqa_score.py --model gpt-4o $f --dataset $OUT/questions_answered.json \
    --output-directory $OUT/metrics > $LOG/lmatch_$(basename $f .json).log 2>&1 &
done
mkdir -p $OUT/metrics_recheck
python /mnt/data1/cover/scripts/openeqa_score.py --model gpt-4o $OUT/preds/cover_8.json --dataset $OUT/questions_answered.json \
  --output-directory $OUT/metrics_recheck > $LOG/lmatch_cover_8_recheck.log 2>&1 &
wait
echo "scored $(date +%H:%M)" >> $L
cd /mnt/data1/cover && python scripts/openeqa_export.py --collect >> $L 2>&1
echo "LMATCH DIEM ALL_DONE $(date +%H:%M)" >> $L
