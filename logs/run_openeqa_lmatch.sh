#!/bin/bash
# OpenEQA LLM-Match with the official scorer (third_party/open-eqa/evaluate-predictions.py, judge gpt-4o via scripts/openeqa_score.py; the default gpt-4-1106-preview is deprecated).
# Key, first found: $OPENAI_API_KEY, the project's .env (OPENAI_API_KEY=...), ~/.openai_key. Sends each question,
# reference and prediction to the OpenAI API. Resumable: the scorer keeps per-question scores in results/openeqa/metrics/.
cd /mnt/data1/cover/third_party/open-eqa
echo $$ > /mnt/data1/cover/logs/run_openeqa_lmatch.pid
source /mnt/data1/cover/.venv/bin/activate
if [ -z "$OPENAI_API_KEY" ] && [ -s /mnt/data1/cover/.env ]; then
  OPENAI_API_KEY="$(sed -n 's/^[[:space:]]*\(export[[:space:]]\+\)\?OPENAI_API_KEY[[:space:]]*=[[:space:]]*["'\'']\?\([^"'\''[:space:]]*\).*/\2/p' /mnt/data1/cover/.env | tail -1)"
fi
if [ -z "$OPENAI_API_KEY" ] && [ -s ~/.openai_key ]; then OPENAI_API_KEY="$(tr -d '[:space:]' < ~/.openai_key)"; fi
[ -n "$OPENAI_API_KEY" ] || { echo "no OpenAI key: set OPENAI_API_KEY in /mnt/data1/cover/.env"; exit 1; }
export OPENAI_API_KEY
OUT=/mnt/data1/cover/results/openeqa
LOG=/mnt/data1/cover/logs
# 1) 5-question dry run: checks the key and that the judge model is still served
python /mnt/data1/cover/scripts/openeqa_score.py --model gpt-4o $OUT/preds/emq_8.json --dataset $OUT/questions_answered.json \
  --output-directory $OUT/metrics_dryrun --dry-run > $LOG/lmatch_dryrun.log 2>&1 || { echo "DRY RUN FAILED"; tail -5 $LOG/lmatch_dryrun.log; exit 1; }
echo "dry run ok: $(grep 'final score' $LOG/lmatch_dryrun.log)"
# 2) every prediction file, EMQ first, the five budgets in parallel
for group in emq cover; do
  for f in $OUT/preds/${group}_*.json; do
    python /mnt/data1/cover/scripts/openeqa_score.py --model gpt-4o $f --dataset $OUT/questions_answered.json --output-directory $OUT/metrics \
      > $LOG/lmatch_$(basename $f .json).log 2>&1 &
  done
  wait
  echo "$group done $(date +%H:%M)"
done
python /mnt/data1/cover/scripts/openeqa_export.py --collect
echo ALL_DONE
