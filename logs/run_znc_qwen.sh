#!/bin/bash
# ZnC on Qwen3-VL-4B (scripts/qwen_znc.py, docs/znc_qwen.md): unit checks, then per dataset (in parallel) ZnC + our
# pool + CORA's cut at the two requested budgets, then the all-token reference (protocol check). Writes
# "QWEN ALL_DONE" to logs/znc.log, which releases the queued LLaVA 9%/8% runs (logs/run_znc_mid_llava.sh). Detached.
cd /mnt/data1/cover
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
PY=.venv-qwen3/bin/python
L=logs/znc.log
O=results/znc_qwen
mkdir -p $O
echo "QWEN start $(date '+%m-%d %H:%M') pid $$" >> $L
$PY scripts/qwen_znc.py --mode unit > logs/znc_qwen_unit.log 2>&1
if ! grep -q '"all_pass": true' $O/unit.json; then echo "QWEN UNIT FAILED $(date '+%m-%d %H:%M') (see results/znc_qwen/unit.json); QWEN ALL_DONE" >> $L; exit 1; fi
echo "QWEN unit pass $(date '+%m-%d %H:%M')" >> $L
echo "| $(date '+%Y-%m-%d') | ZnC (ρ 0.65, γ 2, cut at 20) and our pool + CORA's cut, Qwen3-VL-4B; all-token reference | ScanQA 4.5%, 9%; SQA3D 4%, 8% | 0 | results/znc_qwen/{test,full}_{scanqa,sqa}.jsonl | New backbone; configuration fixed on LLaVA, not tuned on Qwen |" >> docs/test_eval_log.md
run () {
  local name=$1; shift
  for attempt in 1 2 3; do
    while true; do
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
      [ "$free" -ge 14000 ] && break
      sleep 60
    done
    if $PY scripts/qwen_znc.py "$@" >> logs/znc_qwen_$name.log 2>&1; then echo "qwen_$name DONE $(date '+%m-%d %H:%M')" >> $L; return 0; fi
    echo "qwen_$name FAILED attempt $attempt $(date '+%m-%d %H:%M')" >> $L; sleep 120
  done
}
( run test_scanqa --mode test --dataset scanqa --budgets 162,324 --out $O/test_scanqa.jsonl; run full_scanqa --mode full --dataset scanqa --out $O/full_scanqa.jsonl ) &
sleep 90
( run test_sqa --mode test --dataset sqa --budgets 144,288 --out $O/test_sqa.jsonl; run full_sqa --mode full --dataset sqa --out $O/full_sqa.jsonl ) &
wait
echo "QWEN ALL_DONE $(date '+%m-%d %H:%M')" >> $L
