#!/bin/bash
# ZnC at ScanQA 14% and SQA3D 17% on LLaVA-OV-7B (K 1225 / 1487) and Qwen3-VL-4B (K 504 / 612), seed 0, test splits.
# User order (2026-12-14): start after the LLaVA 9%/8% runs (MID ALL_DONE). Per dataset one chain: LLaVA, then Qwen;
# the two chains run in parallel. Configuration fixed at 4-4.5% (rho 0.65, gamma 2; cut at 16 / 20). Detached.
cd /mnt/data1/cover
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/znc.log
until grep -q "MID ALL_DONE" $L; do sleep 60; done
echo "HI start $(date '+%m-%d %H:%M') pid $$" >> $L
echo "| $(date '+%Y-%m-%d') | ZnC (ρ 0.65, γ 2), LLaVA-OV-7B (cut at 16) and Qwen3-VL-4B (cut at 20; plus our pool + CORA's cut) | ScanQA 14%, SQA3D 17% | 0 | results/emq/znc/znc_hi_{scanqa,sqa}.jsonl, results/znc_qwen/test_hi_{scanqa,sqa}.jsonl | Larger-budget cells for the main table (configuration fixed at 4-4.5%) |" >> docs/test_eval_log.md
run () {
  local name=$1 py=$2 need=$3; shift 3
  for attempt in 1 2 3; do
    while true; do
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
      [ "$free" -ge "$need" ] && break
      sleep 60
    done
    if $py "$@" >> logs/znc_$name.log 2>&1; then echo "$name DONE $(date '+%m-%d %H:%M')" >> $L; return 0; fi
    echo "$name FAILED attempt $attempt $(date '+%m-%d %H:%M')" >> $L; sleep 120
  done
}
LP=.venv/bin/python
QP=.venv-qwen3/bin/python
( run hi_llava_scanqa $LP 18000 scripts/eval_znc.py --mode test --budgets 1225 --seeds 0 --grid r0.65g2l16 --out results/emq/znc/znc_hi_scanqa.jsonl
  run hi_qwen_scanqa $QP 14000 scripts/qwen_znc.py --mode test --dataset scanqa --budgets 504 --out results/znc_qwen/test_hi_scanqa.jsonl ) &
sleep 180
( run hi_llava_sqa $LP 18000 scripts/eval_znc.py --mode test --dataset sqa --json_path data/SQA/SQA_test.json --budgets 1487 --seeds 0 --grid r0.65g2l16 --out results/emq/znc/znc_hi_sqa.jsonl
  run hi_qwen_sqa $QP 14000 scripts/qwen_znc.py --mode test --dataset sqa --budgets 612 --out results/znc_qwen/test_hi_sqa.jsonl ) &
wait
echo "HI ALL_DONE $(date '+%m-%d %H:%M')" >> $L
