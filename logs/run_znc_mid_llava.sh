#!/bin/bash
# ZnC (r0.65g2l16, fixed at the 4-4.5% budgets) on LLaVA-OV-7B at ScanQA 9% (K 787) and SQA3D 8% (K 700), seed 0,
# test splits, both datasets in parallel. Queued after the Qwen3-VL-4B runs (user order, 2026-12-14). Detached.
cd /mnt/data1/cover
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=logs/znc.log
until grep -q "QWEN ALL_DONE" $L; do sleep 60; done
echo "MID start $(date '+%m-%d %H:%M') pid $$" >> $L
echo "| $(date '+%Y-%m-%d') | ZnC (ρ 0.65, γ 2, cut at 16), LLaVA-OV-7B | ScanQA 9%, SQA3D 8% | 0 | results/emq/znc/znc_mid_{scanqa,sqa}.jsonl | Larger-budget cells for the main table (configuration fixed at 4-4.5%) |" >> docs/test_eval_log.md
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
}
run mid_sqa --mode test --dataset sqa --json_path data/SQA/SQA_test.json --budgets 700 --seeds 0 --grid r0.65g2l16 --out results/emq/znc/znc_mid_sqa.jsonl &
sleep 180
run mid_scanqa --mode test --budgets 787 --seeds 0 --grid r0.65g2l16 --out results/emq/znc/znc_mid_scanqa.jsonl &
wait
echo "MID ALL_DONE $(date '+%m-%d %H:%M')" >> $L
