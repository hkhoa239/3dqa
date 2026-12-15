#!/bin/bash
# SQA3D screen (every 3rd test question, 1,173), 23% budget, seed 0: LLM-free changes to EMQ.
# pos=orig: kept tokens keep their all-token RoPE positions at answer time.
# sgq=q: SigLIP text = question sentence only; sgq=split: situation and question embedded separately.
# rel=sgC: ClearCLIP-style SigLIP last layer (q-q attention, no residual, no FFN).
cd /mnt/data1/cover
echo $$ > logs/run_sqa_screen.pid
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
B="wem:pool=full:fill=1"
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 2012 --settle_s 0 --pca_seed 0 \
  --stride 3 --out results/emq/rel23/sqa_screen.jsonl \
  --variants "$B:rel=none,$B:rel=none:pos=orig,$B:rel=sgL:app=1:pos=orig,$B:rel=sgL:sgq=q:app=1,$B:rel=sgC:sgq=q:app=1,$B:rel=sgL:sgq=split:app=1,$B:rel=sgC:sgq=split:app=1" \
  >> logs/sqa_screen.log 2>&1
echo ALL_DONE >> logs/sqa_screen.log
