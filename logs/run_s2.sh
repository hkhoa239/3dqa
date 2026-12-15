#!/bin/bash
cd /mnt/data1/cover
source .venv/bin/activate
# Run A: 12 views — controls, scene-level ablations, p5s pool with cached probe, e-means on p5s relevance
python scripts/emq_lab.py --budgets 1225 --stride 4 --tag s2a_k1225 \
  --variants "cover,rand,cover_np,emq0:fill=1,emq0:lam=0,emq0:vox=0,top:pool=p5x:e=0,wem:pool=p5x:fill=1,wem:pool=p5x:fill=1:q=last" \
  > logs/s2a_k1225.log 2>&1
# Run B: 24 views into the same 1225-token budget
python scripts/emq_lab.py --budgets 1225 --stride 4 --n_frames 24 --tag s2b_k1225_f24 \
  --variants "cover,cover_np,emq0:fill=1,top:e=0,top:pool=p5x:e=0,wem:pool=p5x:fill=1" \
  > logs/s2b_k1225_f24.log 2>&1
echo ALL_DONE >> logs/s2b_k1225_f24.log
