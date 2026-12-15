"""
Large ScanQA dev split (devL) for tuning ZnC toward the 4.5 % target without touching ScanQA val (our test set):
150 ScanQA-train scenes not in ScanQA val, SQA3D val/test or the existing 40-scene dev split (every k-th of the sorted
remainder), up to 30 questions each (seeded), 12 uniformly sampled views from data/scannetv2/frames_square (same frames,
depth, pose and intrinsics as the evaluation frames), exactly as scripts/make_scanqa_dev.py.
-> data/ScanQA/ScanQA_devL.json, data/scannetv2/ScanQA_devL12/<scene>/{color,depth,pose} (symlinks)
"""
import json
import os
import random

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
random.seed(1)
ld = lambda f: json.load(open(f))
tr = ld("data/ScanQA/ScanQA_v1.0_train.json")
excl = {x["scene_id"] for f in ("data/ScanQA/ScanQA_v1.0_val.json", "data/SQA/SQA_val.json", "data/SQA/SQA_test.json",
                                "data/ScanQA/ScanQA_dev.json") for x in ld(f)}
by = {}
for x in tr:
    by.setdefault(x["scene_id"], []).append(x)
rest = [s for s in sorted(by) if s not in excl and os.path.isdir(f"data/scannetv2/frames_square/{s}/color")]
scenes = rest[::max(1, len(rest) // 150)][:150]
out, OUT = [], "data/scannetv2/ScanQA_devL12"
for sid in scenes:
    src = f"data/scannetv2/frames_square/{sid}"
    ids = sorted((int(f.split(".")[0]) for f in os.listdir(f"{src}/color")))
    pick = [ids[i] for i in np.linspace(0, len(ids) - 1, 12).round().astype(int)]
    for sub, ext in (("color", "jpg"), ("depth", "png"), ("pose", "txt")):
        os.makedirs(f"{OUT}/{sid}/{sub}", exist_ok=True)
        for i in pick:
            dst = f"{OUT}/{sid}/{sub}/{i}.{ext}"
            assert os.path.exists(f"{src}/{sub}/{i}.{ext}"), (sid, sub, i)
            if not os.path.lexists(dst):
                os.symlink(os.path.abspath(f"{src}/{sub}/{i}.{ext}"), dst)
    out += random.sample(by[sid], min(30, len(by[sid])))
json.dump(out, open("data/ScanQA/ScanQA_devL.json", "w"))
print(f"ScanQA devL: {len(scenes)} scenes (of {len(rest)} eligible), {len(out)} questions; overlap with excluded splits: {len(set(scenes) & excl)}")
