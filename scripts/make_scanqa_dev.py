"""
Build a ScanQA *dev* split for model selection without touching ScanQA val (our test set): 40 ScanQA-train scenes
(every 14th of the sorted 562; none overlaps ScanQA val, SQA3D val or SQA3D test), up to 30 questions each (seeded),
12 views per scene sampled uniformly from data/scannetv2/frames_square (same 320x240 frames, depth, pose and intrinsics
as the evaluation frames; the eval loader already reads intrinsics from frames_square).
-> data/ScanQA/ScanQA_dev.json, data/scannetv2/ScanQA_dev12/<scene>/{color,depth,pose} (symlinks)
"""
import json
import os
import random

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
random.seed(0)
ld = lambda f: json.load(open(f))
tr = ld("data/ScanQA/ScanQA_v1.0_train.json")
excl = {x["scene_id"] for f in ("data/ScanQA/ScanQA_v1.0_val.json", "data/SQA/SQA_val.json", "data/SQA/SQA_test.json") for x in ld(f)}
by = {}
for x in tr:
    by.setdefault(x["scene_id"], []).append(x)
scenes = [s for s in sorted(by) if s not in excl][::14][:40]
out, OUT = [], "data/scannetv2/ScanQA_dev12"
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
json.dump(out, open("data/ScanQA/ScanQA_dev.json", "w"))
print(f"ScanQA dev: {len(scenes)} scenes, {len(out)} questions; overlap with excluded splits: {len(set(scenes) & excl)}")
