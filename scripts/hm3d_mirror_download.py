"""
[HM3D] The OpenEQA HM3D episode frames (RGB only, 1920x1080, the official extraction) from the Hugging Face mirror
AIGeeksGroup/OpenEQA (the official Dropbox links expired). One tar per episode; resumable (size check against the HF
listing); safe extraction (tarfile data filter).
  -> data/openeqa/hm3d_mirror/tars/<episode>.tar, data/openeqa/hm3d_mirror/frames/<episode>/<NNNNN>-rgb.png
"""
import json
import os
import tarfile

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "https://huggingface.co/datasets/AIGeeksGroup/OpenEQA"
OUT = os.path.join(ROOT, "data/openeqa/hm3d_mirror")
eps = sorted({x["episode_history"].split("/")[-1] for x in json.load(open(os.path.join(ROOT, "third_party/open-eqa/data/open-eqa-v0.json")))
              if "hm3d" in x["episode_history"]})
listing = {os.path.basename(x["path"]): x["size"] for x in
           requests.get("https://huggingface.co/api/datasets/AIGeeksGroup/OpenEQA/tree/main/hm3d-v0", timeout=60).json()}
os.makedirs(os.path.join(OUT, "tars"), exist_ok=True)
os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)
missing = [e for e in eps if e + ".tar" not in listing]
print(f"{len(eps)} HM3D episodes in OpenEQA; {len(eps) - len(missing)} on the mirror; missing: {missing}", flush=True)
for i, e in enumerate(eps):
    if e in missing:
        continue
    tar = os.path.join(OUT, "tars", e + ".tar")
    if not (os.path.exists(tar) and os.path.getsize(tar) == listing[e + ".tar"]):
        with requests.get(f"{REPO}/resolve/main/hm3d-v0/{e}.tar", stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tar, "wb") as f:
                for chunk in r.iter_content(1 << 22):
                    f.write(chunk)
        assert os.path.getsize(tar) == listing[e + ".tar"], (e, os.path.getsize(tar), listing[e + ".tar"])
    if not os.path.isdir(os.path.join(OUT, "frames", e)):
        with tarfile.open(tar) as t:
            t.extractall(os.path.join(OUT, "frames"), filter="data")
    n = len([f for f in os.listdir(os.path.join(OUT, "frames", e)) if f.endswith("-rgb.png")])
    print(f"[{i + 1}/{len(eps)}] {e}: {n} frames", flush=True)
print("MIRROR DONE", flush=True)
