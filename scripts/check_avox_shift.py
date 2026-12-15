"""
[EMQ] Reliability of the coverage prior under a shift of the voxel grid (geometry only, CPU).

The voxel grid's origin is arbitrary, so a prior that describes the scene should barely change when the grid is
moved. For edge h, w(h) is computed with the grid at the origin and with the grid shifted by s, s uniform in
[0, h)^3 (4 draws); reported is the mean Pearson correlation of log w between the two (1 = the weights are a
property of the scene; 0 = they are set by where the grid cuts). Adaptive edges are those of check_avox
(c * K occupied voxels, K = 2,012). Same token positions as emq_lab (fill=1).

  python scripts/check_avox_shift.py --out results/avox_shift.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_avox as C  # noqa: E402
from llava.model import emeans as em  # noqa: E402

EDGES = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6]
K = 2012


def shifted_weights(p, h, s):
    return em.voxel_density_weights(p + s, h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/avox_shift.json")
    ap.add_argument("--stride", type=int, default=3, help="every k-th scene of each split")
    a = ap.parse_args()
    torch.set_num_threads(8)
    rng = np.random.default_rng(0)
    jobs = []
    for js, root in (("data/ScanQA/ScanQA_v1.0_val.json", "data/scannetv2/ScanQA_uniform12"),
                     ("data/SQA/SQA_test.json", "data/scannetv2/SQA_uniform12")):
        sids = sorted({x["scene_id"] for x in json.load(open(js))})
        jobs += [(s, root) for s in sids[::a.stride] if os.path.exists(os.path.join(root, s))]
    res = []
    for i, (sid, root) in enumerate(jobs):
        p = C.scene_geometry(os.path.join(root, sid))["p"]
        row = dict(scene=sid, n=int(p.shape[0]), corr={})
        edges = [(f"fixed {h}", h) for h in EDGES] + \
                [(f"adaptive c={c}", em.adaptive_voxel_size(p, c * K)[0]) for c in (0.4, 1.0)]
        for name, h in edges:
            w0 = em.voxel_density_weights(p, h).log()
            cs = []
            for _ in range(4):
                s = torch.from_numpy(rng.random(3) * h).float()
                w1 = shifted_weights(p, h, s).log()
                cs.append(torch.corrcoef(torch.stack([w0, w1]))[0, 1].item())
            row["corr"][name] = dict(h=h, corr=float(np.mean(cs)))
        res.append(row)
        print(f"[{i + 1}/{len(jobs)}] {sid} " + " ".join(f"{k.split()[-1]}:{v['corr']:.2f}" for k, v in row["corr"].items()),
              flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
