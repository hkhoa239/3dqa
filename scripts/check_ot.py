"""
[EMQ] Pre-run check for OT e-means (ot=1, docs/emq_math.md §9.10) on real scenes, question-free weights, no QA labels.
Same scenes and metrics as check_rpow_bv.py (alpha, J2, Jmax, nn, mesh cover, time), plus cell-mass balance:
mean |K m_k - 1| (0 = every cell carries exactly 1/K of the weighted mass) and the share of empty cells before the
top-up. Plain e-means and OT e-means use the same seed.

  python scripts/check_ot.py --out results/ot_check.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emq_lab as L  # noqa: E402
import check_avox as CA  # noqa: E402
from check_rpow_bv import sel_metrics  # noqa: E402
import llava.model.emeans as em  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/ot_check.json")
    ap.add_argument("--budgets", default="3499,4724")
    a = ap.parse_args()
    budgets = [int(x) for x in a.budgets.split(",")]
    argv, sys.argv = sys.argv, ["emq_lab", "--pca_seed", "0", "--fill_depth", "1"]
    try:
        args = L.parse()
    finally:
        sys.argv = argv
    lab = L.Lab(args)
    rng = np.random.default_rng(0)
    prev = json.load(open("results/rpow_bv_check.json"))          # same 7 scenes as the rp/bv check
    roots = {}
    for js, root in (("data/ScanQA/ScanQA_v1.0_val.json", "data/scannetv2/ScanQA_uniform12"),
                     ("data/SQA/SQA_test.json", "data/scannetv2/SQA_uniform12")):
        for sid in {x["scene_id"] for x in json.load(open(js))}:
            if os.path.exists(os.path.join(root, sid)):
                roots.setdefault(sid, root)
    res = []
    for i, r0 in enumerate(prev):
        sid = r0["scene"]
        root = roots[sid]
        has_mesh = "cover_med" in r0["K"]["3499"]["base"]
        sc = lab.load_scene(os.path.join(root, sid))
        sp = lab.space(sc, 1, 1.0, args.voxel)
        Z, w = sp["Z"], sp["wcov"] * 1.1
        xyz_f, _ = sc["geo"][1]
        if has_mesh:
            CA.ev.device = "cpu"
            g = CA.scene_geometry(os.path.join(root, sid))
            CA.ev.device = lab.dev
            v, f = CA.read_ply(f"data/scannetv2/scans/{sid}/{sid}_vh_clean_2.ply")
            ms, _ = CA.sample_mesh(v, f, 200000, rng)
            mo = ms[CA.visible_count(ms, g) > 0]
        _, regions, _, _ = em.e_means(Z, 64, T=5, seed=123)
        row = dict(scene=sid, n=int(Z.shape[0]), K={})
        for K in budgets:
            out = {}
            for name, otf in (("base", False), ("ot", True)):
                for rep in range(2):                                       # second call is the timed one (warm)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    mask, _, labels, reps = L.quantize(lab, sc, K, w, emit="medoid", space=sp, seed=0, ot=otf)
                    torch.cuda.synchronize()
                    t_ = 1000 * (time.perf_counter() - t0)
                m = sel_metrics(Z, w, reps, regions, 64)
                m["ms"] = t_
                m["kept"] = int(mask.sum())
                k = int(labels.max()) + 1
                mass = torch.zeros(K, device=Z.device).index_add_(0, labels, w / w.sum())
                m["imbalance"] = float((K * mass - 1).abs().mean())
                m["empty"] = float((mass == 0).float().mean())
                if has_mesh:
                    sel = xyz_f.reshape(-1, 3)[mask.reshape(-1)].float().cpu()
                    dist = torch.cat([torch.cdist(mo[s:s + 4096], sel).min(1).values for s in range(0, mo.shape[0], 4096)])
                    m["cover_med"], m["cover_p90"] = float(dist.median()), float(dist.quantile(0.9))
                out[name] = m
            row["K"][K] = out
            b, o = out["base"], out["ot"]
            print(f"[{i + 1}/{len(prev)}] {sid} K={K} | kept {b['kept']}/{o['kept']} | alpha {b['alpha']:.2f}/{o['alpha']:.2f} | "
                  f"J2 {b['J2']:.4f}/{o['J2']:.4f} | Jmax {b['Jmax']:.2f}/{o['Jmax']:.2f} | imbalance {b['imbalance']:.2f}/{o['imbalance']:.2f} | "
                  f"empty {b['empty']:.1%}/{o['empty']:.1%} | "
                  + (f"cover {100 * b['cover_med']:.1f}/{100 * o['cover_med']:.1f} cm | " if has_mesh else "")
                  + f"ms {b['ms']:.0f}/{o['ms']:.0f}", flush=True)
        res.append(row)
        json.dump(res, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
