"""
[EMQ] Selection-level check of the coverage prior's resolution, on the scenes that have a ScanNet mesh.
With no relevance the EMQ selection is question-independent, so one selection per scene and setting is exact
(same code path as emq_lab, pca_seed 0, K = 2,012).

For each setting (fixed voxel edge or adaptive c) it reports, over the observed mesh surface:
  empty    fraction of occupied cells of the setting's own grid that receive no selected token
           (the coverage model predicts ~exp(-1/c) under a Poisson allocation of K/G tokens per cell)
  cover    distance from observed surface points to the nearest selected token: median / p90 (m)
  tv50     total-variation distance between selected-token count and observed area on 0.5 m cells
  views    min / max selected tokens per view

  python scripts/check_avox_sel.py --out results/avox_sel.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emq_lab as L  # noqa: E402
import check_avox as C  # noqa: E402

K = 2012
SETTINGS = [("fixed 0.1", 0.1, 0.0, 0.0), ("fixed 0.2", 0.2, 0.0, 0.0), ("fixed 0.3", 0.3, 0.0, 0.0),
            ("fixed 0.4", 0.4, 0.0, 0.0), ("adaptive c=0.4", 0.1, 0.4, 0.0), ("adaptive c=1", 0.1, 1.0, 0.0)]
# --anchor: pre-check for anchored e-means (does plain EMQ leave cells of the skeleton grid empty?)
ANCHOR_SETTINGS = [("fixed 0.1", 0.1, 0.0, 0.0), ("fixed 0.1 + anchor 0.4", 0.1, 0.0, 0.4), ("fixed 0.3", 0.3, 0.0, 0.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/avox_sel.json")
    ap.add_argument("--max_scenes", type=int, default=0)
    ap.add_argument("--anchor", action="store_true", help="anchored e-means pre-check settings")
    a = ap.parse_args()
    settings = ANCHOR_SETTINGS if a.anchor else SETTINGS
    argv, sys.argv = sys.argv, ["emq_lab", "--pca_seed", "0", "--fill_depth", "1"]
    try:
        args = L.parse()
    finally:
        sys.argv = argv
    lab = L.Lab(args)
    rng = np.random.default_rng(0)
    have = set(os.listdir("data/scannetv2/scans"))
    jobs = []
    for js, root in (("data/ScanQA/ScanQA_v1.0_val.json", "data/scannetv2/ScanQA_uniform12"),
                     ("data/SQA/SQA_test.json", "data/scannetv2/SQA_uniform12")):
        for sid in sorted({x["scene_id"] for x in json.load(open(js))} & have):
            ply = f"data/scannetv2/scans/{sid}/{sid}_vh_clean_2.ply"
            if os.path.exists(os.path.join(root, sid)) and os.path.exists(ply) and sid not in [j[0] for j in jobs]:
                jobs.append((sid, root))
    if a.max_scenes:
        jobs = jobs[:a.max_scenes]
    res = []
    for i, (sid, root) in enumerate(jobs):
        sc = lab.load_scene(os.path.join(root, sid))
        C.ev.device = "cpu"
        g = C.scene_geometry(os.path.join(root, sid))            # CPU copy of the same geometry, for the mesh tests
        C.ev.device = lab.dev
        v, f = C.read_ply(f"data/scannetv2/scans/{sid}/{sid}_vh_clean_2.ply")
        ms, _ = C.sample_mesh(v, f, 200000, rng)
        mo = ms[C.visible_count(ms, g) > 0]
        xyz_f, valid_f = sc["geo"][1]
        P_all = xyz_f.reshape(-1, 3)[valid_f.reshape(-1)].float().cpu()
        assert torch.allclose(P_all, g["p"], atol=1e-3), "geometry mismatch between harness and checker"
        row = dict(scene=sid, n=int(P_all.shape[0]), settings={})
        import llava.model.emeans as em
        edge_a, _ = em.adaptive_voxel_size(P_all.to(lab.dev), 0.4 * K)        # skeleton grid at alpha = 0.4
        occ_a = torch.unique(torch.floor(P_all / edge_a).long(), dim=0)
        for name, vox, c, anc in settings:
            sp = lab.space(sc, 1, 1.0, vox, geo=1, avox=c, K=K)
            w = sp["wcov"] * 1.1                     # rel=none: r = 1, floor 0.1, gamma 1 (as emq_lab)
            mask, _, _, _ = L.quantize(lab, sc, K, w, emit="medoid", space=sp, anchor=anc)
            sel = xyz_f.reshape(-1, 3)[mask.reshape(-1)].float().cpu()
            h = sp["voxel"]
            occ = torch.unique(torch.floor(P_all / h).long(), dim=0)
            hit = torch.unique(torch.floor(sel / h).long(), dim=0)
            G = occ.shape[0]
            empty = 1.0 - hit.shape[0] / G
            dist = torch.cat([torch.cdist(mo[s:s + 4096], sel).min(1).values for s in range(0, mo.shape[0], 4096)])
            tv = C.tv_cells(sel, torch.ones(sel.shape[0]), mo, torch.ones(mo.shape[0]), 0.5, rng)
            per_view = mask.sum(1).cpu()
            hit_a = torch.unique(torch.floor(sel / edge_a).long(), dim=0)
            empty_a = 1.0 - (torch.isin(occ_a.view(-1, 3).mul(torch.tensor([1, 10 ** 5, 10 ** 10])).sum(1),
                                        hit_a.view(-1, 3).mul(torch.tensor([1, 10 ** 5, 10 ** 10])).sum(1))
                             .float().mean().item())
            row["settings"][name] = dict(h=h, G=G, K_over_G=K / G, empty=empty, poisson=math.exp(-K / G),
                                         skel_edge=edge_a, empty_at_skel_grid=empty_a, cover_max=dist.max().item(),
                                         cover_med=dist.median().item(), cover_p90=dist.quantile(0.9).item(),
                                         tv50=tv, view_min=int(per_view.min()), view_max=int(per_view.max()),
                                         kept=int(mask.sum()))
        res.append(row)
        print(f"[{i + 1}/{len(jobs)}] {sid} " + " | ".join(
            f"{k.split()[-1]} h={s['h']:.2f} empty={s['empty']:.2f} cov={100 * s['cover_med']:.0f}/{100 * s['cover_p90']:.0f}cm"
            for k, s in row["settings"].items()), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
