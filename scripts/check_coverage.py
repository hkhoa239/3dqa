"""
Label-free coverage check (why does DIEM lose spatial-relation questions to CoVeR at larger budgets?).
For ScanQA scenes and budgets 9/14/23%, compare the selections of CoVeR, DIEM (r=128) and DIEM-exact (r=1024),
all question-free, seed 0, sync-free revival (the evaluated variants):
  3D coverage      distance from every valid token's 3D point to the nearest kept token: mean, p90, max (largest gap)
  mesh coverage    distance from visible ScanNet-mesh samples to the nearest kept token: median, p90 (scenes with a mesh)
  appearance       mean squared distance of every token to the nearest kept token in the exact decoder metric
                   (standardized r=1024 features): the representation error DIEM-exact minimizes in its appearance block
  padding kept     kept tokens that are image padding (carry no content)
No QA labels are used. -> results/coverage_check.json
"""
import json
import os
import statistics as stt
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import emq_lab as L  # noqa: E402
import check_avox as CA  # noqa: E402
from llava.model import diem as dm  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
rng = np.random.default_rng(0)
m1024 = lab.diem_metric(1024)
scenes = sorted({x["scene_id"] for x in json.load(open("data/ScanQA/ScanQA_v1.0_val.json"))})
scenes = [s for s in scenes if os.path.exists(f"data/scannetv2/ScanQA_uniform12/{s}")]
scenes = scenes[:: max(1, len(scenes) // 12)][:12]


def nn_dist(P, S, chunk=4096):
    return torch.cat([torch.cdist(P[s:s + chunk], S).min(1).values for s in range(0, P.shape[0], chunk)])


rows = []
for sid in scenes:
    root = "data/scannetv2/ScanQA_uniform12"
    sc = lab.load_scene(os.path.join(root, sid))
    xyz_f, valid_f = sc["geo"][1]
    P_all = xyz_f.reshape(-1, 3)
    sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, K=787)
    P = sp["p"].float()                                            # valid tokens (filled geometry)
    spx = lab.diem_space(sc, sp, 1024, 1.0)
    A = spx["Z"][:, 3:]                                            # standardized exact-metric appearance block
    ply = f"data/scannetv2/scans/{sid}/{sid}_vh_clean_2.ply"
    mo = None
    if os.path.exists(ply):
        CA.ev.device = "cpu"
        g = CA.scene_geometry(os.path.join(root, sid))
        CA.ev.device = dev
        v, f = CA.read_ply(ply)
        ms, _ = CA.sample_mesh(v, f, 200000, rng)
        mo = ms[CA.visible_count(ms, g) > 0].float().to(dev)
    pos_of_valid = torch.full((P_all.shape[0],), -1, dtype=torch.long, device=dev)
    pos_of_valid[sp["vidx"]] = torch.arange(sp["vidx"].numel(), device=dev)
    row = dict(scene=sid, n_valid=int(P.shape[0]), mesh=mo is not None, K={})
    for K in (787, 1225, 2012):
        spK = lab.space(sc, 1, 1.0, a.voxel, geo=1, K=K)
        w = spK["wcov"] * (a.floor + 1.0) ** a.gamma
        masks = {"CoVeR": L.cover_mask(lab, sc, K)}
        for name, r in (("DIEM r128", 128), ("DIEM-exact", 1024)):
            spd = lab.diem_space(sc, spK, r, 1.0)
            masks[name] = L.quantize(lab, sc, K, w, emit="medoid", space=spd, seed=0, revive_impl="nosync")[0]
        out = {}
        for name, m in masks.items():
            gi = torch.where(m.reshape(-1))[0]
            loc = pos_of_valid[gi]
            keep = loc >= 0
            S3 = P_all[gi[keep]].float()
            d3 = nn_dist(P, S3)
            dA = nn_dist(A, A[loc[keep]])
            o = dict(kept=int(gi.numel()), kept_on_valid=int(keep.sum()),
                     padding_kept=int(sc["is_pad"].reshape(-1)[gi].sum()),
                     cov3d_mean=float(d3.mean()), cov3d_p90=float(d3.quantile(0.9)), cov3d_max=float(d3.max()),
                     app_err=float(dA.pow(2).mean()))
            if mo is not None:
                dm_ = nn_dist(mo, S3)
                o.update(mesh_med=float(dm_.median()), mesh_p90=float(dm_.quantile(0.9)))
            out[name] = o
        row["K"][K] = out
    rows.append(row)
    print(sid, {K: {n: (round(o["cov3d_p90"], 3), round(o["cov3d_max"], 3), round(o["app_err"], 3), o.get("mesh_p90"))
                    for n, o in v.items()} for K, v in row["K"].items()}, flush=True)

summ = {}
for K in (787, 1225, 2012):
    for name in ("CoVeR", "DIEM r128", "DIEM-exact"):
        vals = [r["K"][K][name] for r in rows]
        mesh = [x for x in vals if "mesh_p90" in x]
        summ[f"{name}@{K}"] = dict(
            cov3d_mean=stt.mean(x["cov3d_mean"] for x in vals), cov3d_p90=stt.mean(x["cov3d_p90"] for x in vals),
            cov3d_max=stt.mean(x["cov3d_max"] for x in vals), app_err=stt.mean(x["app_err"] for x in vals),
            padding_kept=stt.mean(x["padding_kept"] for x in vals), kept_on_valid=stt.mean(x["kept_on_valid"] for x in vals),
            mesh_med=stt.mean(x["mesh_med"] for x in mesh) if mesh else None,
            mesh_p90=stt.mean(x["mesh_p90"] for x in mesh) if mesh else None, n_mesh=len(mesh))
json.dump(dict(scenes=scenes, rows=rows, summary=summ), open("results/coverage_check.json", "w"), indent=1)
print("| Budget | Method | 3D mean (m) | 3D p90 (m) | largest gap (m) | mesh median (m) | mesh p90 (m) | appearance err | padding kept | kept on valid |")
print("|---|---|---|---|---|---|---|---|---|---|")
for k, s in summ.items():
    name, K = k.split("@")
    f = lambda x: "–" if x is None else f"{x:.3f}"
    print(f"| {K} | {name} | {s['cov3d_mean']:.3f} | {s['cov3d_p90']:.3f} | {s['cov3d_max']:.3f} | {f(s['mesh_med'])} | "
          f"{f(s['mesh_p90'])} | {s['app_err']:.3f} | {s['padding_kept']:.0f} | {s['kept_on_valid']:.0f} |")
print("WROTE results/coverage_check.json")
