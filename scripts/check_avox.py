"""
[EMQ] Checks of the coverage-prior resolution (fixed vs adaptive voxel) on real scenes, before any accuracy run.
Geometry only (no model, CPU). Token positions are computed exactly as emq_lab.Lab.load_scene does (fill=1).
Ground truth is the ScanNet mesh (<scene>_vh_clean_2.ply, same frame as the camera poses).

  python scripts/check_avox.py --out results/avox_check.json

What is checked (K = token budget, h = voxel edge, G(h) = occupied voxels, w = coverage prior):
  C1 bisection   adaptive edge for G ~ c*K: achieved G / target, and monotonicity of G(h) on a fine grid
  C2 Lemma 1     every occupied voxel carries the same weight n/G
  C3 scatter     distance from a token to the nearest token of another view, for tokens whose surface another
                 view also sees (the scale at which one surface is represented by several tokens)
  C4 split rate  fraction of those cross-view pairs that fall in different voxels, vs the bound
                 P_split <= E min(1, |d|_1 / h) (Prop. 2b)
  C5 K/G         average number of kept tokens per occupied voxel (Prop. 2a needs <= 1)
  C6 fidelity    the purpose of the prior: the weighted token measure should follow observed surface AREA, not
                 how many views saw it. nu(x) = number of views that see x (projection + depth test).
                   bias  B = E_w[nu] / E_area[nu]   (1 = view multiplicity removed; >1 = over-weights well-seen)
                   TV_R  total-variation distance between weighted token mass and observed mesh area on cells of
                         edge R (4 random grid shifts), R = r_K = sqrt(A_obs / K) (the centroid spacing) and 0.5 m
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emq_lab as L  # noqa: E402  (sets cwd to the repo root; only constants and fill_holes are used)
import eval_scanqa as ev  # noqa: E402
from llava.model import emeans as em  # noqa: E402

ev.device = "cpu"
BUDGETS = [787, 1225, 2012, 3499, 4724]
FIXED = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0]
CS = [0.4, 1.0]


def read_ply(path):
    """Binary little-endian ScanNet mesh: vertices (x,y,z,r,g,b,a) and triangle faces."""
    with open(path, "rb") as f:
        nv = nf = 0
        while True:
            line = f.readline().decode().strip()
            if line.startswith("element vertex"):
                nv = int(line.split()[-1])
            elif line.startswith("element face"):
                nf = int(line.split()[-1])
            elif line == "end_header":
                break
        v = np.frombuffer(f.read(nv * 16), dtype=np.dtype([("xyz", "<f4", 3), ("rgba", "u1", 4)]))["xyz"]
        fc = np.frombuffer(f.read(nf * 13), dtype=np.dtype([("n", "u1"), ("i", "<i4", 3)]))
    assert (fc["n"] == 3).all()
    return v.astype(np.float64), fc["i"].astype(np.int64)


def sample_mesh(v, f, n, rng):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    idx = rng.choice(len(f), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    pts = (1 - s)[:, None] * a[idx] + (s * (1 - r2))[:, None] * b[idx] + (s * r2)[:, None] * c[idx]
    return torch.from_numpy(pts).float(), float(area.sum())


def scene_geometry(scene_dir):
    """As Lab.load_scene: per-patch mean of back-projected valid depth pixels, validity, hole fill (fill=1)."""
    cps = ev.list_first_n_frames(os.path.join(scene_dir, "color"))
    dps = ev.list_first_n_frames(os.path.join(scene_dir, "depth"))
    pps = ev.list_first_n_frames(os.path.join(scene_dir, "pose"))
    size0 = Image.open(cps[0]).size
    intr = ev.build_intrinsic(scene_dir, size0)
    depths = [ev.load_depth(d) for d in dps]
    poses = [ev.load_pose(p) for p in pps]
    imgs = [torch.from_numpy(np.array(ev.resize_and_pad_image(Image.open(p).convert("RGB"), [384, 384]))).float()
            .permute(2, 0, 1) for p in cps]
    V, G, P, NT = len(cps), L.GRID, L.PATCH, L.NTOK
    Hc = G * P
    fx, fy, cx, cy = float(intr[0, 0]), float(intr[1, 1]), float(intr[0, 2]), float(intr[1, 2])
    xyz = torch.zeros(V, NT, 3)
    frac = torch.zeros(V, NT)
    for b in range(V):
        d = depths[b]
        Hh, Ww = d.shape
        uu, vv = torch.meshgrid(torch.arange(Ww).float(), torch.arange(Hh).float(), indexing="xy")
        cam = torch.stack([(uu - cx) / fx * d, (vv - cy) / fy * d, d, torch.ones_like(d)], -1).view(-1, 4).T
        world = (poses[b] @ cam)[:3].T.view(Hh, Ww, 3)[:Hc, :Hc]
        ok = (d[:Hc, :Hc] > 0).float()
        cnt = ok.reshape(G, P, G, P).sum((1, 3))
        s = (world * ok[..., None]).reshape(G, P, G, P, 3).sum((1, 3))
        xyz[b] = (s / cnt.clamp_min(1)[..., None]).reshape(NT, 3)
        frac[b] = (cnt / (P * P)).reshape(NT)
    pix = torch.stack(imgs)[:, :, :Hc, :Hc].reshape(V, 3, G, P, G, P)
    is_pad = (pix.amax(dim=(1, 3, 5)) - pix.amin(dim=(1, 3, 5)) < 1e-6).reshape(V, NT)
    valid = (frac >= 0.5) & ~is_pad & torch.isfinite(xyz).all(-1)
    xyz_f, valid_f = L.fill_holes(xyz, valid, ~is_pad)
    vidx = torch.where(valid_f.reshape(-1))[0]
    return dict(p=xyz_f.reshape(-1, 3)[vidx], view=vidx // NT, depths=depths, poses=poses,
                K=(fx, fy, cx, cy), is_pad=is_pad, Hc=Hc)


def visible_count(X, g, tol=0.1):
    """nu(x): number of views whose depth map sees x (inside the non-padding crop, |z - depth| < tol)."""
    fx, fy, cx, cy = g["K"]
    nu = torch.zeros(X.shape[0], dtype=torch.long)
    Xh = torch.cat([X, torch.ones(X.shape[0], 1)], 1).T
    for b, (d, pose) in enumerate(zip(g["depths"], g["poses"])):
        c = (torch.linalg.inv(pose) @ Xh)[:3].T
        z = c[:, 2]
        u = (fx * c[:, 0] / z.clamp_min(1e-6) + cx).round().long()
        v = (fy * c[:, 1] / z.clamp_min(1e-6) + cy).round().long()
        inb = (z > 0.1) & (u >= 0) & (v >= 0) & (u < g["Hc"]) & (v < g["Hc"])
        ui, vi = u.clamp(0, g["Hc"] - 1), v.clamp(0, g["Hc"] - 1)
        notpad = ~g["is_pad"][b].view(L.GRID, L.GRID)[vi // L.PATCH, ui // L.PATCH]
        dd = d[vi, ui]
        nu += (inb & notpad & (dd > 0) & ((z - dd).abs() < tol)).long()
    return nu


def occupied(p, h):
    return torch.unique(torch.floor(p / h).long(), dim=0).shape[0]


def tv_cells(pa, wa, pb, wb, R, rng, shifts=4):
    """Total variation between two weighted point measures binned on cells of edge R (mean over random shifts)."""
    out = []
    for _ in range(shifts):
        off = torch.from_numpy(rng.random(3) * R).float()
        ka = torch.floor((pa + off) / R).long()
        kb = torch.floor((pb + off) / R).long()
        keys, inv = torch.unique(torch.cat([ka, kb]), dim=0, return_inverse=True)
        ma = torch.zeros(len(keys)).index_add_(0, inv[:len(pa)], wa / wa.sum())
        mb = torch.zeros(len(keys)).index_add_(0, inv[len(pa):], wb / wb.sum())
        out.append(0.5 * (ma - mb).abs().sum().item())
    return float(np.mean(out))


def nearest_other_view(p, view, chunk=1024):
    d = torch.full((p.shape[0],), float("inf"))
    j = torch.zeros(p.shape[0], dtype=torch.long)
    for s in range(0, p.shape[0], chunk):
        D = torch.cdist(p[s:s + chunk], p)
        D[view[s:s + chunk, None] == view[None, :]] = float("inf")
        d[s:s + chunk], j[s:s + chunk] = D.min(1)
    return d, j


def check_scene(sid, frames_root, rng, n_mesh=300000):
    g = scene_geometry(os.path.join(frames_root, sid))
    p, view = g["p"], g["view"]
    n = p.shape[0]
    v, f = read_ply(f"data/scannetv2/scans/{sid}/{sid}_vh_clean_2.ply")
    ms, area = sample_mesh(v, f, n_mesh, rng)
    nu_m = visible_count(ms, g)
    obs = nu_m > 0
    A_obs = area * obs.float().mean().item()
    mo, nu_mo = ms[obs], nu_m[obs].float()
    nu_t = visible_count(p, g).float()
    # sanity: tokens lie on the mesh (validates poses, intrinsic and the frame of the mesh)
    tok_to_mesh = torch.cat([torch.cdist(p[s:s + 512], mo[::10]).min(1).values for s in range(0, n, 512)])
    out = dict(scene=sid, n_tokens=n, area_obs=A_obs, tok_mesh_med=tok_to_mesh.median().item(),
               tok_mesh_p90=tok_to_mesh.quantile(0.9).item(), nu_area_mean=nu_mo.mean().item(),
               frac_tok_nu0=(nu_t == 0).float().mean().item())
    # C1: monotonicity of G(h) and bisection accuracy
    hs = torch.arange(0.02, 1.0, 0.002)
    Gs = torch.tensor([occupied(p, float(h)) for h in hs])
    inc = (Gs[1:] - Gs[:-1]).clamp_min(0)
    out["G_increase_steps"] = int((inc > 0).sum())
    out["G_max_rel_increase"] = float((inc / Gs[:-1].clamp_min(1)).max())
    out["adaptive"] = {}
    for K in BUDGETS:
        for c in CS:
            t0 = time.perf_counter()
            h, G = em.adaptive_voxel_size(p, c * K)
            dt = time.perf_counter() - t0
            out["adaptive"][f"{c}@{K}"] = dict(h=h, G=G, ratio=G / (c * K), K_over_G=K / G, ms_cpu=1000 * dt)
    # C3 / C4: cross-view scatter and split rate
    d_nn, j_nn = nearest_other_view(p, view)
    co = (nu_t >= 2) & torch.isfinite(d_nn)
    dco, delta = d_nn[co], (p[j_nn[co]] - p[co])
    out["scatter_q"] = {q: dco.quantile(q).item() for q in (0.25, 0.5, 0.75, 0.9)}
    # C2, C4, C5, C6 for fixed edges and for the adaptive edges at K=2012
    K = 2012
    r_K = math.sqrt(A_obs / K)
    out["r_K"] = r_K
    w_area = torch.ones(mo.shape[0])
    rows = {}
    cand = [("unweighted", None)] + [(f"fixed {h}", h) for h in FIXED] + \
           [(f"adaptive c={c}", out["adaptive"][f"{c}@{K}"]["h"]) for c in CS]
    for name, h in cand:
        if h is None:
            w = torch.ones(n)
            G = n
        else:
            w = em.voxel_density_weights(p, h)
            vid = torch.floor(p / h).long()
            _, inv = torch.unique(vid, dim=0, return_inverse=True)
            G = int(inv.max()) + 1
            per_voxel = torch.zeros(G).index_add_(0, inv, w)
            lemma1_err = float((per_voxel / (n / G) - 1).abs().max())
        row = dict(h=h, G=G, K_over_G=K / G)
        if h is not None:
            row["lemma1_max_rel_err"] = lemma1_err
            a = torch.floor(p[co] / h).long()
            b = torch.floor(p[j_nn[co]] / h).long()
            row["split_rate"] = float((a != b).any(1).float().mean())
            row["split_bound"] = float(torch.clamp(delta.abs().sum(1) / h, max=1).mean())
        row["bias"] = float((w * nu_t).sum() / w.sum()) / out["nu_area_mean"]
        row["tv_rK"] = tv_cells(p, w, mo, w_area, r_K, rng)
        row["tv_50cm"] = tv_cells(p, w, mo, w_area, 0.5, rng)
        rows[name] = row
    out["rows"] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/avox_check.json")
    ap.add_argument("--max_scenes", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(8)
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
        t0 = time.time()
        r = check_scene(sid, root, rng)
        res.append(r)
        print(f"[{i + 1}/{len(jobs)}] {sid} n={r['n_tokens']} A_obs={r['area_obs']:.1f} m2 r_K={r['r_K']:.3f} "
              f"tok->mesh med {100 * r['tok_mesh_med']:.1f} cm ({time.time() - t0:.0f}s)", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
