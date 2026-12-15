"""
[HM3D] Camera-convention check for the rendered episodes (run with .venv-habitat/bin/python; public habitat test scenes,
no HM3D data needed). For pairs of nearby views (B = A moved 0.4 m forward and turned 20 degrees), every depth pixel
of A is back-projected and projected into B; under the right conventions its predicted depth matches B's rendered
depth (up to occlusions and pixel quantization). Hypotheses:
  H1  planar z-depth, T_cv = T_gl @ diag(1,-1,-1,1), square pixels fx = fy = (W/2)/tan(hfov/2), c = (W/2, H/2)
  H1h as H1 with the principal point at (W/2 - 0.5, H/2 - 0.5) (pixel-centre convention)
  H2  no axis conversion (habitat's OpenGL camera-to-world used as if OpenCV)
  H3  depth read as Euclidean ray length instead of planar z
  H4  1920x1080 frames (the official OpenEQA extraction): H1 vs the official intrinsic file's fy (vfov = hfov * H/W)
Metric per view pair: median |z_pred - z_B| / z_B over A's pixels that land inside B with depth, and the fraction
below 1%. Also writes a 12-view test episode (apartment_1) in the layout of data/openeqa/uniform12 for the loader check
(scripts/hm3d_check_loader.py). -> results/hm3d_conventions.json
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
os.chdir(ROOT)
import hm3d_render_lib as R  # noqa: E402

SCENES = "data/habitat_data/scene_datasets/habitat-test-scenes"
rng = np.random.default_rng(0)


def backproject(D, K, T, euclid=False, step=3):
    H, W = D.shape
    v, u = np.mgrid[0:H:step, 0:W:step]
    d = D[v, u]
    ok = d > 0
    u, v, d = u[ok], v[ok], d[ok]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(d)], 1)
    if euclid:
        d = d / np.linalg.norm(rays, axis=1)
    Xc = rays * d[:, None]
    return (T[:3, :3] @ Xc.T).T + T[:3, 3]


def agreement(XA, DB, K, TB):
    Xc = (np.linalg.inv(TB)[:3, :3] @ XA.T).T + np.linalg.inv(TB)[:3, 3]
    z = Xc[:, 2]
    front = z > 1e-3
    u = np.round(K[0, 0] * Xc[front, 0] / z[front] + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Xc[front, 1] / z[front] + K[1, 2]).astype(int)
    H, W = DB.shape
    ins = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    zb = DB[v[ins], u[ins]]
    zp = z[front][ins]
    ok = zb > 0
    if ok.sum() < 100:
        return None
    rel = np.abs(zp[ok] - zb[ok]) / zb[ok]
    return dict(median_rel=float(np.median(rel)), frac_lt_1pct=float((rel < 0.01).mean()), n=int(ok.sum()))


def nav_points(sim, k):
    pf = sim.pathfinder
    if not pf.is_loaded:
        ns = R.habitat_sim.NavMeshSettings()
        ns.set_defaults()
        sim.recompute_navmesh(pf, ns)
    pts = []
    while len(pts) < k:
        p = np.asarray(pf.get_random_navigable_point())
        if np.all(np.isfinite(p)):
            pts.append(p)
    return pts


def pair_test(sim, W, H, hfov, n_pairs=8, extra_K=None):
    out = {"H1": [], "H1h": [], "H2": [], "H3": []}
    if extra_K is not None:
        out["H4_official_fy"] = []
    K = R.intrinsic(W, H, hfov)
    Kh = K.copy()
    Kh[0, 2] -= 0.5
    Kh[1, 2] -= 0.5
    for p in nav_points(sim, n_pairs):
        yaw = rng.uniform(0, 2 * math.pi)
        R.set_agent(sim, p, R.yaw_quat(yaw))
        _, DA = R.render(sim)
        TA_gl = R.cam_to_world_gl(sim)
        fwd = -TA_gl[:3, 2]                                    # habitat camera looks along -z
        fwd[1] = 0
        fwd /= max(np.linalg.norm(fwd), 1e-9)
        R.set_agent(sim, p + 0.4 * fwd, R.yaw_quat(yaw + math.radians(20)))
        _, DB = R.render(sim)
        TB_gl = R.cam_to_world_gl(sim)
        TA, TB = TA_gl @ R.GL_TO_CV, TB_gl @ R.GL_TO_CV
        cases = {"H1": (K, TA, TB, False), "H1h": (Kh, TA, TB, False), "H2": (K, TA_gl, TB_gl, False), "H3": (K, TA, TB, True)}
        if extra_K is not None:
            cases["H4_official_fy"] = (extra_K, TA, TB, False)
        for name, (KK, A, Bm, eu) in cases.items():
            r = agreement(backproject(DA, KK, A, euclid=eu), DB, KK, Bm)
            if r is not None:
                out[name].append(r)
    return {k: dict(pairs=len(v), median_rel=float(np.median([x["median_rel"] for x in v])) if v else None,
                    frac_lt_1pct=float(np.median([x["frac_lt_1pct"] for x in v])) if v else None) for k, v in out.items()}


res = {}
for scene in ("apartment_1", "van-gogh-room", "skokloster-castle"):
    glb = os.path.join(SCENES, scene + ".glb")
    sim = R.make_sim(glb, 1080, 1080, 90.0, 1.5)
    res[f"{scene}_1080x1080"] = pair_test(sim, 1080, 1080, 90.0)
    _, D = R.render(sim)
    res[f"{scene}_depth_stats"] = dict(zero_frac=float((D <= 0).mean()), max=float(D.max()), dtype=str(D.dtype))
    sim.close()
    # the official OpenEQA extraction: 1920x1080, hfov 90; its intrinsic file uses vfov = hfov * H / W
    W, H = 1920, 1080
    hf = math.radians(90.0)
    vf = hf * H / W
    K_off = np.array([[W / math.tan(hf / 2) / 2, 0, W / 2], [0, H / math.tan(vf / 2) / 2, H / 2], [0, 0, 1.0]])
    sim = R.make_sim(glb, W, H, 90.0, 1.5)
    res[f"{scene}_1920x1080"] = pair_test(sim, W, H, 90.0, extra_K=K_off)
    res[f"{scene}_1920x1080"]["official_fy_vs_square"] = [float(K_off[1, 1]), float(R.intrinsic(W, H, 90.0)[1, 1])]
    sim.close()
    print(scene, json.dumps({k: v for k, v in res.items() if k.startswith(scene)}), flush=True)

# a 12-view test episode in the loader's layout (apartment_1, square 1080, hfov 90): 12 navigable points, varied yaw
out = "data/openeqa/hm3d_test/000-test-apartment_1"
sim = R.make_sim(os.path.join(SCENES, "apartment_1.glb"), 1080, 1080, 90.0, 1.5)
pts = nav_points(sim, 12)
for i, p in enumerate(pts):
    R.set_agent(sim, p, R.yaw_quat(i * 2 * math.pi / 12))
    rgb, D = R.render(sim)
    R.write_view(out, f"{i:06d}", rgb, D, R.cam_to_world_cv(sim))
R.write_intrinsic(out, 1080, 1080, 90.0)
sim.close()
res["test_episode"] = out
json.dump(res, open("results/hm3d_conventions.json", "w"), indent=1)
print("\nper hypothesis (median over scenes and pairs of: median relative depth error / fraction below 1%):")
for hyp in ("H1", "H1h", "H2", "H3", "H4_official_fy"):
    rows = [v[hyp] for k, v in res.items() if isinstance(v, dict) and hyp in v and v[hyp]["pairs"]]
    if rows:
        print(f"  {hyp:16s} median_rel {np.median([r['median_rel'] for r in rows]):.5f}  frac<1% {np.median([r['frac_lt_1pct'] for r in rows]):.3f}  ({len(rows)} scene settings)")
print("wrote", out)
