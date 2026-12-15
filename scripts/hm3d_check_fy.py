"""
[HM3D] Vertical focal length check (run with .venv-habitat/bin/python). Pairs that only translate horizontally and
yaw cannot detect an error in fy (it cancels), so here view B is raised by 0.3 m and turned 10 degrees. Compares the
square-pixel intrinsic (fy = fx) with the official OpenEQA intrinsic file's fy (vfov = hfov * H / W), at 1920x1080
and 1080x1080. -> results/hm3d_fy_check.json
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(os.path.dirname(HERE))
import hm3d_render_lib as R  # noqa: E402

SCENES = "data/habitat_data/scene_datasets/habitat-test-scenes"
rng = np.random.default_rng(1)


def backproject(D, K, T, step=3):
    H, W = D.shape
    v, u = np.mgrid[0:H:step, 0:W:step]
    d = D[v, u]
    ok = d > 0
    u, v, d = u[ok], v[ok], d[ok]
    Xc = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], 1)
    return (T[:3, :3] @ Xc.T).T + T[:3, 3]


def agreement(XA, DB, K, TB):
    Ti = np.linalg.inv(TB)
    Xc = (Ti[:3, :3] @ XA.T).T + Ti[:3, 3]
    z = Xc[:, 2]
    f = z > 1e-3
    u = np.round(K[0, 0] * Xc[f, 0] / z[f] + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Xc[f, 1] / z[f] + K[1, 2]).astype(int)
    H, W = DB.shape
    ins = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    zb, zp = DB[v[ins], u[ins]], z[f][ins]
    ok = zb > 0
    rel = np.abs(zp[ok] - zb[ok]) / zb[ok]
    return float(np.median(rel)), float((rel < 0.01).mean())


res = {}
for scene in ("apartment_1", "van-gogh-room", "skokloster-castle"):
    for W, H in ((1920, 1080), (1080, 1080)):
        sim = R.make_sim(os.path.join(SCENES, scene + ".glb"), W, H, 90.0, 1.5)
        hf = math.radians(90.0)
        K_sq = R.intrinsic(W, H, 90.0)
        K_off = K_sq.copy()
        K_off[1, 1] = H / math.tan(hf * H / W / 2) / 2
        pf = sim.pathfinder
        if not pf.is_loaded:
            ns = R.habitat_sim.NavMeshSettings()
            ns.set_defaults()
            sim.recompute_navmesh(pf, ns)
        out = {"square": [], "official": []}
        for _ in range(8):
            p = np.asarray(pf.get_random_navigable_point())
            yaw = rng.uniform(0, 2 * math.pi)
            R.set_agent(sim, p, R.yaw_quat(yaw))
            _, DA = R.render(sim)
            TA = R.cam_to_world_cv(sim)
            R.set_agent(sim, p + np.array([0.0, 0.3, 0.0]), R.yaw_quat(yaw + math.radians(10)))
            _, DB = R.render(sim)
            TB = R.cam_to_world_cv(sim)
            for name, K in (("square", K_sq), ("official", K_off)):
                out[name].append(agreement(backproject(DA, K, TA), DB, K, TB))
        res[f"{scene}_{W}x{H}"] = {k: dict(median_rel=float(np.median([a for a, _ in v])), frac_lt_1pct=float(np.median([b for _, b in v])),
                                         fy=float((K_sq if k == "square" else K_off)[1, 1])) for k, v in out.items()}
        sim.close()
        print(scene, W, H, json.dumps(res[f"{scene}_{W}x{H}"]), flush=True)
json.dump(res, open("results/hm3d_fy_check.json", "w"), indent=1)
