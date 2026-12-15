"""
[HM3D] Build the OpenEQA HM3D episodes for our pipeline (run with .venv-habitat/bin/python):
  mirror RGB frames (data/openeqa/hm3d_mirror/frames/<episode>/NNNNN-rgb.png, 1920x1080, hfov 90)
  + HM3D val scene (data/habitat_data/scene_datasets/hm3d/val/<NNNNN-sceneid>/<sceneid>.basis.glb)
  -> camera poses of every frame by registration to the mesh (scripts/hm3d_pose_recovery.py), validated by NCC
  -> the 12 views CoVeR's sampling picks (frames[round(i*(n-1)/12)], i = 0..11, scripts/image_sampling.py) rendered as
     square 1080x1080 hfov-90 RGB + depth at the recovered poses (HM3D convention of CoVeR's released OpenEQA code)
  -> data/openeqa/uniform12/<episode>/{color,depth,pose}/<frame>.{png,png,txt}, intrinsic_depth.txt, .done
     results/hm3d_poses/<episode>.json (per-frame pose, inliers, NCC, method, pitch/roll, camera height above floor)
A sampled frame whose NCC is below --ncc_min is still written but listed in .done["failed"] for review.
  python scripts/hm3d_build_episodes.py [--episodes 000-hm3d-BFRyYbPCCPE,...] [--ncc_min 0.85]      (resumable)
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
os.chdir(ROOT)
import hm3d_render_lib as R  # noqa: E402
import hm3d_pose_recovery as P  # noqa: E402

MIRROR = "data/openeqa/hm3d_mirror/frames"
HM3D = "data/habitat_data/scene_datasets/hm3d/val"
OUT = "data/openeqa/uniform12"
SQ = 1080


def sample_indices(n, k=12):
    return list(range(n)) if n <= k else [round(i * (n - 1) / k) for i in range(k)]


def scene_glb(episode):
    sid = episode.split("-")[-1]
    hits = glob.glob(os.path.join(HM3D, f"*-{sid}", f"{sid}.basis.glb"))
    return hits[0] if hits else None


def floor_height(sim, T_cv):
    """camera height above the navmesh directly below it (a level camera in OpenEQA has a constant sensor height)"""
    p = T_cv[:3, 3]
    q = np.asarray(sim.pathfinder.snap_point(p))
    return float(p[1] - q[1]) if np.all(np.isfinite(q)) else None


def build(episode, ncc_min, log):
    out_dir = os.path.join(OUT, episode)
    if os.path.exists(os.path.join(out_dir, ".done")):
        return json.load(open(os.path.join(out_dir, ".done")))
    glb = scene_glb(episode)
    if glb is None:
        log(f"{episode}: scene not found in HM3D val")
        return None
    files = sorted(glob.glob(os.path.join(MIRROR, episode, "*-rgb.png")), key=lambda p: int(os.path.basename(p).split("-")[0]))
    frames = [np.asarray(Image.open(f).convert("RGB")) for f in files]
    assert all(f.shape == (P.H, P.W, 3) for f in frames), "unexpected mirror frame size"
    t0 = time.time()
    sim = R.make_sim(glb, P.W, P.H, P.HFOV, 0.0)
    res = P.recover_episode(sim, frames, ncc_min=ncc_min, log=log)
    for r in res:
        r["cam_height"] = floor_height(sim, np.array(r["T_cv"])) if r["T_cv"] else None
    sim.close()
    sel = sample_indices(len(files))
    sim = R.make_sim(glb, SQ, SQ, P.HFOV, 0.0)
    failed = []
    for i in sel:
        r = res[i]
        if r["T_cv"] is None or r["ncc"] < ncc_min:
            failed.append(dict(frame=i, ncc=r["ncc"], how=r["how"]))
            if r["T_cv"] is None:
                continue
        T = np.array(r["T_cv"])
        P.set_camera(sim, T)
        rgb, depth = R.render(sim)
        R.write_view(out_dir, f"{i:06d}", rgb, depth, T)
    R.write_intrinsic(out_dir, SQ, SQ, P.HFOV)
    sim.close()
    hs = [r["cam_height"] for r in res if r["cam_height"] is not None]
    meta = dict(episode=episode, scene=glb, n_frames=len(files), frames=sel, failed=failed,
                ncc_sel=[res[i]["ncc"] for i in sel], ncc_all_min=float(min(r["ncc"] for r in res)),
                ncc_all_median=float(np.median([r["ncc"] for r in res])),
                how={h: sum(r["how"] == h for r in res) for h in ("track", "action", "global", "back", "back-action", "failed")},
                cam_height_median=float(np.median(hs)) if hs else None, cam_height_iqr=float(np.subtract(*np.percentile(hs, [75, 25]))) if hs else None,
                max_abs_pitch_roll=float(max(max(abs(x) for x in r["pitch_roll"]) for r in res if r["pitch_roll"])),
                seconds=time.time() - t0)
    os.makedirs("results/hm3d_poses", exist_ok=True)
    json.dump(dict(meta=meta, frames=res), open(f"results/hm3d_poses/{episode}.json", "w"))
    if failed:
        meta["note"] = "sampled frames below the NCC threshold are listed in 'failed'"
    with open(os.path.join(out_dir, ".done"), "w") as f:
        json.dump(meta, f)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="")
    ap.add_argument("--ncc_min", type=float, default=0.85)
    a = ap.parse_args()
    eps = [e for e in a.episodes.split(",") if e] or sorted(os.listdir(MIRROR))
    for k, e in enumerate(eps):
        m = build(e, a.ncc_min, log=lambda s: print(s, flush=True))
        if m:
            print(f"[{k + 1}/{len(eps)}] {e}: {m['n_frames']} frames, sampled NCC min {min(m['ncc_sel']):.3f}, all-frame NCC "
                  f"median {m['ncc_all_median']:.3f} min {m['ncc_all_min']:.3f}, {m['how']}, cam height {m['cam_height_median']} "
                  f"(IQR {m['cam_height_iqr']}), |pitch/roll| <= {m['max_abs_pitch_roll']:.2f} deg, failed {len(m['failed'])}, "
                  f"{m['seconds']:.0f} s", flush=True)
    print("BUILD DONE", flush=True)


if __name__ == "__main__":
    main()
