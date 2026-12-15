"""
[HM3D] Recover the camera poses of OpenEQA HM3D episode frames (RGB only, from the mirror) by registering them to the
HM3D scene mesh, then render RGB + depth at those poses (run with .venv-habitat/bin/python).

Why: the official agent-state files (camera poses) expired; the RGB frames survive (1920x1080, hfov 90, square pixels,
level camera: scripts/hm3d_check_fy.py). Every frame is registered *absolutely* to the mesh, so errors do not accumulate.

Per episode (frames in order):
  1. global localization of the first frame: reference renders on a navmesh grid (spacing 0.75 m, 12 headings, camera
     at 1.5 m) -> shortlist by thumbnail correlation (64x36, zero-mean) -> SIFT matches to the shortlisted render,
     lifted to 3D with its rendered depth -> PnP-RANSAC -> best by inlier count;
  2. tracking: frame t+1 is registered against a render at frame t's recovered pose (small baseline), the same way;
  3. refinement: re-render at the estimate and register again (2 rounds);
  4. validation: NCC between the mirror frame and the render at the recovered pose (grayscale, 480x270); a frame below
     the threshold falls back to an action search from the last good pose (OpenEQA's discrete moves: 0.25 m, 15 deg),
     then to global localization; pitch/roll are reported (OpenEQA cameras are level).
Outputs a pose file per episode; render_episode() then writes the 12 sampled views (CoVeR's 12-of-n rule) as square
1080x1080 hfov-90 RGB + depth in the layout of data/openeqa/uniform12 (scripts/hm3d_render_lib.py).

  python scripts/hm3d_pose_recovery.py --selftest           # synthetic episode with known poses (test scene)
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import hm3d_render_lib as R  # noqa: E402
import quaternion  # noqa: E402

W, H, HFOV = 1920, 1080, 90.0
SCALE = 0.5                                     # SIFT / PnP at half resolution
K_FULL = R.intrinsic(W, H, HFOV)
K_HALF = K_FULL * SCALE
K_HALF[2, 2] = 1.0
SIFT = cv2.SIFT_create(nfeatures=5000)
BF = cv2.BFMatcher(cv2.NORM_L2)


# ---------------------------------------------------------------- poses
def set_camera(sim, T_cv):
    """place the (zero-height) camera at the OpenCV camera-to-world pose T_cv"""
    T_gl = T_cv @ R.GL_TO_CV
    R.set_agent(sim, T_gl[:3, 3], quaternion.from_rotation_matrix(T_gl[:3, :3]))


def pose_from_pnp(rvec, tvec):
    Rw2c, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3] = Rw2c.T
    T[:3, 3] = (-Rw2c.T @ tvec).ravel()
    return T


def level_angles(T_cv):
    """pitch and roll (degrees) of a camera whose 'up' should be world +y (habitat): angle of the camera's down axis
    (OpenCV +y) from world -y, decomposed"""
    down = T_cv[:3, 1]
    fwd = T_cv[:3, 2]
    pitch = math.degrees(math.asin(np.clip(fwd[1], -1, 1)))
    right = T_cv[:3, 0]
    roll = math.degrees(math.asin(np.clip(right[1], -1, 1)))
    return pitch, roll


def pose_error(Ta, Tb):
    dt = float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]))
    c = (np.trace(Ta[:3, :3].T @ Tb[:3, :3]) - 1) / 2
    return dt, math.degrees(math.acos(np.clip(c, -1, 1)))


# ---------------------------------------------------------------- images
def gray_half(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, (int(W * SCALE), int(H * SCALE)), interpolation=cv2.INTER_AREA)


def thumb(rgb):
    t = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t -= t.mean()
    return t / (np.linalg.norm(t) + 1e-6)


def ncc(a_rgb, b_rgb):
    a = cv2.resize(cv2.cvtColor(a_rgb, cv2.COLOR_RGB2GRAY), (480, 270), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    b = cv2.resize(cv2.cvtColor(b_rgb, cv2.COLOR_RGB2GRAY), (480, 270), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    a -= a.mean()
    b -= b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))


def features(rgb):
    return SIFT.detectAndCompute(gray_half(rgb), None)


# ---------------------------------------------------------------- registration
def register(q_feat, ref_rgb, ref_depth, T_ref):
    """PnP pose of the query from SIFT matches to a render (ref_rgb, ref_depth) taken at T_ref. Returns (T, inliers)."""
    kq, dq = q_feat
    kr, dr = features(ref_rgb)
    if dq is None or dr is None or len(kq) < 8 or len(kr) < 8:
        return None, 0
    m = [a for a, b in (x for x in BF.knnMatch(dq, dr, k=2) if len(x) == 2) if a.distance < 0.8 * b.distance]
    if len(m) < 12:
        return None, 0
    pq = np.array([kq[x.queryIdx].pt for x in m], np.float64)
    pr = np.array([kr[x.trainIdx].pt for x in m], np.float64)
    ur = np.clip(np.round(pr[:, 0] / SCALE).astype(int), 0, W - 1)
    vr = np.clip(np.round(pr[:, 1] / SCALE).astype(int), 0, H - 1)
    d = ref_depth[vr, ur]
    ok = d > 0
    if ok.sum() < 12:
        return None, 0
    Xc = np.stack([(pr[ok, 0] - K_HALF[0, 2]) / K_HALF[0, 0] * d[ok], (pr[ok, 1] - K_HALF[1, 2]) / K_HALF[1, 1] * d[ok], d[ok]], 1)
    Xw = Xc @ T_ref[:3, :3].T + T_ref[:3, 3]
    okp = False
    for flag in (cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_EPNP):     # SQPnP can assert on degenerate (near-collinear) sets
        try:
            okp, rvec, tvec, inl = cv2.solvePnPRansac(Xw, pq[ok], K_HALF, None, iterationsCount=3000, reprojectionError=2.0,
                                                      confidence=0.999, flags=flag)
            break
        except cv2.error:
            continue
    if not okp or inl is None or len(inl) < 12:
        return None, 0
    try:
        rvec, tvec = cv2.solvePnPRefineLM(Xw[inl[:, 0]], pq[ok][inl[:, 0]], K_HALF, None, rvec, tvec)
    except cv2.error:
        pass
    return pose_from_pnp(rvec, tvec), int(len(inl))


def refine(sim, q_rgb, q_feat, T0, rounds=2):
    T, inl = T0, 0
    for _ in range(rounds):
        set_camera(sim, T)
        rgb, depth = R.render(sim)
        Tn, n = register(q_feat, rgb, depth, T)
        if Tn is None:
            break
        T, inl = Tn, n
    set_camera(sim, T)
    rgb, _ = R.render(sim)
    return T, inl, ncc(q_rgb, rgb)


class GlobalIndex:
    """reference renders on a navmesh grid: thumbnails + poses (renders are recomputed for verification)"""

    def __init__(self, sim, spacing=0.75, headings=12, cam_h=1.5, seed=0):
        pf = sim.pathfinder
        if not pf.is_loaded:
            ns = R.habitat_sim.NavMeshSettings()
            ns.set_defaults()
            sim.recompute_navmesh(pf, ns)
        rng = np.random.default_rng(seed)
        pts = np.array([np.asarray(pf.get_random_navigable_point()) for _ in range(20000)])
        pts = pts[np.all(np.isfinite(pts), 1)]
        keep = []
        for p in pts[rng.permutation(len(pts))]:     # Poisson-disk thinning
            if all(np.linalg.norm(p - q) >= spacing for q in keep):
                keep.append(p)
        self.poses, self.thumbs = [], []
        for p in keep:
            for k in range(headings):
                yaw = 2 * math.pi * k / headings
                T_gl = np.eye(4)
                T_gl[:3, :3] = quaternion.as_rotation_matrix(R.yaw_quat(yaw))
                T_gl[:3, 3] = p + np.array([0.0, cam_h, 0.0])
                T_cv = T_gl @ R.GL_TO_CV
                set_camera(sim, T_cv)
                rgb, _ = R.render(sim)
                self.poses.append(T_cv)
                self.thumbs.append(thumb(rgb))
        self.thumbs = np.stack(self.thumbs)
        self.n_points = len(keep)

    def localize(self, sim, q_rgb, q_feat, topk=30):
        sims = self.thumbs @ thumb(q_rgb)
        best = (None, 0, -1.0)
        for i in np.argsort(-sims)[:topk]:
            set_camera(sim, self.poses[i])
            rgb, depth = R.render(sim)
            T, inl = register(q_feat, rgb, depth, self.poses[i])
            if T is not None and inl > best[1]:
                best = (T, inl, 0.0)
        if best[0] is None:
            return None, 0, -1.0
        return refine(sim, q_rgb, q_feat, best[0])


def action_search(sim, q_rgb, q_feat, T_prev):
    """fallback when tracking fails: OpenEQA trajectories move by discrete actions (0.25 m forward, 15-degree turns);
    try yaw changes {0, +-15, +-30} deg x forward steps {0, 0.25, 0.5} m from the last good pose (level camera, about
    world +y), keep the best NCC, then refine by registration"""
    best_T, best_s = None, -2.0
    up = np.array([0.0, 1.0, 0.0])
    for dyaw in (0, 15, -15, 30, -30):
        Rz = quaternion.as_rotation_matrix(quaternion.from_rotation_vector(up * math.radians(dyaw)))
        for step in (0.0, 0.25, 0.5):
            T = T_prev.copy()
            T[:3, :3] = Rz @ T_prev[:3, :3]
            fwd = T[:3, 2].copy()
            fwd[1] = 0.0
            fwd /= max(np.linalg.norm(fwd), 1e-9)
            T[:3, 3] = T_prev[:3, 3] + step * fwd
            set_camera(sim, T)
            sc = ncc(q_rgb, R.render(sim)[0])
            if sc > best_s:
                best_T, best_s = T, sc
    Tr, inl, sr = refine(sim, q_rgb, q_feat, best_T)
    return (Tr, inl, sr) if sr >= best_s else (best_T, 0, best_s)


def recover_episode(sim, frames, ncc_min=0.85, log=print):
    """frames: list of RGB arrays (W x H) in temporal order. Returns per-frame dicts (T_cv, inliers, ncc, how)."""
    gi = None
    out, T_prev = [], None
    t0 = time.time()
    for t, rgb in enumerate(frames):
        f = features(rgb)
        T, inl, sc, how = None, 0, -1.0, "track"
        if T_prev is not None:
            T, inl, sc = refine(sim, rgb, f, T_prev)
        if T_prev is not None and (T is None or sc < ncc_min):
            Ta, ia, sa = action_search(sim, rgb, f, T_prev)
            if Ta is not None and sa > sc:
                T, inl, sc, how = Ta, ia, sa, "action"
        if T is None or sc < ncc_min:
            if gi is None:
                gi = GlobalIndex(sim)
                log(f"  global index: {gi.n_points} navmesh points x 12 headings ({time.time() - t0:.0f} s)")
            Tg, ig, sg = gi.localize(sim, rgb, f)
            if Tg is not None and sg > sc:
                T, inl, sc, how = Tg, ig, sg, "global"
        if T is None or sc < ncc_min:
            how = "failed" if T is None else how
        out.append(dict(T_cv=None if T is None else T.tolist(), inliers=inl, ncc=sc, how=how,
                        pitch_roll=None if T is None else level_angles(T)))
        if T is not None and sc >= ncc_min:
            T_prev = T
    # backward pass: a frame without a good pose (e.g. a first frame that global localization missed) is tracked from
    # the next good frame, with the same registration and action search
    for t in range(len(frames) - 2, -1, -1):
        nxt = out[t + 1]
        if out[t]["ncc"] >= ncc_min or nxt["T_cv"] is None or nxt["ncc"] < ncc_min:
            continue
        rgb = frames[t]
        f = features(rgb)
        Tn = np.array(nxt["T_cv"])
        T, inl, sc = refine(sim, rgb, f, Tn)
        how = "back"
        if T is None or sc < ncc_min:
            Ta, ia, sa = action_search(sim, rgb, f, Tn)
            if Ta is not None and sa > (sc if T is not None else -2):
                T, inl, sc, how = Ta, ia, sa, "back-action"
        if T is not None and sc > out[t]["ncc"]:
            out[t] = dict(T_cv=T.tolist(), inliers=inl, ncc=sc, how=how, pitch_roll=level_angles(T))
    return out


# ---------------------------------------------------------------- self-test
def selftest(scene="apartment_1", n=60, cam_h=1.27, seed=5):
    """synthetic 'mirror' episode: a random walk with OpenEQA-like actions (0.25 m steps, 15-degree turns), camera at
    an unknown height cam_h, rendered at 1920x1080 hfov 90; recover and compare with the true poses"""
    glb = f"data/habitat_data/scene_datasets/habitat-test-scenes/{scene}.glb"
    sim = R.make_sim(glb, W, H, HFOV, 0.0)
    pf = sim.pathfinder
    rng = np.random.default_rng(seed)
    p = np.asarray(pf.get_random_navigable_point())
    yaw = rng.uniform(0, 2 * math.pi)
    frames, gts = [], []
    for t in range(n):
        T_gl = np.eye(4)
        T_gl[:3, :3] = quaternion.as_rotation_matrix(R.yaw_quat(yaw))
        T_gl[:3, 3] = p + np.array([0.0, cam_h, 0.0])
        T_cv = T_gl @ R.GL_TO_CV
        set_camera(sim, T_cv)
        rgb, _ = R.render(sim)
        frames.append(rgb)
        gts.append(T_cv)
        a = rng.choice(["f", "f", "l", "r"])
        if a == "f":
            fwd = np.array([-math.sin(yaw), 0.0, -math.cos(yaw)])
            q = np.asarray(pf.try_step(p, p + 0.25 * fwd))
            if np.linalg.norm(q - p) < 0.05:
                yaw += math.radians(15)
            p = q
        else:
            yaw += math.radians(15 if a == "l" else -15)
    res = recover_episode(sim, frames)
    errs = [pose_error(np.array(r["T_cv"]), g) if r["T_cv"] else (float("inf"), float("inf")) for r, g in zip(res, gts)]
    # sensitivity: NCC at the true pose vs perturbed by 5 cm / 1 degree
    set_camera(sim, gts[0])
    ncc_true = ncc(frames[0], R.render(sim)[0])
    Tp = gts[0].copy()
    Tp[:3, 3] += np.array([0.05, 0.0, 0.0])
    set_camera(sim, Tp)
    ncc_5cm = ncc(frames[0], R.render(sim)[0])
    sim.close()
    summary = dict(scene=scene, frames=n, cam_h=cam_h,
                   median_pos_err_m=float(np.median([e[0] for e in errs])), max_pos_err_m=float(max(e[0] for e in errs)),
                   median_rot_err_deg=float(np.median([e[1] for e in errs])), max_rot_err_deg=float(max(e[1] for e in errs)),
                   frac_pos_lt_2cm=float(np.mean([e[0] < 0.02 for e in errs])), median_ncc=float(np.median([r["ncc"] for r in res])),
                   min_ncc=float(min(r["ncc"] for r in res)), n_below_0_85=int(sum(r["ncc"] < 0.85 for r in res)),
                   how={h: sum(r["how"] == h for r in res) for h in ("track", "action", "global")},
                   ncc_true_pose=ncc_true, ncc_5cm_off=ncc_5cm,
                   max_abs_pitch_roll=float(max(max(abs(x) for x in r["pitch_roll"]) for r in res if r["pitch_roll"])))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.selftest:
        out = [selftest("apartment_1"), selftest("van-gogh-room", n=40, cam_h=1.42, seed=7)]
        json.dump(out, open("results/hm3d_pose_selftest.json", "w"), indent=1)
        print(json.dumps(out, indent=1))
