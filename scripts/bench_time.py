"""
[EMQ] controlled inference-time benchmark: EMQ (wem:pool=full:fill=1) vs CoVeR.

Times every stage separately with CUDA syncs, on the same scenes, questions and
budgets, reusing the exact functions of scripts/emq_lab.py (the harness that
produced the accuracy tables), so the timed code is the evaluated code.

Per scene (shared by all questions of the scene):
  vision      SigLIP + projector (both methods)
  geo_cover   CoVeR patch back-projection (patch_xyz)
  geo_emq     EMQ geometry: valid-pixel back-projection, padding mask, hole fill,
              joint embedding (PCA-64) and voxel coverage prior
  prefill     EMQ full-scene LLM prefill (KV cache of header + all 8,748 tokens)
  ttft_all    unpruned answer prefill (reference: no token reduction)
Per question:
  probe       EMQ question probe over the cached prefix (layer 20)
Per question and budget K:
  sel_*       selector (CoVeR voxel+FPS; EMQ relevance + weighted e-means + medoids)
  ttft_*      answer prefill + first token on the pruned sequence
  gen_*, ntok_*  natural greedy answer (time, generated tokens)

CoVeR and EMQ are measured alternately inside each repeat, so background GPU load
hits both the same way. Medians over repeats are stored.

  python scripts/bench_time.py --scenes 6 --qps 3 --out results/timing/bench_time.jsonl
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emq_lab as L  # noqa: E402  (sets cwd to the repo root)
import torch  # noqa: E402
from llava.model import emeans as em  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402

BUDGETS = [175, 437, 787, 1225, 2012, 3499, 4724]
DATA = {
    "scanqa": dict(json="data/ScanQA/ScanQA_v1.0_val.json", frames="data/scannetv2/ScanQA_uniform12",
                   res=["results/emq/s6_lowbud_scanqa.jsonl", "results/emq/s4_full_k1225_scanqa.jsonl",
                        "results/emq/s8_scanqa_hibud_scanqa.jsonl"]),
    "sqa": dict(json="data/SQA/SQA_test.json", frames="data/scannetv2/SQA_uniform12",
                res=["results/emq/s7_sqa_lowbud_sqa.jsonl", "results/emq/s8_sqa_hibud_sqa.jsonl"]),
}
COVER, EMQ = "cover", "wem:pool=full:fill=1"


def timed(fn, *a, **k):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn(*a, **k)
    torch.cuda.synchronize()
    return out, (time.perf_counter() - t) * 1000.0


def med(xs):
    return round(statistics.median(xs), 3)


def lab_args(T=10):
    argv, sys.argv = sys.argv, ["emq_lab"]
    try:
        a = L.parse()
    finally:
        sys.argv = argv
    a.T = T
    return a


def load_inputs(lab, scene_dir):
    ev = lab.ev
    cps = ev.list_first_n_frames(os.path.join(scene_dir, "color"))
    dps = ev.list_first_n_frames(os.path.join(scene_dir, "depth"))
    pps = ev.list_first_n_frames(os.path.join(scene_dir, "pose"))
    imgs = torch.stack([ev.load_image(p).to(dtype=torch.float16, device=lab.dev) for p in cps], 0)
    from PIL import Image
    depths = [ev.load_depth(d) for d in dps]
    poses = [ev.load_pose(p) for p in pps]
    intrinsic = ev.build_intrinsic(scene_dir, Image.open(cps[0]).size)
    return imgs, depths, poses, intrinsic


def vision(lab, imgs):
    vt = lab.model.get_model().get_vision_tower()(imgs)
    return vt, lab.model.get_model().mm_projector(vt)


def geo_emq(lab, imgs, depths, poses, intrinsic, vt):
    """EMQ's scene geometry + embedding + prior (fill=1, lam=1, rank=64, voxel=0.1)."""
    V, G, P, NT = len(depths), L.GRID, L.PATCH, L.NTOK
    Hc = G * P
    xyz = torch.zeros(V, NT, 3, device=lab.dev)
    frac = torch.zeros(V, NT, device=lab.dev)
    for b in range(V):
        world = lab.model.compute_projection(intrinsic, depths[b], poses[b])[:Hc, :Hc]
        ok = (depths[b][:Hc, :Hc] > 0).float()
        cnt = ok.reshape(G, P, G, P).sum((1, 3))
        s = (world * ok[..., None]).reshape(G, P, G, P, 3).sum((1, 3))
        xyz[b] = (s / cnt.clamp_min(1)[..., None]).reshape(NT, 3)
        frac[b] = (cnt / (P * P)).reshape(NT)
    pix = imgs[:, :, :Hc, :Hc].float().reshape(V, 3, G, P, G, P)
    is_pad = (pix.amax(dim=(1, 3, 5)) - pix.amin(dim=(1, 3, 5)) < 1e-6).reshape(V, NT)
    valid = (frac >= 0.5) & ~is_pad & torch.isfinite(xyz).all(-1)
    xyz_f, valid_f = L.fill_holes(xyz, valid, ~is_pad)
    vidx = torch.where(valid_f.reshape(-1))[0]
    p = xyz_f.reshape(-1, 3)[vidx]
    Z, _ = em.joint_embedding(vt.reshape(-1, vt.shape[-1])[vidx], p, lam=1.0, rank=64)
    wcov = em.voxel_density_weights(p, 0.1)
    return Z, wcov, vidx


def probe_scores(lab, cache, s, t1, gidx, off, V):
    att = lab.probe(cache, s, t1, [20], "all")
    vis_att = att[off:]
    keep = gidx >= 0
    sc_g = torch.zeros(V * L.NTOK, device=lab.dev)
    sc_g[gidx[keep]] = vis_att[keep]
    return sc_g


def emq_select(lab, sc, sp, score, K, sigma=0.5, eta=0.5, floor=0.1, gamma=1.0):
    """Exactly the wem branch of emq_lab.main for pool=full."""
    r = score.float()[sp["vidx"]]
    r = em.diffuse_3d(r, sp["p"], sigma, eta)
    r = r / r.mean().clamp_min(1e-12)
    w = sp["wcov"] * (floor + r).pow(gamma)
    mask, _, _, _ = L.quantize(lab, sc, K, w, emit="medoid", space=sp)
    return mask


def _fps_nosync(model, xyz, K, voxel_ratio=0.4):
    """CoVeR's voxel_fps_select with the same arithmetic and tie-breaking, but the FPS
    loop indexes with index_select / index_fill_ instead of a 0-d CUDA tensor, which
    forces a host-device sync on every step in the released code. Same output."""
    M = xyz.shape[0]
    if M <= K:
        return torch.arange(M, device=xyz.device)
    n_voxel = max(1, int(K * voxel_ratio))
    lo, hi = 0.02, 5.0
    for _ in range(16):
        mid = (lo + hi) / 2
        G = torch.unique(torch.floor(xyz / mid).long(), dim=0).shape[0]
        if G > n_voxel * 1.05:
            lo = mid
        elif G < n_voxel * 0.95:
            hi = mid
        else:
            break
    skel_idx, _, vox_cnt = model.voxel_skeletons(xyz, mid)
    G = skel_idx.shape[0]
    n_fps = K - G
    if n_fps <= 0:
        return skel_idx if G == K else skel_idx[vox_cnt.argsort(descending=True)[:K]]
    min_dist = torch.cdist(xyz[skel_idx], xyz, p=2).pow(2).min(dim=0).values
    min_dist[skel_idx] = -1.0
    out = torch.empty(n_fps, dtype=torch.long, device=xyz.device)
    for i in range(n_fps):
        far = min_dist.argmax().view(1)
        out[i:i + 1] = far
        d = ((xyz - xyz.index_select(0, far)) ** 2).sum(-1)
        torch.minimum(min_dist, d, out=min_dist)
        min_dist.index_fill_(0, far, -1.0)
    return torch.cat([skel_idx, out])


def cover_mask_nosync(lab, sc, K):
    allx = sc["xyz_cover"].reshape(-1, 3)
    ok = torch.isfinite(allx).all(-1) & (allx.abs().sum(-1) > 1e-6)
    vi = torch.where(ok)[0]
    sel = vi if vi.numel() <= K else vi[_fps_nosync(lab.model, allx[vi], K, 0.4)]
    m = torch.zeros(sc["V"] * L.NTOK, dtype=torch.bool, device=lab.dev)
    m[sel] = True
    return m.view(sc["V"], L.NTOK)


def ttft(lab, emb):
    out = lab.model.model(inputs_embeds=emb[None], past_key_values=DynamicCache(), use_cache=True)
    return int(lab.model.lm_head(out[0][:, -1]).argmax())


def pick_questions(ds, n_scenes, qps):
    """Questions from the accuracy runs (same subset), n_scenes evenly spaced scenes."""
    recs, seen = {}, []
    for f in DATA[ds]["res"]:
        for line in open(f):
            r = json.loads(line)
            if r["question_id"] not in recs:
                recs[r["question_id"]] = dict(question_id=r["question_id"], scene_id=r["scene_id"],
                                              question=r["question"], ref={})
                if r["scene_id"] not in seen:
                    seen.append(r["scene_id"])
            for K in BUDGETS:
                for v in (COVER, EMQ):
                    if f"{v}@{K}" in r["res"]:
                        recs[r["question_id"]]["ref"][f"{v}@{K}"] = r["res"][f"{v}@{K}"]["answer"]
    step = len(seen) / n_scenes
    scenes = [seen[int(i * step)] for i in range(n_scenes)]
    out = []
    for s in scenes:
        out.append((s, [q for q in recs.values() if q["scene_id"] == s][:qps]))
    return out


@torch.inference_mode()
def run_scene(lab, ds, scene_id, qs, args, fo, record=True):
    scene_dir = os.path.join(DATA[ds]["frames"], scene_id)
    imgs, depths, poses, intrinsic = load_inputs(lab, scene_dir)
    sc = lab.load_scene(scene_dir)          # untimed: builds the harness's scene dict
    sp = lab.space(sc, 1, 1.0, 0.1)         # EMQ space (fill=1), as in the accuracy runs
    V = sc["V"]
    R = args.reps_scene

    t_vis, t_gc, t_ge, t_pre, t_all = [], [], [], [], []
    t0, t1_first = lab.prompt_parts(qs[0]["question"], V)
    vis_full, gidx = lab.visual_blocks(sc, torch.ones(V, L.NTOK, dtype=torch.bool, device=lab.dev))
    pre = torch.cat([t0, vis_full], 0)
    cache = None
    for _ in range(R):
        (vt, _), dt = timed(vision, lab, imgs); t_vis.append(dt)
        _, dt = timed(lab.model.patch_xyz, intrinsic, L.PATCH, depths, poses); t_gc.append(dt)
        _, dt = timed(geo_emq, lab, imgs, depths, poses, intrinsic, vt); t_ge.append(dt)
        del cache
        torch.cuda.empty_cache()
        cache, dt = timed(lab.prefill, pre); t_pre.append(dt)
        _, dt = timed(ttft, lab, torch.cat([t0, vis_full, t1_first], 0)); t_all.append(dt)
    s, off = pre.shape[0], t0.shape[0]
    n_valid = int(sp["vidx"].numel())
    if record:
        fo.write(json.dumps(dict(kind="scene", dataset=ds, scene_id=scene_id, n_valid=n_valid,
                                 vision=med(t_vis), geo_cover=med(t_gc), geo_emq=med(t_ge),
                                 prefill=med(t_pre), ttft_all=med(t_all))) + "\n")
        fo.flush()
    print(f"[{ds} {scene_id}] n={n_valid} vis {med(t_vis):.0f} geoC {med(t_gc):.1f} geoE {med(t_ge):.1f} "
          f"prefill {med(t_pre):.0f} ttft_all {med(t_all):.0f} ms", flush=True)

    for q in qs:
        t0, t1 = lab.prompt_parts(q["question"], V)
        tp = []
        for _ in range(args.reps):
            score, dt = timed(probe_scores, lab, cache, s, t1, gidx, off, V); tp.append(dt)
        rec = dict(kind="question", dataset=ds, scene_id=scene_id, question_id=q["question_id"],
                   n_suffix=int(t1.shape[0]), probe=med(tp), K={})
        for K in BUDGETS:
            sel = {COVER: [], EMQ: [], "nosync": []}
            masks = {}
            for _ in range(args.reps):     # alternate the methods inside each repeat
                masks[COVER], dt = timed(L.cover_mask, lab, sc, K); sel[COVER].append(dt)
                masks[EMQ], dt = timed(emq_select, lab, sc, sp, score, K); sel[EMQ].append(dt)
                m_ns, dt = timed(cover_mask_nosync, lab, sc, K); sel["nosync"].append(dt)
            tt = {COVER: [], EMQ: []}
            embs = {}
            for v in (COVER, EMQ):
                vis, _ = lab.visual_blocks(sc, masks[v])
                embs[v] = torch.cat([t0, vis, t1], 0)
            for _ in range(args.reps_ttft):
                for v in (COVER, EMQ):
                    _, dt = timed(ttft, lab, embs[v]); tt[v].append(dt)
            row = {"sel_cover_nosync": med(sel["nosync"]), "nosync_same": bool(torch.equal(m_ns, masks[COVER]))}
            for v, tag in ((COVER, "cover"), (EMQ, "emq")):
                vis, _ = lab.visual_blocks(sc, masks[v])
                ans, dt, n = lab.answer_fresh(t0, vis, t1)
                ref = q["ref"].get(f"{v}@{K}")
                row.update({f"sel_{tag}": med(sel[v]), f"ttft_{tag}": med(tt[v]), f"gen_{tag}": round(dt * 1000, 2),
                            f"ntok_{tag}": n, f"kept_{tag}": int(masks[v].sum()), f"ans_{tag}": ans,
                            f"match_{tag}": (None if ref is None else ans == ref)})
            rec["K"][str(K)] = row
        if record:
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
        k = rec["K"]
        print(f"  q {q['question_id']}: probe {rec['probe']:.1f} | " + " ".join(
            f"{K}: C {k[str(K)]['sel_cover']:.0f}/Cns {k[str(K)]['sel_cover_nosync']:.0f}"
            f"{'' if k[str(K)]['nosync_same'] else '(DIFF)'}/E {k[str(K)]['sel_emq']:.0f}" for K in BUDGETS), flush=True)
    del cache
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="scanqa,sqa")
    p.add_argument("--scenes", type=int, default=6)
    p.add_argument("--qps", type=int, default=3, help="questions per scene")
    p.add_argument("--reps", type=int, default=3, help="repeats for probe and selectors")
    p.add_argument("--reps_ttft", type=int, default=2)
    p.add_argument("--reps_scene", type=int, default=2)
    p.add_argument("--out", default="results/timing/bench_time.jsonl")
    args = p.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    lab = L.Lab(lab_args())
    plan = {ds: pick_questions(ds, args.scenes, args.qps) for ds in args.datasets.split(",")}
    with open(args.out, "w") as fo:
        fo.write(json.dumps(dict(kind="meta", gpu=torch.cuda.get_device_name(0), budgets=BUDGETS,
                                 args=vars(args), torch=torch.__version__)) + "\n")
        ds0 = next(iter(plan))
        s0, q0 = plan[ds0][0]
        print("warm-up (not recorded)", flush=True)
        run_scene(lab, ds0, s0, q0[:1], args, fo, record=False)
        for ds, scenes in plan.items():
            for scene_id, qs in scenes:
                run_scene(lab, ds, scene_id, qs, args, fo)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
