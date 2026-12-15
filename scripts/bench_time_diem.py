"""
Inference-time benchmark, NO reuse (every question pays each method's full cost), ~100 questions of SQA3D test
(--dataset sqa, default) or ScanQA val (--dataset scanqa).

Per question (evenly spaced over the test split, so most scenes appear):
  common   disk load of the 12 views (CPU) + vision tower + projector          -> identical for every method
  per method, from those shared features, with fresh state (no cached geometry, embedding, keys or selection):
    CoVeR   its own 3D points (patch_xyz) + voxel skeleton + FPS (cover_mask, as released and in the accuracy runs)
    CoVeR-nosync  the same selection with the FPS loop free of per-step host syncs (identical output)
    DIEM    our patch geometry + hole filling + coverage prior + decoder-induced features + e-means (sync-free
            revival, variant rv=ns) + medoids
    DIEM-Q  as DIEM + layer-0 question relevance (+ 3D diffusion)
    DIEM-exact         as DIEM with the exact decoder metric (rank 1024, variant diem=1024:rv=ns)
    DIEM-exact+dynvox  as DIEM-exact with the coverage prior at the budget-adaptive voxel (avox=0.4: ~0.4K occupied
                       voxels, bisected per question inside the timed region)
    DIEM-exact+dynvox-fast  the same selection, low-latency implementation (bit-identical, checked below):
                       voxel bisection / prior from packed 1-D voxel keys, no 3D diffusion of the all-ones relevance
                       (diffuse_3d(1) = 1 exactly, see select()), e-means step as CUDA graphs (lazy revival: skipped when no cluster is dead, sized to the dead count)
    DIEM-det  the configuration chosen on the dev splits (results/det_grid_decision.json, or --det_variant): deterministic
              e-means (det=1) at the budget-adaptive voxel avox=c, with the SigLIP focus set when foc=beta > 0.
              Low-latency implementation (selection identical to the accuracy runs, checked below): voxel prior from
              packed 1-D voxel keys, fused farthest-point initialization (llava/model/emeans_fused.py, bit-identical),
              and for beta = 0 the e-means steps as CUDA graphs (emeans_fused.select_det_fast)
    then    prefill + greedy decode on the K kept tokens (answer_fresh, as in the accuracy runs)
One-time, backbone-level costs (DIEM metric B, fp32 layer-0 copies) are built before timing and reported separately.

Before timing, the benchmark's selections are checked to be bit-identical to the accuracy-run code path.
usage: python scripts/bench_time_diem.py [--dataset sqa|scanqa] [--n 100] [--budgets 700,1487,2274] [--warmup 3]
                                        [--out results/timing/bench_sqa] [--methods CoVeR,DIEM-exact,...]
"""
import json
import os
import statistics as stt
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


N_Q = int(arg("--n", 100))
BUDGETS = [int(x) for x in arg("--budgets", "787,1225,2012").split(",")]
WARM = int(arg("--warmup", 3))
OUT = arg("--out", "results/timing/bench_sqa")
DS = arg("--dataset", "sqa")
ALL_METHODS = ["CoVeR", "CoVeR-nosync", "DIEM", "DIEM-Q", "DIEM-exact", "DIEM-exact+dynvox", "DIEM-exact+dynvox-fast",
               "DIEM-det"]
METHODS = arg("--methods", ",".join(ALL_METHODS)).split(",")
assert all(m in ALL_METHODS for m in METHODS), METHODS
RANK = {"DIEM": 128, "DIEM-Q": 128, "DIEM-exact": 1024, "DIEM-exact+dynvox": 1024, "DIEM-exact+dynvox-fast": 1024}
AVOX = {"DIEM-exact+dynvox": 0.4, "DIEM-exact+dynvox-fast": 0.4}
FAST = {"DIEM-exact+dynvox-fast"}
JSON = {"sqa": "data/SQA/SQA_test.json", "scanqa": "data/ScanQA/ScanQA_v1.0_val.json"}[DS]
FRAMES = {"sqa": "data/scannetv2/SQA_uniform12", "scanqa": "data/scannetv2/ScanQA_uniform12"}[DS]
sys.argv = ["emq_lab.py", "--dataset", DS, "--json_path", JSON, "--settle_s", "0",
            "--pca_seed", "0"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402
import emq_lab as L  # noqa: E402
from llava.model import emeans as em  # noqa: E402
from llava.model import emeans_fused as ef  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
ev = lab.ev
dev = lab.dev
t0b = time.perf_counter()
met = lab.diem_metric(128)
met1024 = lab.diem_metric(1024)
lab._l0p = __import__("llava.model.diem", fromlist=["x"]).layer0_params(lab.model, dev)
t_onetime = time.perf_counter() - t0b

# [DIEM-det] the chosen configuration: voxel ratio c and focus fraction beta from its variant string
DET_VARIANT = None
if "DIEM-det" in METHODS:
    DET_VARIANT = arg("--det_variant", None) or json.load(open("results/det_grid_decision.json"))["variant"]
    _pv = dict(kv.split("=", 1) for kv in DET_VARIANT.split(":")[1:] if "=" in kv)
    assert _pv.get("det") == "1" and _pv.get("diem") == "1024" and _pv.get("rel") == "none", DET_VARIANT
    assert _pv.get("fsrc", "llava") == "llava" and _pv.get("ftxt", "full") == "full" and "fdd" not in _pv, DET_VARIANT
    DET_C, DET_BETA = float(_pv.get("avox", 0)), float(_pv.get("foc", 0))
    sgm = lab.siglip() if DET_BETA > 0 else None
    print("DIEM-det variant:", DET_VARIANT, "c =", DET_C, "beta =", DET_BETA, flush=True)


def det_weights(sp):
    """question-free weights: r = 1; diffuse_3d(1) = 1 exactly (see select), so w = w_cov * (floor + r/mean(r))^gamma"""
    r = torch.ones(sp["vidx"].numel(), device=dev)
    r = r / r.mean().clamp_min(1e-12)
    return sp["wcov"] * (a.floor + r).pow(a.gamma)


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def load_raw(scene_dir):
    cps = ev.list_first_n_frames(os.path.join(scene_dir, "color"))
    dps = ev.list_first_n_frames(os.path.join(scene_dir, "depth"))
    pps = ev.list_first_n_frames(os.path.join(scene_dir, "pose"))
    imgs = [ev.load_image(p).to(dtype=torch.float16, device=dev) for p in cps]
    from PIL import Image
    size0 = Image.open(cps[0]).size
    depths = [ev.load_depth(d) for d in dps]
    poses = [ev.load_pose(p) for p in pps]
    intrinsic = ev.build_intrinsic(scene_dir, size0)
    return imgs, depths, poses, intrinsic


def vision(imgs):
    images = torch.stack(imgs, 0)
    vt = lab.model.get_model().get_vision_tower()(images)
    proj = lab.model.get_model().mm_projector(vt)
    return images, vt, proj


def geo_ours(images, depths, poses, intrinsic, V):
    """identical to Lab.load_scene's geometry (patch means of valid pixels, padding, hole filling)"""
    NT, G, P = L.NTOK, L.GRID, L.PATCH
    xyz = torch.zeros(V, NT, 3, device=dev)
    frac = torch.zeros(V, NT, device=dev)
    Hc = G * P
    for b in range(V):
        world = lab.model.compute_projection(intrinsic, depths[b], poses[b])[:Hc, :Hc]
        ok = (depths[b][:Hc, :Hc] > 0).float()
        cnt = ok.reshape(G, P, G, P).sum((1, 3))
        s = (world * ok[..., None]).reshape(G, P, G, P, 3).sum((1, 3))
        xyz[b] = (s / cnt.clamp_min(1)[..., None]).reshape(NT, 3)
        frac[b] = (cnt / (P * P)).reshape(NT)
    pix = images[:, :, :Hc, :Hc].float().reshape(V, 3, G, P, G, P)
    is_pad = (pix.amax(dim=(1, 3, 5)) - pix.amin(dim=(1, 3, 5)) < 1e-6).reshape(V, NT)
    valid = (frac >= a.valid_frac) & ~is_pad & torch.isfinite(xyz).all(-1)
    xyz_f, valid_f = L.fill_holes(xyz, valid, ~is_pad)
    return xyz_f, valid_f


def select(method, raw, images, vt, proj, K, question):
    imgs, depths, poses, intrinsic = raw
    V = vt.shape[0]
    if method in ("CoVeR", "CoVeR-nosync"):
        # CoVeR as released (voxel_fps_select, one host sync per FPS step) and the same selection without the
        # per-step syncs (fps_nosync; identical output, checked in the equivalence step below)
        sc = dict(V=V, proj=proj, xyz_cover=lab.model.patch_xyz(intrinsic, L.PATCH, depths, poses).to(dev))
        a.cover_nosync = method == "CoVeR-nosync"
        m = L.cover_mask(lab, sc, K)
        a.cover_nosync = False
        return m, sc
    xyz_f, valid_f = geo_ours(images, depths, poses, intrinsic, V)
    sc = dict(V=V, vt=vt, proj=proj, geo={1: (xyz_f, valid_f)}, spaces={})
    if method == "DIEM-det":
        nf = int(round(DET_BETA * K)) if DET_BETA > 0 else 0
        sp = lab.space(sc, 1, 0.0, a.voxel, avox=DET_C, K=K - nf, fast=True)
        spd = lab.diem_space(sc, sp, 1024, 1.0)
        w = det_weights(sp)
        if nf == 0:
            reps = ef.select_det_fast(spd["Z"], K, w, T=a.T)
            m = torch.zeros(V * L.NTOK, dtype=torch.bool, device=dev)
            m[spd["vidx"][reps]] = True
            return m.view(V, L.NTOK), sc
        dense = sgm.dense_from_llava(vt).reshape(-1, 1152)
        fi = (dense[spd["vidx"]] @ sgm.text(question)).topk(min(nf, spd["vidx"].numel())).indices
        ef.install()
        try:
            m = L.quantize(lab, sc, K, w, emit="medoid", space=spd, anchor=1.0, anchor_kind="idx", anchor_idx=fi,
                           det=True)[0]
        finally:
            ef.uninstall()
        return m, sc
    if method in FAST:
        sp = lab.space(sc, 1, 0.0, a.voxel, avox=AVOX[method], K=K, fast=True)
        spd = lab.diem_space(sc, sp, RANK[method], 1.0)
        # question-free: r = 1. diffuse_3d(1) = (1-eta)*1 + eta*(sum_j g_j*1 / sum_j g_j) = 1 exactly (g*1 = g, the two
        # sums are the same reduction of the same numbers, x/x = 1, the self term keeps the sum > 0; 0.5 + 0.5 = 1),
        # so only the normalization r / mean(r) remains; it is kept (torch's mean(1) can be 1 - 2^-24).
        assert a.eta == 0.5 or a.eta <= 0
        r = torch.ones(sp["vidx"].numel(), device=dev)
        r = r / r.mean().clamp_min(1e-12)
        w = sp["wcov"] * (a.floor + r).pow(a.gamma)
        m, _, _, _ = L.quantize(lab, sc, K, w, emit="medoid", space=spd, seed=0, revive_impl="graph_lazy")
        return m, sc
    # lam=0: no PCA; DIEM replaces the appearance block anyway (p and the coverage prior do not depend on lam)
    sp = lab.space(sc, 1, 0.0, a.voxel, avox=AVOX.get(method, 0.0), K=K)
    spd = lab.diem_space(sc, sp, RANK[method], 1.0)
    if method != "DIEM-Q":
        r = torch.ones(sp["vidx"].numel(), device=dev)
    else:
        r = lab.l0_relevance(sc, sp, question, 128)
    r = em.diffuse_3d(r, sp["p"], a.sigma, a.eta) if a.eta > 0 else r
    r = r / r.mean().clamp_min(1e-12)
    w = sp["wcov"] * (a.floor + r).pow(a.gamma)
    m, _, _, _ = L.quantize(lab, sc, K, w, emit="medoid", space=spd, seed=0, revive_impl="nosync")
    return m, sc


anns = json.load(open(JSON))
first = {}
for i, x in enumerate(anns):
    first.setdefault(x["scene_id"], i)
anns = sorted(anns, key=lambda x: first[x["scene_id"]])
pick = [round(i * (len(anns) - 1) / (N_Q - 1)) for i in range(N_Q)]
warm = [pick[0] + 1 + j for j in range(WARM)]
methods = METHODS


def qtext(x):
    sit = (x.get("situation") or "").strip()
    return (sit + a.sit_join + x["question"].strip()) if sit else x["question"].strip()


# ---- equivalence with the accuracy-run code path (first picked question, every budget)
x0 = anns[pick[0]]
sc_ref = lab.load_scene(os.path.join(FRAMES, x0["scene_id"]))
raw0 = load_raw(os.path.join(FRAMES, x0["scene_id"]))
images0, vt0, proj0 = vision(raw0[0])
equiv = {}
ACC = {"DIEM-exact": ("ex", "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns"),
       "DIEM-exact+dynvox": ("xd", "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"),
       "DIEM-exact+dynvox-fast": ("xd", "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4")}


def acc_hash(mth, K):
    """sel_hash recorded by the accuracy run of this variant for the reference scene (question-free: one selection
    per scene), or None when that budget was not run"""
    if mth == "DIEM-det":     # the final test runs of the chosen configuration (per question when beta > 0)
        key = f"{DET_VARIANT}@{K}"
        for fn in (f"results/emq/diem/final_{DS}.jsonl", f"results/emq/diem/final_{DS}_hi.jsonl"):
            if os.path.exists(fn):
                for line in open(fn):
                    r = json.loads(line)
                    if r.get("question_id") == x0["question_id"] and key in r.get("res", {}):
                        return r["res"][key].get("sel_hash")
        return None
    if mth not in ACC:
        return None
    fn = f"results/emq/diem/{ACC[mth][0]}_{DS}_{K}.jsonl"
    if not os.path.exists(fn):
        return None
    key = f"{ACC[mth][1]}@{K}"
    for line in open(fn):
        r = json.loads(line)
        if r.get("scene_id") == x0["scene_id"] and key in r.get("res", {}):
            return r["res"][key].get("sel_hash")
    return None


import hashlib  # noqa: E402
hash_check = {}
for K in BUDGETS:
    for mth in methods:
        mb, _ = select(mth, raw0, images0, vt0, proj0, K, qtext(x0))
        if mth in ("CoVeR", "CoVeR-nosync"):
            mr = L.cover_mask(lab, sc_ref, K)                         # released CoVeR = accuracy-run path
        elif mth == "DIEM-det":                                         # = the accuracy-run call of the chosen variant
            nf = int(round(DET_BETA * K)) if DET_BETA > 0 else 0
            spr = lab.space(sc_ref, 1, 1.0, a.voxel, geo=1, avox=DET_C, K=K - nf)
            spdr = lab.diem_space(sc_ref, spr, 1024, 1.0)
            r = em.diffuse_3d(torch.ones(spr["vidx"].numel(), device=dev), spr["p"], a.sigma, a.eta)
            r = r / r.mean()
            fi = None
            if nf:
                dref = sgm.dense_from_llava(sc_ref["vt"]).reshape(-1, 1152)
                fi = (dref[spdr["vidx"]] @ sgm.text(qtext(x0))).topk(min(nf, spdr["vidx"].numel())).indices
            mr = L.quantize(lab, sc_ref, K, spr["wcov"] * (a.floor + r).pow(a.gamma), emit="medoid", space=spdr,
                            anchor=1.0 if nf else 0.0, anchor_kind="idx", anchor_idx=fi, det=True)[0]
        else:
            spr = lab.space(sc_ref, 1, 1.0, a.voxel, geo=1, avox=AVOX.get(mth, 0.0), K=K)   # = accuracy-run call
            spdr = lab.diem_space(sc_ref, spr, RANK[mth], 1.0)
            r = torch.ones(spr["vidx"].numel(), device=dev) if mth != "DIEM-Q" else lab.l0_relevance(sc_ref, spr, qtext(x0))
            r = em.diffuse_3d(r, spr["p"], a.sigma, a.eta)
            r = r / r.mean()
            mr = L.quantize(lab, sc_ref, K, spr["wcov"] * (a.floor + r).pow(a.gamma), emit="medoid", space=spdr, seed=0,
                            revive_impl="nosync")[0]                   # = the accuracy runs' rv=ns variants
        equiv[f"{mth}@{K}"] = bool(torch.equal(mb, mr))
        h = acc_hash(mth, K)
        if h is not None:
            hb = hashlib.sha1(torch.where(mb.reshape(-1))[0].cpu().numpy().astype("int64").tobytes()).hexdigest()[:16]
            hash_check[f"{mth}@{K}"] = hb == h
print("EQUIV", equiv, flush=True)
print("HASH vs accuracy runs", hash_check, flush=True)
assert all(equiv.values()), "benchmark selection differs from the accuracy-run path"
del sc_ref

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fo = open(OUT + ".jsonl", "w")
rows = []
for qi, idx in enumerate(warm + pick):
    x = anns[idx]
    scene_dir = os.path.join(FRAMES, x["scene_id"])
    q = qtext(x)
    t0 = time.perf_counter()
    raw = load_raw(scene_dir)
    t1 = sync()
    images, vt, proj = vision(raw[0])
    t2 = sync()
    rec = dict(question_id=x["question_id"], scene_id=x["scene_id"], warmup=qi < len(warm),
               t_disk_ms=1e3 * (t1 - t0), t_vision_ms=1e3 * (t2 - t1), res={})
    t0_, t1_ = lab.prompt_parts(q, vt.shape[0])
    for K in BUDGETS:
        for mth in methods:
            s0 = sync()
            m, sc = select(mth, raw, images, vt, proj, K, q)
            s1 = sync()
            vis, _ = lab.visual_blocks(sc, m)
            ans, t_gen, _ = lab.answer_fresh(t0_, vis, t1_)
            rec["res"][f"{mth}@{K}"] = dict(t_sel_ms=1e3 * (s1 - s0), t_gen_ms=1e3 * t_gen, kept=int(m.sum()),
                                           answer=ans)
    fo.write(json.dumps(rec) + "\n")
    fo.flush()
    if not rec["warmup"]:
        rows.append(rec)
    if (qi + 1) % 10 == 0:
        print(f"[{qi + 1}/{len(warm) + len(pick)}]", flush=True)


def stats(v):
    v = sorted(v)
    return dict(median=stt.median(v), mean=stt.mean(v), p90=v[int(0.9 * (len(v) - 1))])


summ = dict(n_questions=len(rows), n_scenes=len({r["scene_id"] for r in rows}), budgets=BUDGETS,
            one_time_backbone_s=t_onetime, metric_build_s_when_built=met["t_build"], equivalence=equiv,
            hash_vs_accuracy_runs=hash_check, methods_run=methods,
            common=dict(disk_ms=stats([r["t_disk_ms"] for r in rows]), vision_ms=stats([r["t_vision_ms"] for r in rows])),
            methods={})
for K in BUDGETS:
    for mth in methods:
        k = f"{mth}@{K}"
        sel = [r["res"][k]["t_sel_ms"] for r in rows]
        gen = [r["res"][k]["t_gen_ms"] for r in rows]
        tot = [r["t_vision_ms"] + r["res"][k]["t_sel_ms"] + r["res"][k]["t_gen_ms"] for r in rows]
        summ["methods"][k] = dict(select_ms=stats(sel), generate_ms=stats(gen), vision_select_generate_ms=stats(tot),
                                  kept=sorted({r["res"][k]["kept"] for r in rows}))
json.dump(summ, open(OUT + "_summary.json", "w"), indent=1)
print("| Method | Budget | Selection median (mean) ms | Generation median ms | Vision+select+generate median ms |")
print("|---|---|---|---|---|")
for k, d in summ["methods"].items():
    m_, K = k.split("@")
    print(f"| {m_} | {K} | {d['select_ms']['median']:.1f} ({d['select_ms']['mean']:.1f}) | "
          f"{d['generate_ms']['median']:.0f} | {d['vision_select_generate_ms']['median']:.0f} |")
print("common:", summ["common"], "one-time backbone s:", round(t_onetime, 2))
print("WROTE", OUT + "_summary.json", flush=True)
