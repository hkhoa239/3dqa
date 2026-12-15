"""
[Deep dive, part 2: what the selections contain] For every scene and target budget, the token sets of CoVeR,
DIEM-exact + dynamic voxel (seeds 0, 1, 2) and DIEM r128 (seed 0), recomputed with the accuracy-run code (checked
against the runs' sel_hash), and

  component statistics  validity / padding of kept tokens, per-view allocation, Jaccard with CoVeR, 3D coverage
                        (p90 / largest gap), appearance error in the exact decoder metric, appearance outliers,
                        height above floor (floor / mid / high), camera distance, e-means cluster sizes,
                        dynamic-voxel edge and occupancy
  attention diagnostic  (analysis only; never used by any method) the full-context LLM's attention from the
                        question tokens to all 8,748 visual tokens (heads- and question-averaged, layers 8/12/16/20),
                        on a subset of questions: every question where CoVeR and dynvox seed 0 disagree in
                        correctness at some budget, plus a random sample. Per method: retained attention mass,
                        retained question-specific mass (attention minus the scene's mean attention over its
                        questions, clipped at 0), recall of the 50 most-attended tokens.

-> results/deep_dive/sel_scene.json, results/deep_dive/sel_q.json, results/deep_dive/masks/*.npz
"""
import hashlib
import json
import math
import os
import random
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import emq_lab as L  # noqa: E402
from llava.model import emeans as em  # noqa: E402
import deep_dive_sel_helpers as H  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
lab.diem_metric(1024)
lab.diem_metric(128)
NT = L.NTOK
XD = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
RN = "wem:pool=full:fill=1:rel=none:diem=128:rv=ns"
SETS = [("scanqa", "data/ScanQA/ScanQA_v1.0_val.json", "data/scannetv2/ScanQA_uniform12", (787, 1225, 2012), "scanqa_{K}", "xd_scanqa_{K}", "ns_scanqa_{K}"),
        ("sqa", "data/SQA/SQA_test.json", "data/scannetv2/SQA_uniform12", (700, 1487, 2274), "ns_sqa_{K}", "xd_sqa_{K}", "ns_sqa_{K}")]
LAYERS = (8, 12, 16, 20)
METHODS = ("CoVeR", "dynvox s0", "dynvox s1", "dynvox s2", "r128 s0")
os.makedirs("results/deep_dive/masks", exist_ok=True)
pred = json.load(open("results/deep_dive/pred.json"))
random.seed(0)


def hsh(m):
    return hashlib.sha1(torch.where(m.reshape(-1))[0].cpu().numpy().astype("int64").tobytes()).hexdigest()[:16]


def acc_hashes(fn, key):
    out = {}
    p = f"results/emq/diem/{fn}.jsonl"
    if os.path.exists(p):
        for line in open(p):
            r = json.loads(line)
            if not r.get("_summary") and key in r.get("res", {}) and "sel_hash" in r["res"][key]:
                out.setdefault(r["scene_id"], r["res"][key]["sel_hash"])
    return out


def select(sc, K, method):
    if method == "CoVeR":
        return L.cover_mask(lab, sc, K), None, None
    if method.startswith("dynvox"):
        seed = int(method[-1])
        sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=K)
        spd = lab.diem_space(sc, sp, 1024, 1.0)
    else:
        seed = 0
        sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, K=K)
        spd = lab.diem_space(sc, sp, 128, 1.0)
    r = torch.ones(sp["vidx"].numel(), device=dev)
    r = em.diffuse_3d(r, sp["p"], a.sigma, a.eta)
    r = r / r.mean().clamp_min(1e-12)
    m, _, labels, _ = L.quantize(lab, sc, K, sp["wcov"] * (a.floor + r).pow(a.gamma), emit="medoid", space=spd,
                                 seed=seed, revive_impl="nosync")
    return m, labels, sp


def oracle_attention(emb, s, m):
    return H.oracle_attention(lab, emb, s, m, LAYERS)


def nn_dist(P, S, chunk=4096):
    return torch.cat([torch.cdist(P[i:i + chunk], S).min(1).values for i in range(0, P.shape[0], chunk)])


scene_rows, q_rows, hash_ok = [], [], {"dynvox s0": [0, 0], "r128 s0": [0, 0]}
t_start = time.time()
for ds, js, fr, budgets, cov_fn, xd_fn, rn_fn in SETS:
    anns = json.load(open(js))
    by_scene = {}
    for x in anns:
        by_scene.setdefault(x["scene_id"], []).append(x)
    # questions for the attention diagnostic
    disagree, others = set(), []
    for K in budgets:
        for q, e in pred[f"{ds}@{K}"]["per_q"].items():
            if e["cover"] != e["dyn0"]:
                disagree.add(str(q))
    allq = [str(x["question_id"]) for x in anns]
    others = [q for q in allq if q not in disagree]
    probe_q = disagree | set(random.sample(others, min(600, len(others))))
    ah = {K: (acc_hashes(xd_fn.format(K=K), f"{XD}@{K}"), acc_hashes(rn_fn.format(K=K), f"{RN}@{K}")) for K in budgets}
    scenes = [s for s in sorted(by_scene) if os.path.exists(os.path.join(fr, s))]
    if os.environ.get("DD_LIMIT"):
        scenes = scenes[:int(os.environ["DD_LIMIT"])]
    for si, sid in enumerate(scenes):
        sc = lab.load_scene(os.path.join(fr, sid))
        xyz_f, valid_f = sc["geo"][1]
        P_all = xyz_f.reshape(-1, 3).float()
        valid = valid_f.reshape(-1)
        pad = sc["is_pad"].reshape(-1)
        vidx = torch.where(valid)[0]
        Pv = P_all[vidx]
        floor = float(torch.quantile(Pv[:, 2], 0.02))
        hgt = P_all[:, 2] - floor
        sp0 = lab.space(sc, 1, 1.0, a.voxel, geo=1, K=budgets[0])
        A = lab.diem_space(sc, sp0, 1024, 1.0)["Z"][:, 3:]               # standardized exact-metric appearance
        pos = torch.full((P_all.shape[0],), -1, dtype=torch.long, device=dev)
        pos[vidx] = torch.arange(vidx.numel(), device=dev)
        knn = L.knn_mean_dist(A, k=16)
        out_thr = torch.quantile(knn, 0.95)
        pps = lab.ev.list_first_n_frames(os.path.join(fr, sid, "pose"))
        cam = torch.stack([torch.as_tensor(lab.ev.load_pose(p_)).float() for p_ in pps]).to(dev)[:, :3, 3]
        masks = {}
        for K in budgets:
            masks[K] = {}
            for mth in METHODS:
                m, labels, sp = select(sc, K, mth)
                masks[K][mth] = m
                if mth in hash_ok and K in ah:
                    ref = ah[K][0 if mth.startswith("dynvox") else 1].get(sid)
                    if ref is not None:
                        hash_ok[mth][0] += int(ref == hsh(m))
                        hash_ok[mth][1] += 1
                g = torch.where(m.reshape(-1))[0]
                gv = g[valid[g]]
                loc = pos[gv]
                d3 = nn_dist(Pv, P_all[gv])
                dA = nn_dist(A, A[loc])
                views = torch.bincount(g // NT, minlength=sc["V"]).float()
                pv = views / views.sum()
                row = dict(ds=ds, scene=sid, K=K, method=mth, kept=int(g.numel()), kept_valid=int(gv.numel()),
                           kept_pad=int(pad[g].sum()), view_counts=views.int().tolist(),
                           view_entropy=float(-(pv[pv > 0] * pv[pv > 0].log()).sum() / math.log(sc["V"])),
                           jaccard_cover=float((m & masks[K]["CoVeR"]).sum() / (m | masks[K]["CoVeR"]).sum()),
                           cov_p90=float(d3.quantile(0.9)), cov_max=float(d3.max()), app_err=float(dA.pow(2).mean()),
                           outlier_frac=float((knn[loc] > out_thr).float().mean()),
                           floor_frac=float((hgt[gv] < 0.15).float().mean()), high_frac=float((hgt[gv] > 2.0).float().mean()),
                           full_floor_frac=float((hgt[vidx] < 0.15).float().mean()), full_high_frac=float((hgt[vidx] > 2.0).float().mean()))
                if cam is not None:
                    dcam = (P_all[gv] - cam[gv // NT]).norm(dim=1)
                    row["cam_dist_median"] = float(dcam.median())
                if labels is not None:
                    cs = torch.bincount(labels).float()
                    cs = cs[cs > 0]
                    row.update(cluster_median=float(cs.median()), cluster_max=float(cs.max()),
                               singleton_frac=float((cs == 1).float().mean()), voxel_edge=float(sp["voxel"]))
                scene_rows.append(row)
        np.savez_compressed(f"results/deep_dive/masks/{ds}_{sid}.npz",
                            **{f"{K}|{mth}": masks[K][mth].cpu().numpy() for K in budgets for mth in METHODS})
        # attention diagnostic
        qs = [x for x in by_scene[sid] if str(x["question_id"]) in probe_q]
        if qs:
            vis, gidx = lab.visual_blocks(sc, torch.ones(sc["V"], NT, dtype=torch.bool, device=dev))
            keep = gidx >= 0
            atts = []
            for x in qs:
                sit = (x.get("situation") or "").strip()
                question = (sit + a.sit_join + x["question"].strip()) if sit else x["question"].strip()
                t0, t1 = lab.prompt_parts(question, sc["V"])
                emb = torch.cat([t0, vis, t1], 0)
                att = oracle_attention(emb, t0.shape[0] + vis.shape[0], t1.shape[0])
                av = torch.zeros(sc["V"] * NT, device=dev)
                av[gidx[keep]] = att[t0.shape[0]:][keep]
                atts.append(av)
            mean_att = torch.stack(atts).mean(0)
            for x, av in zip(qs, atts):
                qspec = (av - mean_att).clamp_min(0)
                top = av.topk(50).indices
                rec = dict(ds=ds, scene=sid, qid=str(x["question_id"]), question=x["question"],
                           att_vis_mass=float(av.sum()), att_pad_share=float(av[pad].sum() / av.sum()), K={})
                for K in budgets:
                    rec["K"][K] = {mth: dict(mass=float(av[masks[K][mth].reshape(-1)].sum() / av.sum()),
                                             qmass=float(qspec[masks[K][mth].reshape(-1)].sum() / qspec.sum().clamp_min(1e-12)),
                                             top50=float(masks[K][mth].reshape(-1)[top].float().mean()))
                                   for mth in ("CoVeR", "dynvox s0", "r128 s0")}
                q_rows.append(rec)
        if si % 10 == 0:
            print(f"{ds} {si + 1}/{len(scenes)} {sid} t={time.time() - t_start:.0f}s probes={len(q_rows)} hash={hash_ok}", flush=True)

json.dump(dict(rows=scene_rows, hash_check=hash_ok), open("results/deep_dive/sel_scene.json", "w"))
json.dump(q_rows, open("results/deep_dive/sel_q.json", "w"))
print("HASH vs accuracy runs:", hash_ok)
print("DONE", len(scene_rows), "scene rows,", len(q_rows), "probed questions")
