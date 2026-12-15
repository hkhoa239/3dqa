"""
[EMQ] Pre-run checks for the two high-budget variants, on real scenes (no QA labels used).

  rp=auto  D^s seeding + r-power objective, s = rp_schedule(K)  (docs/emq_math.md §9.9)
  bv=1     best-view emission, penalized medoid with eta = 1/Delta (docs/emq_math.md §10.6)

Weights are the question-free ones (coverage prior x (floor + 1)), so one selection per scene and setting is exact.
Per scene and K (3,499 = 40%, 4,724 = 54%) it reports, for base / rp / bv:
  elast   OLS slope of log(selected count) on log(weight mass) over 64 fixed regions of z (k-means of z):
          1 = allocation proportional to mass, smaller = flatter
  nn      median distance in z from a selected token to its nearest other selected token (spread)
  J2      weighted k-means distortion of the selection, sum w min_s ||z - z_s||^2 / sum w (price on EMQ's objective)
  Jmax    covering radius in z, max_i min_s ||z_i - z_s||
  cover   mesh scenes only: median / p90 distance (m) from observed surface to the nearest selected token
  ms      selection time
For bv also: share of non-singleton clusters whose members span >1 view, share of representatives changed, share
of changes that switch view, mean gain in log q of changed representatives, and max d(m')/s_k (bound 1 + eta*Delta = 2).

  python scripts/check_rpow_bv.py --out results/rpow_bv_check.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emq_lab as L  # noqa: E402
import check_avox as CA  # noqa: E402
import llava.model.emeans as em  # noqa: E402


def sel_metrics(Z, w, sel_local, regions, nreg):
    S = Z[sel_local]
    d_all = torch.cat([torch.cdist(Z[s:s + 4096], S).min(1).values for s in range(0, Z.shape[0], 4096)])
    J2 = float((w * d_all.pow(2)).sum() / w.sum())
    Jmax = float(d_all.max())
    dS = torch.cdist(S, S)
    dS.fill_diagonal_(float("inf"))
    nn = float(dS.min(1).values.median())
    W = torch.zeros(nreg, device=Z.device).index_add_(0, regions, w)
    kc = torch.zeros(nreg, device=Z.device).index_add_(0, regions[sel_local], torch.ones_like(sel_local, dtype=torch.float))
    ok = (kc > 0) & (W > 0)
    x, y = W[ok].log().cpu().numpy(), kc[ok].log().cpu().numpy()
    elast = float(np.polyfit(x, y, 1)[0])
    # allocation exponent: slope of log r_sel(8) on log r_data(8 n/K) over unselected tokens (d cancels:
    # lambda ~ mu^alpha  <=>  r_sel ~ r_data^alpha); 1 = mass-proportional, < 1 flatter, 0 = uniform
    ks = 8
    m = max(1, int(round(ks * Z.shape[0] / S.shape[0])))
    uns = torch.ones(Z.shape[0], dtype=torch.bool, device=Z.device)
    uns[sel_local] = False
    Zu = Z[uns]
    rs = torch.cat([torch.cdist(Zu[s:s + 2048], S).topk(ks, largest=False).values[:, -1] for s in range(0, Zu.shape[0], 2048)])
    rd = torch.cat([torch.cdist(Zu[s:s + 2048], Z).topk(m + 1, largest=False).values[:, -1] for s in range(0, Zu.shape[0], 2048)])
    ok2 = (rs > 0) & (rd > 0)
    alpha = float(np.polyfit(rd[ok2].log().cpu().numpy(), rs[ok2].log().cpu().numpy(), 1)[0])
    return dict(elast=elast, alpha=alpha, nn=nn, J2=J2, Jmax=Jmax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/rpow_bv_check.json")
    ap.add_argument("--n_extra", type=int, default=5, help="extra SQA3D scenes without a mesh")
    a = ap.parse_args()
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
                jobs.append((sid, root, True))
    sq = sorted({x["scene_id"] for x in json.load(open("data/SQA/SQA_test.json"))})
    extra = [s for s in sq[::max(1, len(sq) // a.n_extra)] if os.path.exists(f"data/scannetv2/SQA_uniform12/{s}")]
    jobs += [(s, "data/scannetv2/SQA_uniform12", False) for s in extra[:a.n_extra] if s not in [j[0] for j in jobs]]
    res = []
    for i, (sid, root, has_mesh) in enumerate(jobs):
        sc = lab.load_scene(os.path.join(root, sid))
        sp = lab.space(sc, 1, 1.0, args.voxel)
        Z, w = sp["Z"], sp["wcov"] * 1.1
        xyz_f, _ = sc["geo"][1]
        if has_mesh:
            CA.ev.device = "cpu"
            g = CA.scene_geometry(os.path.join(root, sid))
            CA.ev.device = lab.dev
            v, f = CA.read_ply(f"data/scannetv2/scans/{sid}/{sid}_vh_clean_2.ply")
            ms, _ = CA.sample_mesh(v, f, 200000, rng)
            mo = ms[CA.visible_count(ms, g) > 0]
        Cr, regions, _, _ = em.e_means(Z, 64, T=5, seed=123)
        lq, Dq = lab.log_quality(sc, sp, 1)
        view = sp["vidx"] // L.NTOK
        row = dict(scene=sid, n=int(Z.shape[0]), Delta_lq=Dq, K={})
        for K in (3499, 4724):
            s_ = L.rp_schedule(K)
            out = {}
            # base and bv share one clustering (bv changes only the emission); rp is its own run
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            C, lb, _, _ = em.e_means(Z, K, w=w, T=args.T, batches=sp["batches"], seed=0, revive_by="E", final_lloyd=1)
            k = C.shape[0]
            rb, _, d_ = em.cluster_representatives(Z, C, lb, k)
            torch.cuda.synchronize()
            t_cl = 1000 * (time.perf_counter() - t0)
            Wk = torch.zeros(k, device=Z.device).index_add_(0, lb, w)
            sk = torch.zeros(k, device=Z.device).index_add_(0, lb, w * d_) / Wk.clamp_min(1e-20)
            rv, _, _ = em.cluster_representatives(Z, C, lb, k, bonus=(1.0 / Dq) * sk[lb] * lq)
            sets = dict(base=em.exact_budget(rb, K, w * d_), bv=em.exact_budget(rv, K, w * d_))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _, _, _, sets["rp"] = L.quantize(lab, sc, K, w, emit="medoid", space=sp, seed=0, seedpow=s_)
            torch.cuda.synchronize()
            t_rp = 1000 * (time.perf_counter() - t0)
            for name, reps in sets.items():
                m = sel_metrics(Z, w, reps, regions, 64)
                m["ms"] = t_rp if name == "rp" else t_cl
                m["kept"] = int(reps.unique().numel())
                if has_mesh:
                    sel = xyz_f.reshape(-1, 3)[sp["vidx"][reps]].float().cpu()
                    dist = torch.cat([torch.cdist(mo[s:s + 4096], sel).min(1).values for s in range(0, mo.shape[0], 4096)])
                    m["cover_med"], m["cover_p90"] = float(dist.median()), float(dist.quantile(0.9))
                out[name] = (m, reps)
            cnt = torch.bincount(lb, minlength=k)
            nv = torch.zeros(k, sc["V"], device=Z.device)
            nv.index_put_((lb, view), torch.ones_like(lb, dtype=torch.float), accumulate=True)
            multi = float(((nv > 0).sum(1) > 1)[cnt > 1].float().mean())
            assert rb.numel() == rv.numel() and torch.equal(lb[rb], lb[rv])   # one medoid per non-empty cluster, aligned
            changed = rb != rv
            vchg = float((view[rb] != view[rv])[changed].float().mean()) if bool(changed.any()) else 0.0
            dlq = float((lq[rv] - lq[rb])[changed].mean()) if bool(changed.any()) else 0.0
            pos = sk[lb[rv]] > 0
            ratio = float((d_[rv][pos] / sk[lb[rv]][pos]).max())
            bvx = dict(multi_view_clusters=multi, changed=float(changed.float().mean()), view_switch=vchg,
                       dlq_changed=dlq, max_ratio=ratio)
            row["K"][K] = dict(s=s_, **{n_: o[0] for n_, o in out.items()}, bv_extra=bvx)
            b, r_, v_ = (out[x][0] for x in ("base", "rp", "bv"))
            print(f"[{i + 1}/{len(jobs)}] {sid} K={K} s={s_:.2f} | alpha base {b['alpha']:.2f} rp {r_['alpha']:.2f} | "
                  f"nn {b['nn']:.3f}/{r_['nn']:.3f} | J2 {b['J2']:.4f}/{r_['J2']:.4f} | Jmax {b['Jmax']:.2f}/{r_['Jmax']:.2f} | "
                  + (f"cover {100 * b['cover_med']:.1f}/{100 * r_['cover_med']:.1f}/{100 * v_['cover_med']:.1f} cm | " if has_mesh else "")
                  + f"ms {b['ms']:.0f}/{r_['ms']:.0f}/{v_['ms']:.0f} | bv: multi {multi:.2f} chg {bvx['changed']:.2f} "
                  f"vsw {vchg:.2f} dlq {dlq:+.2f} ratio {ratio:.2f}", flush=True)
        res.append(row)
        json.dump(res, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
