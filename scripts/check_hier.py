"""
Screening of hierarchical e-means (llava/model/emeans_hier.py) on real scenes, no labels (3 ScanQA dev + 3 SQA3D val
scenes; budgets 787 / 1225 / 2012 = the ScanQA target budgets, plus 4724 as a sanity check).
Configs: current final method (deterministic e-means, avox=0.4), hier em rho=0.4 and rho=0.25 (d=2), hier vox, CoVeR.
Per config: exactly K distinct; repeat-identical; 3D gap (largest, p90) of valid tokens to the nearest kept valid token
(metres); weighted medoid distortion J_med in the joint space; appearance error (weighted mean squared distance in the
decoder block to the nearest kept token in that block); per-view CV of kept counts; selection time (median of 5);
for hier: R, allocation stats, and the covering-radius bound of Prop. H1 (largest gap <= largest region diameter).
Pre-declared screening rule: a hier config passes if, averaged over scenes and the three target budgets, its p90 gap is
<= the current method's AND its J_med <= 1.10 x the current method's; the passing config with the lowest p90 gap goes to
the dev accuracy run.  -> results/hier_check.json
"""
import json
import os
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402
import emq_lab as L  # noqa: E402
from llava.model import emeans as em  # noqa: E402
from llava.model import emeans_hier as eh  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
lab.diem_metric(1024)
TARGET = (787, 1225, 2012)
BUDGETS = TARGET + (4724,)


def timed(fn, reps=5):
    fn()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = fn()
        torch.cuda.synchronize()
        ts.append(1000 * (time.perf_counter() - t0))
    return r, st.median(ts)


def metrics(loc, Z, w, P, view, V):
    """loc: local indices (into the valid tokens) of the kept valid tokens"""
    Pk, Zk, Ak = P[loc], Z[loc], Z[loc, 3:]
    g = torch.cat([torch.cdist(P[i:i + 4096], Pk).min(1).values for i in range(0, P.shape[0], 4096)])
    dj = torch.cat([torch.cdist(Z[i:i + 4096], Zk).pow(2).min(1).values for i in range(0, Z.shape[0], 4096)])
    da = torch.cat([torch.cdist(Z[i:i + 4096, 3:], Ak).pow(2).min(1).values for i in range(0, Z.shape[0], 4096)])
    cnt = torch.bincount(view[loc], minlength=V).float()
    return dict(gap_max=float(g.max()), gap_p90=float(torch.quantile(g, 0.9)), jmed=float((w * dj).sum() / w.sum()),
                app=float((w * da).sum() / w.sum()), view_cv=float(cnt.std() / cnt.mean()))


SPL = [("scanqadev", "data/ScanQA/ScanQA_dev.json", "data/scannetv2/ScanQA_dev12"),
       ("sqaval", "data/SQA/SQA_val_dev.json", "data/scannetv2/SQA_uniform12")]
recs = []
for split, js, fr in SPL:
    scenes = sorted({x["scene_id"] for x in json.load(open(js)) if os.path.exists(os.path.join(fr, x["scene_id"]))})
    for sid in scenes[:: max(1, len(scenes) // 3)][:3]:
        sc = lab.load_scene(os.path.join(fr, sid))
        V = sc["V"]
        for K in BUDGETS:
            sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=K)
            spd = lab.diem_space(sc, sp, 1024, 1.0)
            Z, P = spd["Z"], sp["p"].float()
            rr = em.diffuse_3d(torch.ones(sp["vidx"].numel(), device=dev), sp["p"], a.sigma, a.eta)
            w = sp["wcov"] * (a.floor + rr / rr.mean()).pow(a.gamma)
            view = sp["vidx"] // L.NTOK
            pos = torch.full((V * L.NTOK,), -1, dtype=torch.long, device=dev)
            pos[sp["vidx"]] = torch.arange(sp["vidx"].numel(), device=dev)
            cfgs = {
                "det": lambda: L.quantize(lab, sc, K, w, emit="medoid", space=spd, det=True)[3],
                "hier em 0.4": lambda: eh.hier_select(Z, w, K, rho=0.4, hreg="em"),
                "hier em 0.25": lambda: eh.hier_select(Z, w, K, rho=0.25, hreg="em"),
                "hier vox": lambda: eh.hier_select(Z, w, K, hreg="vox", P=P, edge=sp["voxel"]),
            }
            rec = dict(split=split, scene=sid, K=K, n=int(Z.shape[0]))
            for name, fn in cfgs.items():
                loc, t = timed(fn)
                loc2 = fn()
                m = metrics(loc, Z, w, P, view, V)
                m.update(kept=int(loc.numel()), distinct=int(loc.unique().numel()), t_ms=t,
                         repeat_identical=bool(torch.equal(loc.sort().values, loc2.sort().values)))
                if name.startswith("hier"):
                    _, info = eh.hier_select(Z, w, K, rho=0.25 if "0.25" in name else 0.4,
                                             hreg="vox" if "vox" in name else "em", P=P, edge=sp["voxel"], diag=True)
                    m.update(info)
                    m["bound_holds"] = m["gap_max"] <= info["max_region_diam_m"] + 1e-5
                rec[name] = m
            mc = L.cover_mask(lab, sc, K).reshape(-1)
            locc = pos[torch.where(mc)[0]]
            locc = locc[locc >= 0]
            rec["CoVeR"] = metrics(locc, Z, w, P, view, V)
            recs.append(rec)
            print(json.dumps({k: (v if not isinstance(v, dict) else {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                                                      for kk, vv in v.items()}) for k, v in rec.items()}), flush=True)
json.dump(recs, open("results/hier_check.json", "w"), indent=1)

names = ["det", "hier em 0.4", "hier em 0.25", "hier vox", "CoVeR"]
print("\nmean over scenes, target budgets 787/1225/2012:")
print("| config | gap max (m) | gap p90 (m) | J_med | appearance err | view CV | t (ms) | exact K | repeat | bound |")
print("|---|---|---|---|---|---|---|---|---|---|")
summ = {}
for nm in names:
    rows = [r[nm] for r in recs if r["K"] in TARGET]
    s = {k: st.mean(x[k] for x in rows) for k in ("gap_max", "gap_p90", "jmed", "app", "view_cv")}
    if "t_ms" in rows[0]:
        s["t_ms"] = st.mean(x["t_ms"] for x in rows)
        s["exact"] = all(x["kept"] == x["distinct"] for x in rows)
        s["repeat"] = all(x["repeat_identical"] for x in rows)
    s["bound"] = all(x.get("bound_holds", True) for x in rows)
    summ[nm] = s
    print(f"| {nm} | {s['gap_max']:.3f} | {s['gap_p90']:.3f} | {s['jmed']:.4f} | {s['app']:.4f} | {s['view_cv']:.3f} | "
          f"{s.get('t_ms', float('nan')):.1f} | {s.get('exact', '-')} | {s.get('repeat', '-')} | {s['bound']} |")
ref = summ["det"]
passing = [nm for nm in names if nm.startswith("hier") and summ[nm]["gap_p90"] <= ref["gap_p90"] and summ[nm]["jmed"] <= 1.10 * ref["jmed"]]
choice = min(passing, key=lambda nm: summ[nm]["gap_p90"]) if passing else None
print("\npassing:", passing, "-> to the dev accuracy run:", choice)
json.dump(dict(cases=recs, summary=summ, passing=passing, choice=choice), open("results/hier_check.json", "w"), indent=1)
