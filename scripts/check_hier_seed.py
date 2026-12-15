"""
Check of the seeded hierarchical e-means (hier_select(..., seed=s)) before its accuracy runs: 3 SQA3D val + 3 ScanQA dev
scenes x budgets 787 / 1225 / 2012 (no labels). Exactly K distinct; same seed twice -> identical; seeds 0 / 1 overlap
(Jaccard); 3D gap p90, J_med; selection time; against DIEM (seed 0, the main method) and the deterministic hier.
-> results/hier_seed_check.json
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


def timed(fn, reps=3):
    fn()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = fn()
        torch.cuda.synchronize()
        ts.append(1000 * (time.perf_counter() - t0))
    return r, st.median(ts)


def met(loc, Z, w, P):
    g = torch.cat([torch.cdist(P[i:i + 4096], P[loc]).min(1).values for i in range(0, P.shape[0], 4096)])
    dj = torch.cat([torch.cdist(Z[i:i + 4096], Z[loc]).pow(2).min(1).values for i in range(0, Z.shape[0], 4096)])
    return float(torch.quantile(g, 0.9)), float((w * dj).sum() / w.sum())


recs = []
for js, fr in (("data/ScanQA/ScanQA_dev.json", "data/scannetv2/ScanQA_dev12"), ("data/SQA/SQA_val_dev.json", "data/scannetv2/SQA_uniform12")):
    scenes = sorted({x["scene_id"] for x in json.load(open(js)) if os.path.exists(os.path.join(fr, x["scene_id"]))})
    for sid in scenes[:: max(1, len(scenes) // 3)][:3]:
        sc = lab.load_scene(os.path.join(fr, sid))
        for K in (787, 1225, 2012):
            sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=K)
            spd = lab.diem_space(sc, sp, 1024, 1.0)
            Z, P = spd["Z"], sp["p"].float()
            rr = em.diffuse_3d(torch.ones(sp["vidx"].numel(), device=dev), sp["p"], a.sigma, a.eta)
            w = sp["wcov"] * (a.floor + rr / rr.mean()).pow(a.gamma)
            h0, t_h = timed(lambda: eh.hier_select(Z, w, K, rho=0.4, seed=0))
            h0b = eh.hier_select(Z, w, K, rho=0.4, seed=0)
            h1 = eh.hier_select(Z, w, K, rho=0.4, seed=1)
            hd = eh.hier_select(Z, w, K, rho=0.4, seed=None)
            d0, t_d = timed(lambda: L.quantize(lab, sc, K, w, emit="medoid", space=spd, seed=0, revive_impl="graph_lazy")[3])
            s0, s1 = set(h0.tolist()), set(h1.tolist())
            r = dict(scene=sid, K=K, kept=int(h0.numel()), distinct=len(s0), repeat_identical=bool(torch.equal(h0.sort().values, h0b.sort().values)),
                     jaccard_seed01=len(s0 & s1) / len(s0 | s1), t_hier_ms=t_h, t_diem_ms=t_d)
            for nm, loc in (("hier_s0", h0), ("hier_det", hd), ("diem_s0", d0)):
                p90, j = met(loc, Z, w, P)
                r[nm] = dict(gap_p90=p90, jmed=j)
            recs.append(r)
            print(json.dumps(r), flush=True)
json.dump(recs, open("results/hier_seed_check.json", "w"), indent=1)
print("\nexact K:", all(r["kept"] == r["distinct"] == r["K"] for r in recs), "| repeat identical:", all(r["repeat_identical"] for r in recs),
      "| Jaccard seed 0 vs 1: %.2f" % st.mean(r["jaccard_seed01"] for r in recs))
for nm in ("hier_s0", "hier_det", "diem_s0"):
    print(nm, "gap p90 %.3f  J_med %.4f" % (st.mean(r[nm]["gap_p90"] for r in recs), st.mean(r[nm]["jmed"] for r in recs)))
print("selection ms (median of scenes): hier seed %.1f | DIEM seed (graph path) %.1f" % (st.median(r["t_hier_ms"] for r in recs), st.median(r["t_diem_ms"] for r in recs)))
