"""
Pre-run checks for DIEM-exact + dynamic voxel (coverage prior at a budget-adaptive voxel edge, avox=c: the edge is
bisected per scene so that about c*K voxels are occupied; c = 0.4 = CoVeR's stage-1 voxel ratio). No QA labels.

  A  bisection: occupied voxels G vs target c*K (|G/target - 1|), edge (m), monotone in K, time per call
  B  prior: every occupied voxel carries the same total mass (Lemma 1), finite, mean 1
  C  label-free coverage proxies (same 12 ScanQA scenes as results/coverage_check.json): 3D p90, largest gap,
     appearance error, for CoVeR, DIEM-exact (fixed 0.1 m prior) and DIEM-exact + dynamic voxel
  D  exactly K distinct tokens, identical selection on repeat
Exit code 1 if A/B/D fail (A: >= 95% of cases within 10% of target). -> results/dynvox_check.json
"""
import json
import os
import statistics as stt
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

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
lab.diem_metric(1024)
C_RATIO = 0.4
scanqa_scenes = json.load(open("results/coverage_check.json"))["scenes"]
sqa_all = sorted({x["scene_id"] for x in json.load(open("data/SQA/SQA_test.json"))})
sqa_scenes = [s for s in sqa_all[:: max(1, len(sqa_all) // 6)][:6] if os.path.exists(f"data/scannetv2/SQA_uniform12/{s}")]
JOBS = [(s, "data/scannetv2/ScanQA_uniform12", (787, 1225, 2012)) for s in scanqa_scenes] + \
       [(s, "data/scannetv2/SQA_uniform12", (700, 1487, 2274)) for s in sqa_scenes]


def nn_dist(P, S, chunk=4096):
    return torch.cat([torch.cdist(P[s:s + chunk], S).min(1).values for s in range(0, P.shape[0], chunk)])


A_rows, B_rows, C_acc, D_rows = [], [], {}, []
for sid, root, budgets in JOBS:
    sc = lab.load_scene(os.path.join(root, sid))
    xyz_f, _ = sc["geo"][1]
    P_all = xyz_f.reshape(-1, 3)
    sp0 = lab.space(sc, 1, 1.0, a.voxel, geo=1, K=budgets[0])
    P = sp0["p"].float()
    Aapp = lab.diem_space(sc, sp0, 1024, 1.0)["Z"][:, 3:]
    pos = torch.full((P_all.shape[0],), -1, dtype=torch.long, device=dev)
    pos[sp0["vidx"]] = torch.arange(sp0["vidx"].numel(), device=dev)
    edges = []
    for K in budgets:
        # A: bisection
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        edge, G = em.adaptive_voxel_size(P, C_RATIO * K)
        torch.cuda.synchronize()
        t_ms = 1e3 * (time.perf_counter() - t0)
        target = C_RATIO * K
        A_rows.append(dict(scene=sid, K=K, edge=edge, G=G, target=target, rel_err=G / target - 1, t_ms=t_ms))
        edges.append(edge)
        # B: the space built by the pipeline (avox) and its prior
        spd_base = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=C_RATIO, K=K)
        assert abs(spd_base["voxel"] - edge) < 1e-9, (spd_base["voxel"], edge)
        w = spd_base["wcov"]
        _, inv = torch.unique(torch.floor(P / edge).long(), dim=0, return_inverse=True)
        mass = torch.zeros(int(inv.max()) + 1, device=dev).index_add_(0, inv, w)
        B_rows.append(dict(scene=sid, K=K, finite=bool(torch.isfinite(w).all()), mean=float(w.mean()),
                           voxel_mass_rel_std=float(mass.std() / mass.mean())))
        # C/D: selections
        wq = w * (a.floor + 1.0) ** a.gamma
        spd = lab.diem_space(sc, spd_base, 1024, 1.0)
        m1 = L.quantize(lab, sc, K, wq, emit="medoid", space=spd, seed=0, revive_impl="nosync")[0]
        m2 = L.quantize(lab, sc, K, wq, emit="medoid", space=spd, seed=0, revive_impl="nosync")[0]
        D_rows.append(dict(scene=sid, K=K, kept=int(m1.sum()), identical=bool(torch.equal(m1, m2))))
        if root.endswith("ScanQA_uniform12"):
            spf = lab.space(sc, 1, 1.0, a.voxel, geo=1, K=K)
            mf = L.quantize(lab, sc, K, spf["wcov"] * (a.floor + 1.0) ** a.gamma, emit="medoid",
                            space=lab.diem_space(sc, spf, 1024, 1.0), seed=0, revive_impl="nosync")[0]
            for name, m in (("CoVeR", L.cover_mask(lab, sc, K)), ("DIEM-exact", mf), ("DIEM-exact+dynvox", m1)):
                gi = torch.where(m.reshape(-1))[0]
                loc = pos[gi]
                keep = loc >= 0
                d3 = nn_dist(P, P_all[gi[keep]].float())
                dA = nn_dist(Aapp, Aapp[loc[keep]])
                C_acc.setdefault((name, K), []).append((float(d3.quantile(0.9)), float(d3.max()), float(dA.pow(2).mean())))
    A_rows[-1]["monotone_edge_in_K"] = all(edges[i] >= edges[i + 1] for i in range(len(edges) - 1))
    print(sid, [(r["K"], round(r["edge"], 3), r["G"], round(r["rel_err"], 3)) for r in A_rows[-len(budgets):]], flush=True)

within = [abs(r["rel_err"]) <= 0.10 for r in A_rows]
A_ok = sum(within) >= 0.95 * len(within)
B_ok = all(r["finite"] and abs(r["mean"] - 1) < 1e-4 and r["voxel_mass_rel_std"] < 1e-3 for r in B_rows)
D_ok = all(r["kept"] == r["K"] and r["identical"] for r in D_rows)
summary = {f"{n}@{K}": dict(p90=stt.mean(x[0] for x in v), gap=stt.mean(x[1] for x in v), app=stt.mean(x[2] for x in v))
           for (n, K), v in C_acc.items()}
out = dict(c_ratio=C_RATIO, A=A_rows, B=B_rows, D=D_rows, C=summary,
           checks=dict(A_within10pct=f"{sum(within)}/{len(within)}", A_ok=A_ok, B_ok=B_ok, D_ok=D_ok,
                       A_max_abs_rel_err=max(abs(r["rel_err"]) for r in A_rows),
                       A_monotone=all(r.get("monotone_edge_in_K", True) for r in A_rows),
                       A_mean_ms=stt.mean(r["t_ms"] for r in A_rows),
                       edge_range_m=[min(r["edge"] for r in A_rows), max(r["edge"] for r in A_rows)]))
json.dump(out, open("results/dynvox_check.json", "w"), indent=1)
print("CHECKS", out["checks"])
print("| budget | method | 3D p90 | largest gap | appearance err |")
for k, v in summary.items():
    n, K = k.split("@")
    print(f"| {K} | {n} | {v['p90']:.3f} | {v['gap']:.3f} | {v['app']:.3f} |")
sys.exit(0 if (A_ok and B_ok and D_ok) else 1)
