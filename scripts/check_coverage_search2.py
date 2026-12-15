"""
Label-free candidate search, round 2 (allocation-law levers: voxel skeleton anc, D^s seeding + r-power rp): which DIEM-exact configuration closes CoVeR's 3D-coverage advantage
while keeping DIEM's appearance advantage? Same 12 ScanQA scenes and 9/14/23% budgets as scripts/check_coverage.py.

Candidates (all inside DIEM's e-means, sync-free revival, seed 0, question-free):
  lam in {1, 0.5, 0.25}  (z = [p/sigma_p ; sqrt(lam) f/sigma_D])  x  tilt in {none, t=2 regions, t=2 geometric regions}
Pre-declared rule (fixed before running):
  admissible = 3D p90 <= CoVeR's AND appearance error <= CoVeR's, averaged over scenes, at EVERY budget;
  pick the admissible config with the lowest mean over budgets of (p90/p90_CoVeR + app/app_CoVeR)/2;
  if none is admissible, pick the config with the lowest worst-case (over budgets and the two proxies) ratio.
-> results/coverage_search.json
"""
import itertools
import json
import os
import statistics as stt
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402
import emq_lab as L  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
lab.diem_metric(1024)
prev = json.load(open("results/coverage_check.json"))
scenes = prev["scenes"]
BUDGETS = (787, 1225, 2012)
CONFIGS = [dict(lam=1.0, tilt=0.0, tg=False, anc=x, rp=0.0) for x in (0.2, 0.4)] + [dict(lam=1.0, tilt=0.0, tg=False, anc=0.0, rp=x) for x in (2.0, 4.0)]


def nn_dist(P, S, chunk=4096):
    return torch.cat([torch.cdist(P[s:s + chunk], S).min(1).values for s in range(0, P.shape[0], chunk)])


acc = {}       # (cfg_idx | "CoVeR", K) -> list of (p90, app, gap)
for sid in scenes:
    sc = lab.load_scene(os.path.join("data/scannetv2/ScanQA_uniform12", sid))
    xyz_f, _ = sc["geo"][1]
    P_all = xyz_f.reshape(-1, 3)
    sp0 = lab.space(sc, 1, 1.0, a.voxel, geo=1, K=787)
    P = sp0["p"].float()
    A = lab.diem_space(sc, sp0, 1024, 1.0)["Z"][:, 3:]           # reference appearance metric (exact, standardized)
    pos = torch.full((P_all.shape[0],), -1, dtype=torch.long, device=dev)
    pos[sp0["vidx"]] = torch.arange(sp0["vidx"].numel(), device=dev)

    def score(m):
        gi = torch.where(m.reshape(-1))[0]
        loc = pos[gi]
        keep = loc >= 0
        d3 = nn_dist(P, P_all[gi[keep]].float())
        dA = nn_dist(A, A[loc[keep]])
        return float(d3.quantile(0.9)), float(dA.pow(2).mean()), float(d3.max())

    for K in BUDGETS:
        acc.setdefault(("CoVeR", K), []).append(score(L.cover_mask(lab, sc, K)))
        for ci, c in enumerate(CONFIGS):
            spK = lab.space(sc, 1, c["lam"], a.voxel, geo=1, K=K)
            spd = lab.diem_space(sc, spK, 1024, c["lam"])
            w = spK["wcov"] * (a.floor + 1.0) ** a.gamma
            m = L.quantize(lab, sc, K, w, emit="medoid", space=spd, seed=0, revive_impl="nosync",
                           tilt=c["tilt"], tilt_geo=c["tg"], anchor=c["anc"], anchor_kind="vox", seedpow=c["rp"])[0]
            assert int(m.sum()) == K
            acc.setdefault((ci, K), []).append(score(m))
    print(sid, "done", flush=True)

mean = {k: tuple(stt.mean(x[i] for x in v) for i in range(3)) for k, v in acc.items()}
table, admissible = [], []
for ci, c in enumerate(CONFIGS):
    ratios, ok = [], True
    for K in BUDGETS:
        cp, ca, _ = mean[("CoVeR", K)]
        p, ap, g = mean[(ci, K)]
        ratios.append((p / cp, ap / ca))
        ok &= p <= cp and ap <= ca
    obj = stt.mean((rp + ra) / 2 for rp, ra in ratios)
    worst = max(max(rp, ra) for rp, ra in ratios)
    table.append(dict(cfg=c, admissible=ok, mean_ratio=obj, worst_ratio=worst,
                      per_budget={K: dict(p90=mean[(ci, K)][0], app=mean[(ci, K)][1], gap=mean[(ci, K)][2]) for K in BUDGETS}))
    if ok:
        admissible.append(ci)
choice = min(admissible, key=lambda i: table[i]["mean_ratio"]) if admissible else min(range(len(CONFIGS)), key=lambda i: table[i]["worst_ratio"])
res = dict(scenes=scenes, cover={K: dict(p90=mean[("CoVeR", K)][0], app=mean[("CoVeR", K)][1], gap=mean[("CoVeR", K)][2]) for K in BUDGETS},
           table=table, admissible=[CONFIGS[i] for i in admissible], choice=CONFIGS[choice],
           rule="admissible: p90<=CoVeR and app<=CoVeR at every budget; pick min mean ratio; else min worst ratio")
json.dump(res, open("results/coverage_search2.json", "w"), indent=1)
print("| config | 9%: 3D p90 / app / gap | 14%: 3D p90 / app / gap | 23%: 3D p90 / app / gap | admissible | mean ratio | worst ratio |")
print("|---|---|---|---|---|---|---|")
row = lambda d: " | ".join(f"{d[K]['p90']:.3f} / {d[K]['app']:.3f} / {d[K]['gap']:.3f}" for K in BUDGETS)
print(f"| CoVeR | {row(res['cover'])} | – | 1 | 1 |")
for t in table:
    c = t["cfg"]
    name = f"anc={c['anc']:g}, rp={c['rp']:g}, tilt={c['tilt']:g}"
    print(f"| {name} | {row(t['per_budget'])} | {'yes' if t['admissible'] else 'no'} | {t['mean_ratio']:.3f} | {t['worst_ratio']:.3f} |")
print("CHOICE", res["choice"], "admissible:", res["admissible"])
