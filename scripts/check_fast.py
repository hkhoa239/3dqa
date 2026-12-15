"""
Check: the low-latency DIEM-exact + dynamic-voxel selection is bit-identical to the original (accuracy-run) path on
EVERY scene of ScanQA val and SQA3D test at all five CoVeR budgets, and how much faster its selection stage is.

  reference  lab.space(lam=1, avox=0.4, K) -> diem_space(1024) -> diffuse_3d(1) -> r/mean(r) -> quantize(nosync)
             (the code that produced results/emq/diem/xd_*.jsonl)
  fast       lab.space(avox=0.4, K, fast=True) (packed voxel keys) -> diem_space(1024) -> r = 1, r/mean(r) (no
             diffusion: diffuse_3d(1) = 1 exactly) -> quantize(revive_impl="graph_lazy") (e_means_fast, CUDA graphs, lazy revival)
  eager      as fast with revive_impl="fast_eager" (same restructured step without the graph), first 12 scenes

Timing here covers only the stages that differ (space .. selection; geometry and features are shared), median over
scenes, after one warm-up scene. A mismatch is re-tested by running the reference twice (GPU atomics in index_add_
can make the reference itself vary). Exit 1 on any unexplained mismatch. -> results/fast_check.json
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

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
lab.diem_metric(1024)
SETS = [("scanqa", "data/ScanQA/ScanQA_v1.0_val.json", "data/scannetv2/ScanQA_uniform12", (787, 1225, 2012, 3499, 4724)),
        ("sqa", "data/SQA/SQA_test.json", "data/scannetv2/SQA_uniform12", (700, 1487, 2274, 3762, 4899))]


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def fresh(sc):
    return dict(sc, spaces={}, zcache={}, diem_spaces={})


def ref_select(sc, K):
    sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=K)
    spd = lab.diem_space(sc, sp, 1024, 1.0)
    r = torch.ones(sp["vidx"].numel(), device=dev)
    r = em.diffuse_3d(r, sp["p"], a.sigma, a.eta)
    r = r / r.mean().clamp_min(1e-12)
    return L.quantize(lab, sc, K, sp["wcov"] * (a.floor + r).pow(a.gamma), emit="medoid", space=spd, seed=0,
                      revive_impl="nosync")[0]


def fast_select(sc, K, impl="graph_lazy"):
    sp = lab.space(sc, 1, 0.0, a.voxel, avox=0.4, K=K, fast=True)
    spd = lab.diem_space(sc, sp, 1024, 1.0)
    r = torch.ones(sp["vidx"].numel(), device=dev)
    r = r / r.mean().clamp_min(1e-12)
    return L.quantize(lab, sc, K, sp["wcov"] * (a.floor + r).pow(a.gamma), emit="medoid", space=spd, seed=0,
                      revive_impl=impl)[0]


rows, times = [], {}
for ds, js, fr, budgets in SETS:
    scenes = sorted({x["scene_id"] for x in json.load(open(js))})
    scenes = [s for s in scenes if os.path.exists(os.path.join(fr, s))]
    if os.environ.get("CHECK_FAST_LIMIT"):
        scenes = scenes[:int(os.environ["CHECK_FAST_LIMIT"])]
    for si, sid in enumerate(scenes):
        sc = lab.load_scene(os.path.join(fr, sid))
        for K in budgets:
            s0 = sync()
            mr = ref_select(fresh(sc), K)
            s1 = sync()
            mf = fast_select(fresh(sc), K)
            s2 = sync()
            row = dict(ds=ds, scene=sid, K=K, kept=int(mf.sum()), same=bool(torch.equal(mr, mf)))
            if si < 12:
                row["same_eager"] = bool(torch.equal(mr, fast_select(fresh(sc), K, "fast_eager")))
            if not row["same"]:
                mr2 = ref_select(fresh(sc), K)
                row["ref_repeat_same"] = bool(torch.equal(mr, mr2))
                row["fast_eq_ref_repeat"] = bool(torch.equal(mf, mr2))
                row["overlap"] = int((mr & mf).sum())
            rows.append(row)
            if si > 0:
                times.setdefault((ds, K), []).append((1e3 * (s1 - s0), 1e3 * (s2 - s1)))
        print(ds, sid, [(r["K"], r["same"]) for r in rows[-len(budgets):]], flush=True)

n_same = sum(r["same"] for r in rows)
bad = [r for r in rows if not r["same"]]
unexplained = [r for r in bad if r.get("ref_repeat_same", True) and not r.get("fast_eq_ref_repeat", False)]
eager = [r["same_eager"] for r in rows if "same_eager" in r]
summ = {f"{ds}@{K}": dict(ref_ms=st.median(x[0] for x in v), fast_ms=st.median(x[1] for x in v)) for (ds, K), v in times.items()}
out = dict(n=len(rows), identical=n_same, eager_identical=f"{sum(eager)}/{len(eager)}", mismatches=bad,
           unexplained=len(unexplained), all_kept_K=all(r["kept"] == r["K"] for r in rows), timing_stage_ms=summ)
json.dump(out, open("results/fast_check.json" if not os.environ.get("CHECK_FAST_LIMIT") else "/tmp/claude-1002/-mnt-data1-cover/742f2271-dcc3-4d46-bc8a-0c766e1d286b/scratchpad/fast_check_smoke.json", "w"), indent=1)
print(f"IDENTICAL {n_same}/{len(rows)}; eager {out['eager_identical']}; mismatches {len(bad)} (unexplained {len(unexplained)})")
print("| set@K | reference (ms) | fast (ms) |")
for k_, v in summ.items():
    print(f"| {k_} | {v['ref_ms']:.1f} | {v['fast_ms']:.1f} |")
sys.exit(0 if (not unexplained and out["all_kept_K"]) else 1)
