"""
Check of deterministic e-means (det=1) after the interleaved-batch fix (emeans.py: batch s = positions = s mod steps over
all n tokens; before, only positions < steps*B were used, so the last n mod B tokens, the end of the last view, never
entered the mini-batch updates).

  1. unit test (no model): the interleaved batches partition [0, n), sizes in {floor, ceil}(n/steps), and every batch
     takes floor or ceil of n_v/steps tokens from each view (synthetic view-major layouts)
  2. real scenes (3 ScanQA dev + 3 SQA3D val, no labels used), budgets 787 / 2274, configs beta = 0 and beta = 0.25:
     - fixed det: exactly K distinct tokens; repeat-identical; seed-independent (seed 0 vs 1)
     - old det (truncated batches, emulated by passing the old batch list) vs fixed det vs random seeds 0/1/2:
       share of the last view among kept tokens vs its share of valid tokens, and the weighted medoid objective
       J_med(S) = sum_i w_i min_{s in S} ||z_i - z_s||^2 (all tokens, and the never-visited tail only)
     - selection time (median of 5 after warm-up), det vs random
-> results/det_check.json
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
out = {}

# ---------------------------------------------------------------- 1. unit test
ok_unit = True
g = torch.Generator().manual_seed(0)
for trial in range(200):
    V = 12
    nv = (torch.randint(300, 700, (V,), generator=g)).tolist()
    n = sum(nv)
    k = int(torch.randint(500, 2500, (1,), generator=g))
    B = em.batch_law(n, k, 10)
    steps = max(1, n // B)
    bat = [torch.arange(s, n, steps) for s in range(steps)]
    allidx = torch.cat(bat).sort().values
    ok_unit &= bool(torch.equal(allidx, torch.arange(n)))
    sizes = {int(b.numel()) for b in bat}
    ok_unit &= sizes <= {n // steps, -(-n // steps)}
    view = torch.repeat_interleave(torch.arange(V), torch.tensor(nv))
    for b in bat:
        cnt = torch.bincount(view[b], minlength=V)
        for v in range(V):
            ok_unit &= nv[v] // steps <= int(cnt[v]) <= -(-nv[v] // steps)
out["unit_partition_and_view_stratification"] = ok_unit
print("unit test (200 random layouts): partition + view stratification ->", ok_unit, flush=True)

# ---------------------------------------------------------------- 2. real scenes
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
lab.diem_metric(1024)
sg = lab.siglip()


def weights(sp):
    r = torch.ones(sp["vidx"].numel(), device=dev)
    r = r / r.mean()
    return sp["wcov"] * (a.floor + r).pow(a.gamma)


def jmed(Z, w, reps, sub=None):
    Zs = Z[reps]
    d = torch.cat([torch.cdist(Z[i:i + 4096], Zs).pow(2).min(1).values for i in range(0, Z.shape[0], 4096)])
    if sub is not None:
        return float((w[sub] * d[sub]).sum() / w[sub].sum())
    return float((w * d).sum() / w.sum())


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


SPL = [("scanqadev", "data/ScanQA/ScanQA_dev.json", "data/scannetv2/ScanQA_dev12"),
       ("sqaval", "data/SQA/SQA_val_dev.json", "data/scannetv2/SQA_uniform12")]
recs = []
for split, js, fr in SPL:
    anns = json.load(open(js))
    by = {}
    for x in anns:
        by.setdefault(x["scene_id"], []).append(x)
    scenes = [s for s in sorted(by) if os.path.exists(os.path.join(fr, s))]
    scenes = scenes[:: max(1, len(scenes) // 3)][:3]
    for sid in scenes:
        sc = lab.load_scene(os.path.join(fr, sid))
        x = by[sid][0]
        sit, bare = (x.get("situation") or "").strip(), x["question"].strip()
        q = (sit + a.sit_join + bare) if sit else bare
        dense = sg.dense_from_llava(sc["vt"]).reshape(-1, 1152)
        tq = sg.text(q)
        for K in (787, 2274):
            for beta in (0.0, 0.25):
                nf = int(round(beta * K))
                sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=K - nf)
                spd = lab.diem_space(sc, sp, 1024, 1.0)
                Z, w, n = spd["Z"], weights(spd), spd["vidx"].numel()
                view = spd["vidx"] // L.NTOK
                fi = (dense[spd["vidx"]] @ tq).topk(nf).indices if nf else None
                kw = dict(emit="medoid", space=spd, anchor=1.0 if nf else 0.0, anchor_kind="idx", anchor_idx=fi)

                def sel(space=spd, det=True, seed=0, rv="nosync"):
                    kk = dict(kw, space=space)
                    return L.quantize(lab, sc, K, w, seed=seed, det=det, revive_impl=rv, **kk)[3]

                fixed, t_det = timed(lambda: sel())
                rep2 = sel()
                seed1 = sel(seed=1)
                # old behaviour: the truncated interleaved batch list, passed explicitly (same B, steps, schedule)
                kfree = K - nf
                B = em.batch_law(n, kfree, a.T)
                steps = max(1, n // B)
                old_b = [torch.arange(s_, steps * B, steps, device=dev) for s_ in range(steps)]
                tail = torch.arange(steps * B, n, device=dev)
                sp_old = dict(spd, batches=old_b)
                old = sel(space=sp_old)
                rnd = [sel(det=False, seed=s) for s in (0, 1, 2)]
                _, t_rnd = timed(lambda: sel(det=False, seed=0))
                last = int(view.max())
                share_valid = float((view == last).float().mean())

                def lastshare(r):
                    return float((view[r] == last).float().mean())

                rec = dict(split=split, scene=sid, K=K, beta=beta, n=n, B=B, steps=steps, tail=int(tail.numel()),
                           tail_views=sorted(set(view[tail].tolist())),
                           kept=int(fixed.numel()), distinct=int(fixed.unique().numel()),
                           repeat_identical=bool(torch.equal(fixed.sort().values, rep2.sort().values)),
                           seed_independent=bool(torch.equal(fixed.sort().values, seed1.sort().values)),
                           last_view_share_valid=share_valid,
                           last_view_share=dict(old=lastshare(old), fixed=lastshare(fixed),
                                                random=st.mean(lastshare(r) for r in rnd)),
                           jmed=dict(old=jmed(Z, w, old), fixed=jmed(Z, w, fixed), random=[jmed(Z, w, r) for r in rnd]),
                           jmed_tail=dict(old=jmed(Z, w, old, tail) if tail.numel() else None,
                                          fixed=jmed(Z, w, fixed, tail) if tail.numel() else None,
                                          random=[jmed(Z, w, r, tail) for r in rnd] if tail.numel() else None),
                           overlap_old_fixed=float(len(set(old.tolist()) & set(fixed.tolist())) / K),
                           t_sel_ms=dict(det=t_det, random=t_rnd))
                recs.append(rec)
                print(json.dumps(rec), flush=True)
out["scenes"] = recs
out["all_exact_K"] = all(r["kept"] == r["K"] == r["distinct"] for r in recs)
out["all_repeat_identical"] = all(r["repeat_identical"] for r in recs)
out["all_seed_independent"] = all(r["seed_independent"] for r in recs)
json.dump(out, open("results/det_check.json", "w"), indent=1)
print("\nexact K:", out["all_exact_K"], "repeat-identical:", out["all_repeat_identical"],
      "seed-independent:", out["all_seed_independent"])
print("| split | K | beta | tail | last view: valid / old / fixed / random | J_med old / fixed / random mean | "
      "J_med tail old / fixed / random | t_sel det / random (ms) |\n|---|---|---|---|---|---|---|---|")
for r in recs:
    s, j, jt = r["last_view_share"], r["jmed"], r["jmed_tail"]
    jtt = (f"{jt['old']:.4f} / {jt['fixed']:.4f} / {st.mean(jt['random']):.4f}" if jt["old"] is not None else "-")
    print(f"| {r['split']} {r['scene']} | {r['K']} | {r['beta']} | {r['tail']} | {r['last_view_share_valid']:.3f} / "
          f"{s['old']:.3f} / {s['fixed']:.3f} / {s['random']:.3f} | {j['old']:.4f} / {j['fixed']:.4f} / "
          f"{st.mean(j['random']):.4f} | {jtt} | {r['t_sel_ms']['det']:.1f} / {r['t_sel_ms']['random']:.1f} |")
