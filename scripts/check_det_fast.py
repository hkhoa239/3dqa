"""
Equivalence and latency of the low-latency deterministic e-means (llava/model/emeans_fused.e_means_det_fast /
select_det_fast) against the evaluated path, quantize(..., det=True) = emeans.e_means(init="fps",
batch_order="interleave", revive_impl="det") + medoids + exact budget, without a focus set.

  synthetic (default): scene-like inputs (planar 3D patches, 10% duplicates, voxel weights, (n, 1027) embedding),
      n in {5200, 6800, 7400}, K at every report budget; selection identical? labels identical? (eager repeat as the
      reference for atomic-order noise), and median selection time of: eager det (reference FPS), eager det with the
      fused FPS, select_det_fast.
  --real: the same on real scenes (needs the model; 3 ScanQA val + 3 SQA3D test scenes), with the space and weights
      of the evaluated variant wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4:det=1.
-> results/det_fast_check{,_real}.json
"""
import json
import os
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REAL = "--real" in sys.argv
sys.path.insert(0, os.path.join(ROOT, "LLaVA-NeXT"))
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402

torch.set_grad_enabled(False)
dev = "cuda"
if REAL:
    sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"]
    import emq_lab as L  # noqa: E402
from llava.model import emeans as em  # noqa: E402
from llava.model import emeans_fused as ef  # noqa: E402

BUDGETS = (700, 787, 1225, 1487, 2012, 2274, 3499, 3762, 4724, 4899)


def scene(n, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    m = int(n * 0.9)
    plane = torch.randint(0, 6, (m,), generator=g, device=dev)
    uv = torch.rand(m, 2, generator=g, device=dev) * 4
    off = torch.rand(6, 3, generator=g, device=dev) * 3
    p = torch.zeros(m, 3, device=dev)
    ax = plane % 3
    for a in range(3):
        s = ax == a
        o = [i for i in range(3) if i != a]
        p[s, o[0]], p[s, o[1]] = uv[s, 0], uv[s, 1]
    p = p + off[plane]
    dup = torch.randint(0, m, (n - m,), generator=g, device=dev)
    p = torch.cat([p, p[dup]])[torch.randperm(n, generator=g, device=dev)]
    w = em.voxel_density_weights(p, 0.3) * 1.1
    pc = p - p.mean(0, keepdim=True)
    pc = pc / pc.pow(2).sum(1).mean().sqrt()
    f = torch.randn(n, 1024, generator=g, device=dev)
    f = (f - f.mean(0)) / (f - f.mean(0)).pow(2).sum(1).mean().sqrt()
    return torch.cat([pc, f], 1), w


def eager_select(Z, K, w):
    C, labels, dist, _ = em.e_means(Z, K, w=w, T=10, revive_impl="det", init="fps", batch_order="interleave")
    reps, _, d = em.cluster_representatives(Z, C, labels, C.shape[0])
    return em.exact_budget(reps, K, w * d), labels


def fast_select(Z, K, w):
    C, labels, dist, _ = ef.e_means_det_fast(Z, K, w=w, T=10)
    reps, _, d = em.cluster_representatives(Z, C, labels, C.shape[0])
    return em.exact_budget(reps, K, w * d), labels


def timed(fn, reps=5):
    fn()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(1000 * (time.perf_counter() - t0))
    return st.median(ts)


def cases():
    if not REAL:
        for n in (5200, 6800, 7400):
            for K in BUDGETS:
                Z, w = scene(n, 7 * n + K)
                yield dict(n=n, K=K), Z, w
        return
    a = L.parse()
    lab = L.Lab(a)
    lab.diem_metric(1024)
    for js, fr, ds in (("data/ScanQA/ScanQA_v1.0_val.json", "data/scannetv2/frames_square", "scanqa"),
                       ("data/SQA/SQA_test.json", "data/scannetv2/SQA_uniform12", "sqa")):
        sids = sorted({x["scene_id"] for x in json.load(open(js))})
        for sid in sids[:: max(1, len(sids) // 3)][:3]:
            fr_ = fr if ds == "sqa" else lab.args.frames_root
            sc = lab.load_scene(os.path.join(fr_, sid))
            for K in ((787, 1225, 2012, 3499, 4724) if ds == "scanqa" else (700, 1487, 2274, 3762, 4899)):
                sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=K)
                spd = lab.diem_space(sc, sp, 1024, 1.0)
                r = torch.ones(spd["vidx"].numel(), device=dev)
                w = spd["wcov"] * (a.floor + r / r.mean()).pow(a.gamma)
                ref = L.quantize(lab, sc, K, w, emit="medoid", space=spd, det=True)[3]
                yield dict(ds=ds, scene=sid, K=K, n=int(spd["vidx"].numel()), ref_is_quantize=bool(
                    torch.equal(ref.sort().values, eager_select(spd["Z"], K, w)[0].sort().values))), spd["Z"], w


recs = []
for meta, Z, w in cases():
    a1, l1 = eager_select(Z, meta["K"], w)
    a2, l2 = eager_select(Z, meta["K"], w)
    ef.uninstall()
    b, lb = fast_select(Z, meta["K"], w)
    r = dict(meta, kept=int(b.numel()), distinct=int(b.unique().numel()),
             eager_repeat_identical=bool(torch.equal(a1.sort().values, a2.sort().values)),
             fast_identical=bool(torch.equal(a1.sort().values, b.sort().values)),
             fast_labels_identical=bool(torch.equal(l1, lb)))
    ef.uninstall()
    r["t_eager_ms"] = timed(lambda: eager_select(Z, meta["K"], w))
    ef.install()
    r["t_eager_fusedfps_ms"] = timed(lambda: eager_select(Z, meta["K"], w))
    ef.uninstall()
    r["t_fast_ms"] = timed(lambda: fast_select(Z, meta["K"], w))
    recs.append(r)
    print(json.dumps(r), flush=True)
out = dict(all_fast_identical=all(r["fast_identical"] for r in recs), all_exact_K=all(r["kept"] == r["distinct"] == r["K"] for r in recs),
           all_eager_repeat_identical=all(r["eager_repeat_identical"] for r in recs), cases=recs)
json.dump(out, open(f"results/det_fast_check{'_real' if REAL else ''}.json", "w"), indent=1)
print("\nselection identical (fast vs eager):", out["all_fast_identical"], "| exact K:", out["all_exact_K"],
      "| eager repeat identical:", out["all_eager_repeat_identical"])
for K in BUDGETS:
    x = [r for r in recs if r["K"] == K]
    if x:
        print(f"K={K}: eager {st.median(r['t_eager_ms'] for r in x):.1f} | eager+fused FPS "
              f"{st.median(r['t_eager_fusedfps_ms'] for r in x):.1f} | fast {st.median(r['t_fast_ms'] for r in x):.1f} ms")
