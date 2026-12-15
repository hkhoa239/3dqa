"""
Bit-identity and speed of the fused farthest-point initialization (llava/model/emeans_fused.py) against
emeans._fps_init, on synthetic scene-like inputs with the real memory layout (P = Z[:, :3] of an (n, 1027) embedding),
duplicated 3D points (exact distance ties, as from depth-hole filling), voxel-density weights (exact weight ties within a
voxel), with and without frozen centres; n in {5200, 6800, 7400, 8748}, K at every budget used in the report.
-> results/fps_fused_check.json
"""
import json
import os
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "LLaVA-NeXT"))
os.chdir(ROOT)
import torch  # noqa: E402
from llava.model import emeans as em  # noqa: E402
from llava.model import emeans_fused as ef  # noqa: E402

torch.set_grad_enabled(False)
dev = "cuda"


def scene(n, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    # points on a few planar patches (floor, walls, furniture), metres; 10% exact duplicates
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
    Z = torch.cat([pc, torch.randn(n, 1024, generator=g, device=dev) / 32], 1)
    return Z, w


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


recs, ok_all = [], True
for n in (5200, 6800, 7400, 8748):
    for K in (700, 787, 1225, 1487, 2012, 2274, 3499, 4899):
        for frz in (0, 1):
            for seed in (0, 1):
                Z, w = scene(n, 1000 * n + K + seed)
                P = Z[:, :3]
                Fx = None
                kk = K
                if frz:
                    nf = int(round(0.25 * K))
                    fi = torch.randperm(n, generator=torch.Generator(device=dev).manual_seed(seed), device=dev)[:nf]
                    Fx = Z[fi][:, :3]
                    kk = K - nf
                a = ef._REF(P, kk, w, Fx)
                b = ef.fps_init_fused(P, kk, w, Fx)
                same = bool(torch.equal(a, b))
                ok_all &= same
                r = dict(n=n, K=K, frozen=frz, seed=seed, k=kk, identical=same)
                if not same:
                    r["first_diff"] = int((a != b).nonzero()[0])
                if seed == 0:
                    r["t_ref_ms"] = timed(lambda: ef._REF(P, kk, w, Fx))
                    r["t_fused_ms"] = timed(lambda: ef.fps_init_fused(P, kk, w, Fx))
                recs.append(r)
                print(json.dumps(r), flush=True)
json.dump(dict(all_identical=ok_all, n_cases=len(recs), cases=recs), open("results/fps_fused_check.json", "w"), indent=1)
print("\nALL IDENTICAL:", ok_all, f"({len(recs)} cases)")
for K in (700, 787, 1225, 1487, 2012, 2274, 3499, 4899):
    x = [r for r in recs if r["K"] == K and "t_ref_ms" in r]
    print(f"K={K}: ref {st.median(r['t_ref_ms'] for r in x):.1f} ms, fused {st.median(r['t_fused_ms'] for r in x):.2f} ms")
