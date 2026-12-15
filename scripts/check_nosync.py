"""
[DIEM speed] checks for e-means' sync-free revival (emeans._revive_nosync) against the original (_revive).
Model-free part (synthetic data): semantics of one revival, no-op when nothing is dead, donor law, zero host syncs,
determinism, speed and objective of full e-means runs. Results -> results/nosync_check.json.
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "LLaVA-NeXT"))
import torch  # noqa: E402
from llava.model import emeans as em  # noqa: E402

torch.set_grad_enabled(False)
dev = "cuda"
out = {}


def make_state(k, d, n_dead, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    N = torch.rand(k, generator=g, device=dev) + 1.0
    dead = torch.randperm(k, generator=g, device=dev)[:n_dead]
    N[dead] = 1e-4
    C = torch.randn(k, d, generator=g, device=dev)
    E = torch.rand(k, generator=g, device=dev) * N
    return em.EMeansState(N.clone(), C * N[:, None], E.clone()), dead


# ---- 1. semantics of one revival
sem = []
for (k, d, n_dead, seed) in [(50, 8, 5, 0), (50, 8, 30, 1), (300, 131, 40, 2), (1225, 131, 600, 3), (10, 4, 9, 4)]:
    st, _ = make_state(k, d, n_dead, seed)
    N0, E0, C0 = st.N.clone(), st.E.clone(), st.C.clone()
    thr = 0.1 * N0.mean()
    dead_set = torch.where(N0 < thr)[0]
    live_set = torch.where(N0 >= thr)[0]
    nd = min(dead_set.numel(), live_set.numel())
    gen = torch.Generator(device=dev).manual_seed(seed)
    em._revive_nosync(st, 0.1, 0.25, gen, None, by="E")
    changedN = torch.where(st.N != N0)[0]
    exp_dead = dead_set[:nd]
    dead_changed = torch.isin(exp_dead, changedN).all().item() if nd else True
    donors = changedN[~torch.isin(changedN, exp_dead)]
    ok = dict(k=k, nd=nd, n_changed=int(changedN.numel()), expected_changed=2 * nd,
              lowest_index_dead_revived=bool(dead_changed),
              donors_are_live=bool(torch.isin(donors, live_set).all()) if nd else True,
              untouched_exact=bool(torch.equal(st.N[~torch.isin(torch.arange(k, device=dev), changedN)],
                                               N0[~torch.isin(torch.arange(k, device=dev), changedN)])))
    if nd:
        # pair each revived dead slot with its donor via the symmetric split: C_dead + C_donor = 2 C_old(donor)
        Cn = st.C
        mids = (Cn[exp_dead][:, None, :] + Cn[donors][None, :, :]) / 2
        err = (mids - C0[donors][None, :, :]).norm(dim=-1)
        match = err.argmin(1)
        ok["split_symmetric_max_err"] = float(err.min(1).values.max())
        ok["donor_matched_once"] = bool(torch.unique(match).numel() == nd)
        dn = donors[match]
        ok["half_mass"] = bool(torch.allclose(st.N[exp_dead], N0[dn] / 2) and torch.allclose(st.N[dn], N0[dn] / 2))
        ok["quarter_E"] = bool(torch.allclose(st.E[exp_dead], E0[dn] / 4) and torch.allclose(st.E[dn], E0[dn] / 4))
        rad = (E0[dn] / N0[dn]).clamp_min(1e-12).sqrt()
        ok["step_len_rel_err"] = float(((Cn[exp_dead] - C0[dn]).norm(dim=1) / (0.25 * rad) - 1).abs().max())
    sem.append(ok)
out["1_semantics"] = sem
print("1", sem, flush=True)

# ---- 2. no-op when nothing is dead
st, _ = make_state(64, 16, 0, 9)
N0, S0, E0 = st.N.clone(), st.S.clone(), st.E.clone()
em._revive_nosync(st, 0.1, 0.25, torch.Generator(device=dev).manual_seed(0), None)
out["2_noop_exact"] = bool(torch.equal(st.N, N0) and torch.equal(st.S, S0) and torch.equal(st.E, E0))
print("2", out["2_noop_exact"], flush=True)

# ---- 3. donor law: Gumbel-top-k vs torch.multinomial without replacement (first two draws)
score = torch.tensor([5.0, 1.0, 3.0, 0.5, 2.0], device=dev)
M = 20000
g1 = torch.Generator(device=dev).manual_seed(1)
g2 = torch.Generator(device=dev).manual_seed(2)
pairs_g, pairs_m = torch.zeros(5, 5), torch.zeros(5, 5)
u = torch.rand(M, 5, generator=g1, device=dev).clamp(1e-12, 1 - 1e-7)
ordg = torch.argsort(torch.log(score)[None] - torch.log(-torch.log(u)), dim=1, descending=True)[:, :2].cpu()
ordm = torch.stack([torch.multinomial(score / score.sum(), 2, replacement=False, generator=g2) for _ in range(M)]).cpu()
for a_, b_ in ordg.tolist():
    pairs_g[a_, b_] += 1
for a_, b_ in ordm.tolist():
    pairs_m[a_, b_] += 1
p = score.cpu() / score.sum().cpu()
exact = torch.zeros(5, 5)
for i in range(5):
    for j in range(5):
        if i != j:
            exact[i, j] = p[i] * p[j] / (1 - p[i])
tv_g = 0.5 * (pairs_g / M - exact).abs().sum().item()
tv_m = 0.5 * (pairs_m / M - exact).abs().sum().item()
out["3_donor_law_TV_to_exact"] = dict(gumbel=tv_g, multinomial=tv_m, n=M)
print("3", out["3_donor_law_TV_to_exact"], flush=True)

# ---- 4. zero host syncs inside _revive_nosync
st, _ = make_state(1225, 131, 300, 5)
gen = torch.Generator(device=dev).manual_seed(0)
torch.cuda.synchronize()
torch.cuda.set_sync_debug_mode("error")
try:
    em._revive_nosync(st, 0.1, 0.25, gen, None)
    out["4_no_sync"] = True
except RuntimeError as e:
    out["4_no_sync"] = f"sync: {e}"
finally:
    torch.cuda.set_sync_debug_mode("default")
st2, _ = make_state(1225, 131, 300, 5)
torch.cuda.set_sync_debug_mode("error")
try:
    em._revive(st2, 0.1, 0.25, torch.Generator(device=dev).manual_seed(0), None)
    out["4_original_syncs"] = False
except RuntimeError:
    out["4_original_syncs"] = True
finally:
    torch.cuda.set_sync_debug_mode("default")
print("4", out["4_no_sync"], "original syncs:", out["4_original_syncs"], flush=True)


# ---- 5/6. full e-means: determinism, speed, objective (clustered synthetic data, realistic sizes)
def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def data(n, d, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    centers = torch.randn(400, d, generator=g, device=dev) * 3
    lab_ = torch.randint(0, 400, (n,), generator=g, device=dev)
    X = centers[lab_] + torch.randn(n, d, generator=g, device=dev) * torch.rand(400, generator=g, device=dev)[lab_][:, None]
    w = torch.rand(n, generator=g, device=dev) + 0.1
    return X, w


def J(X, w, C):
    lab_, dist = em._assign(X, C)
    return float((w * dist).sum() / w.sum())


rows = []
for K in (700, 787, 1225, 1487, 2012, 2274, 3499, 3762, 4724, 4899):
    X, w = data(7000, 131, K)
    res = {}
    for impl in ("sync", "nosync"):
        em.e_means(X, K, w=w, T=10, seed=0, revive_impl=impl)
        ts, js = [], []
        for s in range(5):
            t0 = sync()
            C, _, _, _ = em.e_means(X, K, w=w, T=10, seed=s, revive_impl=impl)
            ts.append(1e3 * (sync() - t0))
            js.append(J(X, w, C))
        res[impl] = dict(ms_median=sorted(ts)[2], J_mean=sum(js) / len(js), J_min=min(js), J_max=max(js))
    C1 = em.e_means(X, K, w=w, T=10, seed=3, revive_impl="nosync")[0]
    C2 = em.e_means(X, K, w=w, T=10, seed=3, revive_impl="nosync")[0]
    res["deterministic"] = bool(torch.equal(C1, C2))
    res["K"] = K
    rows.append(res)
    print("5/6", res, flush=True)
out["5_6_full_runs"] = rows
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "results", "nosync_check.json"), "w"), indent=1)
print("WROTE results/nosync_check.json", flush=True)
