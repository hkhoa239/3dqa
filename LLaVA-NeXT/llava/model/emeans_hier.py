"""
Hierarchical e-means with budget water-filling (variant hier=rho of scripts/emq_lab.py; math: docs/hier_math.md).

Level 1 (regions): the scene's valid tokens are partitioned into R compact 3D regions,
    hreg="em"  : deterministic weighted e-means on the 3D block of z (R = round(rho * K) centres), or
    hreg="vox" : the occupied voxels of the budget-matched coverage prior (ablation).
Allocation: every region gets k_g >= 1 tokens, sum_g k_g = K, k_g <= n_g, minimizing the high-resolution distortion
model  F(k) = sum_g D_g k_g^(-2/d),  D_g = sum_{i in g} w_i ||z_i - mu_g||^2  (the region's one-centre distortion).
F is separable and convex in k, so taking the K - R largest marginal gains D_g (j^(-2/d) - (j+1)^(-2/d)) is exactly
optimal over the integers (Prop. H2); one stable sort, no rounding heuristic.
Level 2 (within regions, batched over all regions): weighted farthest-point initialization in z, T2 weighted Lloyd
steps, one medoid per non-empty cluster, and a top-up by largest w * d^2 inside the region, so each region emits
exactly k_g distinct tokens and the selection has exactly K (Prop. H3).
Coverage: every region keeps at least one of its tokens, so the 3D covering radius of the selection is at most the
largest region diameter (Prop. H1). Fully deterministic (lowest-index tie-breaking, stable sorts).
"""
import torch

from llava.model import emeans as em
from llava.model import emeans_fused as ef


def regions_em(Z, w, R, T=10, seed=None):
    """level 1: weighted e-means on the 3D block of z; returns contiguous labels (n,) and R_eff.
    seed=None: deterministic e-means (FPS init, interleaved batches, deterministic revival);
    seed=s: e-means as in the main method (weighted random initialization, shuffled batches, sync-free random revival;
    emeans.e_means_fast, bit-identical to e_means(..., revive_impl="nosync"))"""
    X3 = Z[:, :3].contiguous().float()
    if seed is None:
        _, labels, _, _ = ef.e_means_det_fast(X3, R, w=w, T=T)
    else:
        _, labels, _, _ = em.e_means_fast(X3, R, w=w, T=T, seed=int(seed), graph=True, lazy=True)
    uniq, lab = torch.unique(labels, return_inverse=True)      # drop centres that own no token
    return lab, int(uniq.numel())


def regions_vox(P, edge):
    """level 1 (ablation): the occupied voxels of edge `edge` (metres) on the 3D points P"""
    _, lab = torch.unique(torch.floor(P.float() / edge).long(), dim=0, return_inverse=True)
    return lab, int(lab.max()) + 1


def one_centre_distortion(Z, w, lab, R):
    W = torch.zeros(R, device=Z.device).index_add_(0, lab, w)
    S = torch.zeros(R, Z.shape[1], device=Z.device).index_add_(0, lab, w[:, None] * Z)
    mu = S / W.clamp_min(1e-20)[:, None]
    D = torch.zeros(R, device=Z.device).index_add_(0, lab, w * ((Z - mu[lab]) ** 2).sum(1))
    n_g = torch.bincount(lab, minlength=R)
    return D, n_g


def allocate(D, n_g, K, d=2.0):
    """exact minimizer of sum_g D_g k_g^(-2/d) over integers 1 <= k_g <= n_g, sum k_g = K (Prop. H2): k_g = 1, then
    the K - R largest marginal gains D_g (j^(-2/d) - (j+1)^(-2/d)), j = 1..n_g - 1 (decreasing in j, so the chosen
    gains of each region form a prefix). Ties: stable sort by (gain desc, region asc, j asc)."""
    R = D.numel()
    m = K - R
    assert m >= 0 and int(n_g.sum()) >= K, (R, K, int(n_g.sum()))
    k = torch.ones(R, dtype=torch.long, device=D.device)
    if m == 0:
        return k
    cnt = (n_g - 1).clamp_min(0)
    g = torch.repeat_interleave(torch.arange(R, device=D.device), cnt)
    start = torch.cumsum(cnt, 0) - cnt
    j = (torch.arange(g.numel(), device=D.device) - start[g] + 1).double()
    e = -2.0 / d
    gain = D[g].double() * (j.pow(e) - (j + 1).pow(e))
    order = torch.sort(-gain, stable=True).indices[:m]         # stable: equal gains keep (region, j) order
    k += torch.bincount(g[order], minlength=R)
    return k


def level2(Z, w, lab, R, k, T2=5, seed=None):
    """batched within-region weighted k-medoids: initialization (seed=None: weighted farthest-point in z; seed=s: k_g
    members drawn without replacement with probability proportional to w, by Gumbel-top-k keys), T2 weighted Lloyd
    steps, medoids, top-up to exactly k_g distinct members per region. Returns the selected token indices (sum k)."""
    dev = Z.device
    n = Z.shape[0]
    order = torch.sort(lab, stable=True).indices
    n_g = torch.bincount(lab, minlength=R)
    nmax = int(n_g.max())
    start = torch.cumsum(n_g, 0) - n_g
    slot = torch.arange(n, device=dev) - start[lab[order]]
    idx = torch.full((R, nmax), -1, dtype=torch.long, device=dev)
    idx[lab[order], slot] = order
    M = idx >= 0
    Zg = Z[idx.clamp_min(0)] * M[..., None]                     # (R, nmax, d)
    wg = w[idx.clamp_min(0)] * M
    kmax = int(k.max())
    A = torch.arange(kmax, device=dev)[None, :] < k[:, None]    # active centre slots
    ar = torch.arange(R, device=dev)
    if seed is None:
        # weighted farthest-point initialization within each region, in z
        mu = (wg[..., None] * Zg).sum(1) / wg.sum(1).clamp_min(1e-20)[:, None]
        d0 = ((Zg - mu[:, None]) ** 2).sum(-1).masked_fill(~M, float("inf"))
        cur = d0.argmin(1)
        C = torch.zeros(R, kmax, Z.shape[1], device=dev)
        Dmin = torch.full((R, nmax), float("inf"), device=dev)
        for jj in range(kmax):
            C[:, jj] = Zg[ar, cur]
            Dmin = torch.minimum(Dmin, ((Zg - Zg[ar, cur][:, None]) ** 2).sum(-1))
            score = (wg * Dmin).masked_fill(~M, -float("inf"))
            cur = score.argmax(1)
    else:
        # weighted sampling without replacement per region: the k largest Gumbel-perturbed log-weights (Gumbel-top-k,
        # the same law as sequential sampling proportional to w); a generator stream distinct from level 1
        g = torch.Generator(device=dev).manual_seed(int(seed) + 7919)
        u = torch.rand((R, nmax), generator=g, device=dev).clamp(1e-12, 1.0 - 1e-7)
        key = torch.where(M & (wg > 0), torch.log(wg.clamp_min(1e-30)) - torch.log(-torch.log(u)),
                          torch.full_like(wg, -float("inf")))
        pick = torch.argsort(key, dim=1, descending=True)[:, :kmax]
        C = Zg[ar[:, None], pick]
    zz = (Zg * Zg).sum(-1)

    def assign(Cc):
        dist = (zz[..., None] - 2 * torch.bmm(Zg, Cc.transpose(1, 2)) + (Cc * Cc).sum(-1)[:, None, :]).clamp_min(0)
        dist = dist.masked_fill(~A[:, None, :], float("inf"))
        return dist.min(-1)

    for _ in range(T2):
        dmin, a = assign(C)
        oh = torch.nn.functional.one_hot(a, kmax).float() * wg[..., None]          # (R, nmax, kmax)
        Wk = oh.sum(1)
        Sk = torch.bmm(oh.transpose(1, 2), Zg)
        C = torch.where((Wk > 0)[..., None], Sk / Wk.clamp_min(1e-20)[..., None], C)
    dmin, a = assign(C)
    # medoid of each non-empty active cluster: the member nearest its centre (lowest slot on ties)
    big = torch.full((R, nmax, kmax), float("inf"), device=dev)
    big.scatter_(2, a[..., None], dmin[..., None])
    big = big.masked_fill(~M[..., None], float("inf"))
    best, med = big.min(1)                                                          # (R, kmax)
    ok = torch.isfinite(best) & A
    chosen = torch.zeros(R, nmax, dtype=torch.bool, device=dev)
    chosen[ar[:, None].expand_as(med)[ok], med[ok]] = True
    # top-up inside each region to exactly k_g, by largest w * d^2 among members not chosen
    deficit = k - chosen.sum(1)
    score = (wg * dmin).masked_fill(~M | chosen, -float("inf"))
    rank = torch.argsort(torch.argsort(-score, dim=1, stable=True), dim=1)
    chosen |= (rank < deficit[:, None]) & M & ~chosen
    sel = idx[chosen]
    assert sel.numel() == int(k.sum()) and int(sel.unique().numel()) == sel.numel(), (sel.numel(), int(k.sum()))
    return sel


@torch.no_grad()
def hier_select(Z, w, K, rho=0.4, d=2.0, hreg="em", P=None, edge=None, T1=10, T2=5, diag=False, seed=None):
    """exactly K token indices (local, into Z); Z (n, 3 + r) joint embedding (3D block first), w (n,) >= 0.
    seed=None: fully deterministic; seed=s: seeded level-1 e-means and level-2 initialization (the main method's
    convention; results reported as mean +- std over seeds)"""
    Z = Z.float()
    w = w.float().clamp_min(0)
    n = Z.shape[0]
    if K >= n:
        return (torch.arange(n, device=Z.device), {}) if diag else torch.arange(n, device=Z.device)
    if hreg == "vox":
        lab, R = regions_vox(P, edge)
    else:
        R0 = int(min(max(1, round(rho * K)), K, int((w > 0).sum())))
        lab, R = regions_em(Z, w, R0, T=T1, seed=seed)
    if R > K:                       # cannot keep one per region; merge by keeping the K heaviest regions' labels
        raise ValueError(f"{R} regions for a budget of {K}")
    D, n_g = one_centre_distortion(Z, w, lab, R)
    k = allocate(D, n_g, K, d)
    sel = level2(Z, w, lab, R, k, T2, seed=seed)
    if not diag:
        return sel
    info = dict(R=R, k_mean=float(k.float().mean()), k_max=int(k.max()), k_one=float((k == 1).float().mean()),
                n_g_max=int(n_g.max()))
    if P is not None:               # Prop. H1: covering radius <= largest region diameter (3D, metres)
        Pf = P.float()
        diam = torch.zeros(R, device=Z.device)
        for r0 in range(0, R, 256):
            r1 = min(R, r0 + 256)
            for r in range(r0, r1):
                q = Pf[lab == r]
                if q.shape[0] > 1:
                    diam[r] = torch.cdist(q, q).max()
        info["max_region_diam_m"] = float(diam.max())
    return sel, info
