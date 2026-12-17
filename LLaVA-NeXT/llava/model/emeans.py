"""
[EMQ] e-means for visual tokens.

e-means (Bessa et al., arXiv 2611.09501) is k-means trained with mini-batches,
an exponential moving average (EMA) of per-centroid counts N_j and sums S_j,
a cosine-annealed EMA step, dead-cluster revival by splitting, and a final
"last-epoch mean". The objective is the ordinary k-means MSE.

This module adapts it to the token regime of a multi-view VLM, where the
dataset is one scene (n ~ 10^4 tokens) and k is the token budget
(n / k ~ 2-10), far outside the regime the paper's scaling laws were fit on:

* weighted objective   sum_i w_i ||x_i - c_a(i)||^2
  The EMA statistics become weighted (N_j = EMA of sum w, S_j = EMA of
  sum w x). w carries a coverage prior (each 3D voxel gets unit mass, so a
  surface seen by five views does not get five times the centroids) and,
  per question, a relevance term.
* revival by splitting the cluster with the largest weighted distortion,
  instead of a count-proportional donor. With relevance weights this is
  what moves resolution toward the question.
* streaming batches: a batch can be one view, so the codebook is built by
  a single pass over the frame stream (constant memory in the number of
  views) and refined for a few epochs.
* warm start: the EMA state (N, S) of a scene is a sufficient statistic.
  A question re-weights the stream and continues from that state.

Everything here is model-independent: inputs are tensors, outputs are
indices / labels / centroids.
"""
import math
from typing import Optional

import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# hyperparameter laws (paper Eq. 6 and 7, Table 2)
# ----------------------------------------------------------------------------
def batch_law(n: int, k: int, T: int) -> int:
    B = 0.035 * (k ** 0.13) * (n ** 0.88) * (T ** 0.81)
    if n > 2_000_000:
        B /= 8.0
    B = 2 ** round(math.log2(max(B, 1.0)))
    return int(min(max(B, 1), n))


def decay_law(k: int, B: int, n: int, T: int) -> float:
    return float(min(0.824 * (k ** -0.46) * (B ** 0.90) * (n ** -0.45) * (T ** -0.11), 1.0))


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _assign(X: torch.Tensor, C: torch.Tensor, chunk: int = 16384, g: Optional[torch.Tensor] = None):
    """Nearest centroid and squared distance. X (n,d), C (k,d), fp32.
    g (k,), optional OT prices: power assignment argmin_k ||x - c_k||^2 - g_k (dist is still the plain squared
    distance to the chosen centroid). g=None is the original nearest-centroid code path."""
    cn = (C * C).sum(1)
    labels = torch.empty(X.shape[0], dtype=torch.long, device=X.device)
    dist = torch.empty(X.shape[0], dtype=X.dtype, device=X.device)
    for s in range(0, X.shape[0], chunk):
        x = X[s:s + chunk]
        d = cn[None, :] - 2.0 * (x @ C.T)
        if g is None:
            v, a = d.min(1)
        else:
            _, a = (d - g[None, :]).min(1)
            v = d.gather(1, a[:, None]).squeeze(1)
        labels[s:s + chunk] = a
        dist[s:s + chunk] = (v + (x * x).sum(1)).clamp_min(0)
    return labels, dist


def _ot_prices_full(X, w, C, g, k, iters: int = 50, eta0: float = 0.5, max_entries: int = 200_000_000,
                    rho_c: float = float("inf")):
    """Semi-discrete (semi-relaxed) OT for fixed centroids: dual (sub)gradient ascent on the prices g.

    Primal: min over plans P with row sums wbar (= w / sum w) of <D, P> + rho * KL(P^T 1 || b), b_k = 1/k,
    D_ik = ||x_i - c_k||^2, KL the generalized KL. rho = rho_c * Dbar (Dbar = mean nearest squared distance, so rho_c
    is dimensionless); rho_c = inf is balanced OT (P^T 1 = b exactly).
    Dual: h(g) = sum_i wbar_i min_k (D_ik - g_k) - rho * sum_k b_k (exp(-g_k / rho) - 1)   [rho = inf: + sum_k b_k g_k],
    concave, supergradient b_k exp(-g_k / rho) - m_k(g) with m_k the mass of the power cell of k; max h = the primal
    optimum (convex duality). rho = inf: steps eta0 / sqrt(t+1) * Dbar * k on the supergradient; finite rho: damped
    fixed point of the stationarity condition g_k = -rho log(k m_k). The best iterate (largest h) is returned. D is cached when
    n*k <= max_entries. Returns (g, labels, dist) with labels the power assignment under g."""
    wb = w / w.sum().clamp_min(1e-20)
    n = X.shape[0]
    b = 1.0 / k
    cache = n * k <= max_entries
    if cache:
        D = ((X * X).sum(1)[:, None] + (C * C).sum(1)[None, :] - 2.0 * (X @ C.T)).clamp_min(0)

        def cell(gg):
            v, a = (D - gg[None, :]).min(1)
            return v, a
    else:
        def cell(gg):
            a, dist = _assign(X, C, g=gg)
            return dist - gg[a], a
    v0, a0 = cell(torch.zeros_like(g))
    Dbar = float((wb * (v0)).sum().clamp_min(1e-12))
    rho = rho_c * Dbar

    def dual(gg, v):
        pen = gg.sum() * b if math.isinf(rho) else -rho * b * torch.expm1(-gg / rho).sum()
        return float((wb * v).sum() + pen)

    def target(gg):
        return torch.full_like(gg, b) if math.isinf(rho) else b * torch.exp(-gg / rho)

    best_h, best_g = -float("inf"), g.clone()
    for t in range(iters):
        v, a = cell(g)
        h = dual(g, v)
        if h > best_h:
            best_h, best_g = h, g.clone()
        m = torch.zeros(k, dtype=X.dtype, device=X.device).index_add_(0, a, wb)
        if math.isinf(rho):
            g = g + (eta0 / math.sqrt(t + 1)) * Dbar * k * (target(g) - m)
        else:
            # stationarity of h: m_k = b exp(-g_k / rho)  <=>  g_k = -rho log(k m_k); damped fixed point (no exp of g)
            g = 0.5 * g + 0.5 * (-rho * torch.log((k * m).clamp(1e-3, 1e3)))
    v, a = cell(g)
    h = dual(g, v)
    if h > best_h:
        best_h, best_g = h, g.clone()
    if cache:
        _, labels = (D - best_g[None, :]).min(1)
        dist = D.gather(1, labels[:, None]).squeeze(1)
    else:
        labels, dist = _assign(X, C, g=best_g)
    return best_g, labels, dist


def _weighted_stats(X, w, labels, k):
    n_j = torch.zeros(k, dtype=X.dtype, device=X.device).index_add_(0, labels, w)
    s_j = torch.zeros(k, X.shape[1], dtype=X.dtype, device=X.device).index_add_(0, labels, w[:, None] * X)
    return n_j, s_j


def weighted_sample_without_replacement(w: torch.Tensor, k: int, gen=None) -> torch.Tensor:
    """Efraimidis-Spirakis: keys log(u)/w, take the k largest."""
    u = torch.rand(w.shape[0], generator=gen, device=w.device).clamp_min(1e-20)
    key = torch.log(u) / w.clamp_min(1e-12)
    key = torch.where(w > 0, key, torch.full_like(key, -float("inf")))
    return key.topk(min(k, w.shape[0])).indices


def kmeanspp_init(X, k, w=None, gen=None, n_local=1):
    """Weighted k-means++ (D^2 * w sampling). Sequential in k; fine for k <= ~4k."""
    n = X.shape[0]
    w = torch.ones(n, device=X.device, dtype=X.dtype) if w is None else w
    first = torch.multinomial(w / w.sum(), 1, generator=gen)
    idx = [int(first)]
    d2 = ((X - X[first]) ** 2).sum(1)
    for _ in range(1, k):
        p = (d2 * w).clamp_min(0)
        if float(p.sum()) <= 0:
            nxt = int(torch.multinomial(w / w.sum(), 1, generator=gen))
        else:
            nxt = int(torch.multinomial(p / p.sum(), 1, generator=gen))
        idx.append(nxt)
        d2 = torch.minimum(d2, ((X - X[nxt]) ** 2).sum(1))
    return torch.tensor(idx, device=X.device, dtype=torch.long)


# ----------------------------------------------------------------------------
# e-means
# ----------------------------------------------------------------------------
class EMeansState:
    """EMA statistics of a codebook. c_j = S_j / N_j (r = 2), or c_j = St_j / Nt_j (r-power: IRLS statistics)."""

    def __init__(self, N: torch.Tensor, S: torch.Tensor, E: Optional[torch.Tensor] = None,
                 Nt: Optional[torch.Tensor] = None, St: Optional[torch.Tensor] = None):
        self.N = N
        self.S = S
        self.E = torch.zeros_like(N) if E is None else E   # EMA of weighted squared error
        self.Nt = Nt     # EMA of sum w*rho   (r-power only; rho = IRLS factor, see e_means)
        self.St = St     # EMA of sum w*rho*x

    @property
    def C(self):
        if self.St is not None:
            return self.St / self.Nt.clamp_min(1e-20)[:, None]
        return self.S / self.N.clamp_min(1e-20)[:, None]

    def clone(self):
        return EMeansState(self.N.clone(), self.S.clone(), self.E.clone(),
                           None if self.Nt is None else self.Nt.clone(), None if self.St is None else self.St.clone())


def _rpow_cost(X, w, labels, C, k, r):
    """Per-cluster r-power distortion f_k(c_k) = sum_{a(i)=k} w_i ||x_i - c_k||^r."""
    d = ((X - C[labels]) ** 2).sum(1)
    return torch.zeros(k, dtype=X.dtype, device=X.device).index_add_(0, labels, w * d.pow(r / 2))


def _rpow_step(X, w, labels, dist, C, k, r, halvings: int = 6):
    """One monotone centroid update of the r-power objective for a fixed assignment (r >= 2).

    IRLS map  T(c)_k = sum w_i rho_i x_i / sum w_i rho_i,  rho_i = ||x_i - c_k||^(r-2)  (fixed points of T are the
    stationary points of f_k, which is convex), taken as the damped step c + (T(c) - c)/(r-1), i.e. a gradient step
    preconditioned by the Hessian upper bound r(r-1) sum w rho at c. Backtracking (step halving) per cluster accepts
    only steps with f_k(new) <= f_k(old); a cluster with no accepted step keeps its centroid. Hence f_k never increases."""
    h = (r - 2.0) / 2.0
    D = (w * dist).sum() / w.sum().clamp_min(1e-20)
    rho = (dist / D.clamp_min(1e-20)).pow(h)            # a global scale cancels inside every ratio below
    nt, st = _weighted_stats(X, w * rho, labels, k)
    ok = nt > 0
    target = torch.where(ok[:, None], st / nt.clamp_min(1e-20)[:, None], C)
    step = (target - C) / (r - 1.0)
    f0 = _rpow_cost(X, w, labels, C, k, r)
    t = torch.ones(k, dtype=X.dtype, device=X.device)
    newC = C.clone()
    done = torch.zeros(k, dtype=torch.bool, device=X.device)
    for _ in range(halvings + 1):
        cand = C + t[:, None] * step
        f1 = _rpow_cost(X, w, labels, cand, k, r)
        acc = (f1 <= f0) & ~done
        newC[acc] = cand[acc]
        done |= acc
        if bool(done.all()):
            break
        t = torch.where(done, t, t / 2)
    return newC


@torch.no_grad()
def e_means(
    X: torch.Tensor,
    k: int,
    w: Optional[torch.Tensor] = None,
    T: int = 5,
    B: Optional[int] = None,
    alpha0: Optional[float] = None,
    eps: float = 0.1,
    tau: float = 0.1,
    revive_every: int = 1,
    split_delta: float = 0.25,
    init: str = "sample",
    init_idx: Optional[torch.Tensor] = None,
    state: Optional[EMeansState] = None,
    batches: Optional[list] = None,
    final_lloyd: int = 1,
    seed: int = 0,
    revive_by: str = "E",
    fixed: Optional[torch.Tensor] = None,
    rpow: float = 2.0,
    ot: bool = False,
    ot_iters: int = 50,
    ot_rho: float = float("inf"),
    groups: Optional[torch.Tensor] = None,
    tilt: float = 0.0,
    tilt_geo: bool = False,
    bal: bool = False,
    geo_dims: int = 3,
    revive_impl: str = "sync",
    batch_order: str = "random",
):
    """Weighted e-means.

    revive_impl="nosync": dead-cluster revival without host-device syncs (_revive_nosync): the same rule, with donors
    drawn by the Gumbel-top-k trick (equal in law to sampling without replacement); "sync" (default) is the original.

    ot=True: OT e-means (docs/emq_math.md §9.10): e-means on the semi-relaxed OT objective
    sum_i wbar_i ||x_i - c_a(i)||^2 + rho * KL(m || b), m = cell masses, b = uniform 1/k, rho = ot_rho * Dbar
    (ot_rho = 0: plain e-means; inf: balanced OT, CoverPrune's equal-mass constraint). Every centroid carries a price g_k;
    points go to the power cell argmin_k ||x - c_k||^2 - g_k (the OT assignment for those prices). In each mini-batch
    the centroids take their EMA step and the prices one dual-ascent step
    g_k += alpha_t * Dbar_B * k * (b exp(-g_k / rho) - N_k / sum N), driven by e-means' own EMA cell mass N_k. Prices
    replace revival (a starving cell raises its price until it captures mass). Finalization: dual ascent on the full
    distance matrix, a cell-mean step, then a final power assignment. Not combined with rpow or fixed.

    groups (n,) long + tilt = tau > 0: region-tilted e-means (docs/emq_math.md §9.12). Objective
    (1/t) log sum_g pi_g exp(t D_g), D_g = weighted mean distortion of group g (a 3D region), pi_g = group mass,
    t = tau / Dbar. t -> 0 is plain e-means, t -> inf the min-max over regions. Its gradient reweights every token of
    group g by psi_g = exp(t D_g) / sum_h pi_h exp(t D_h); psi comes from EMA group statistics and is applied to the
    centroid statistics in the same loop. tilt_geo=True: D_g uses only the geometric block (first geo_dims
    coordinates), i.e. the region's mean squared 3D distance to its representatives.

    bal=True: auto-balanced two-view e-means (docs/emq_math.md §9.13). Objective F = sqrt(J_geo) + sqrt(J_app), the
    two blocks being the first geo_dims coordinates and the rest. By concavity of sqrt, F is majorized at the current
    point by const + sum_b lambda_b J_b with lambda_b = 1 / (2 sqrt(J_b)), so a k-means step in the metric
    sum_b lambda_b ||.||_b^2 decreases F. lambda comes from EMA block distortions in the same loop; the assignment uses
    the scaled metric, centroids stay plain weighted means. state.scale (d,) is the final per-coordinate scale
    sqrt(lambda_b); returned labels and dist are in the scaled metric.

    rpow = r >= 2: r-power objective sum_i w_i ||x_i - c_a(i)||^r (r = 2: the k-means objective, original code path,
    bit-identical). Assignment is unchanged (nearest centroid minimizes d^r for any r > 0). The centroid statistics
    become IRLS statistics: each point enters with w_i * rho_i, rho_i = (d_i^2 / Dbar_batch)^((r-2)/2), so a centroid
    is the weighted mean whose fixed point is the minimizer of its cluster's r-power cost. Mass N (dead-cluster test)
    stays sum w; the donor score E becomes the (normalized) r-power distortion sum w rho d^2. Finalization uses the
    monotone damped IRLS step (_rpow_step). Not combined with `fixed`.

    fixed (m,d), optional: frozen centroids (anchored e-means). Every point is assigned over the m frozen plus the
    k free centroids, but only the free ones are updated and revived; points nearest a frozen centroid are absorbed
    by it. The returned centroids are [fixed; free] and labels index that list. fixed=None is plain e-means.

    X (n,d); w (n,) >= 0 (None = uniform). Returns (centroids (k,d), labels (n,),
    sq_dist (n,), state). `batches` is an optional list of index tensors that
    defines one epoch (e.g. one tensor per view = streaming); otherwise random
    mini-batches of size B are drawn every epoch. B = n and alpha0 = 1 with no
    schedule is Lloyd's algorithm (plus revival).
    """
    X = X.float()
    n, d = X.shape
    dev = X.device
    rp = float(rpow) != 2.0
    if ot:
        assert not rp and fixed is None, "ot is not combined with rpow or fixed centroids"
    if rp:
        assert float(rpow) > 2.0 and fixed is None, "rpow must be >= 2 and is not combined with fixed centroids"
        hpow = (float(rpow) - 2.0) / 2.0
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    w = torch.ones(n, device=dev) if w is None else w.float().clamp_min(0).to(dev)
    k = int(min(k, int((w > 0).sum())))

    if batches is None:
        B = int(B) if B else batch_law(n, k, T)
        B = max(1, min(B, n))
        steps = max(1, n // B)
    else:
        steps = len(batches)
        B = int(sum(int(b.numel()) for b in batches) / max(steps, 1))
    if alpha0 is None:
        alpha0 = decay_law(k, B, n, T)
    M = T * steps

    Fx = None if fixed is None else fixed.float().to(dev)
    m = 0 if Fx is None else Fx.shape[0]
    if Fx is not None and state is None and init_idx is None:
        # free centroids start where the frozen ones are far: sample prop. to w * D^2 (D = distance to the nearest
        # frozen centroid), i.e. the k-means++ rule continued from the frozen set, drawn without replacement
        _, d0 = _assign(X, Fx)
        p0 = w * d0
        k = int(min(k, int((p0 > 0).sum())))
        if init == "fps":       # deterministic: weighted farthest-point in 3D, continued from the frozen set
            init_idx = _fps_init(X[:, :geo_dims], k, w, frozen=Fx[:, :geo_dims])
        else:
            init_idx = weighted_sample_without_replacement(p0, k, gen)

    if state is None:
        if init_idx is None:
            if init == "kmeans++":
                init_idx = kmeanspp_init(X, k, w, gen)
            elif init == "fps":   # deterministic: weighted farthest-point in 3D from the most central token
                init_idx = _fps_init(X[:, :geo_dims], k, w)
            else:
                init_idx = weighted_sample_without_replacement(w, k, gen)
        C0 = X[init_idx]
        N = torch.full((k,), 1e-10, device=dev)
        state = EMeansState(N, N[:, None] * C0)
        if rp:
            state.Nt, state.St = N.clone(), N[:, None] * C0
    else:
        state = state.clone()
        if rp and state.St is None:
            state.Nt, state.St = state.N.clone(), state.S.clone()

    sign = torch.ones(d, device=dev)
    t = 0
    g = torch.zeros(k, device=dev) if ot else None
    if bal:
        assert not (ot or rp) and fixed is None and not (groups is not None and tilt > 0)
        Jg_ = Ja_ = None
        sv = torch.ones(d, device=dev)
    tl = groups is not None and tilt > 0
    if tl:
        assert not (ot or rp) and fixed is None
        groups = groups.to(dev).long()
        Gn_ = int(groups.max()) + 1
        pi_g = torch.zeros(Gn_, device=dev).index_add_(0, groups, w)
        pi_g = pi_g / pi_g.sum()
        gW = torch.full((Gn_,), 1e-10, device=dev)     # EMA of group weight
        gE = torch.zeros(Gn_, device=dev)              # EMA of group weighted distortion
        psi = torch.ones(Gn_, device=dev)
    # interleaved: batch s = all positions i < n with i = s (mod steps). The batches partition [0, n), so every token is
    # visited exactly once per epoch (sizes floor(n/steps) or ceil(n/steps), in [B, B + B/steps)); since tokens are in
    # view-major order, each batch takes floor or ceil of n_v/steps tokens from every view v. (Taking only positions
    # < steps*B would never visit the last n mod B tokens, i.e. the end of the last view.)
    fixed_batches = ([torch.arange(s_, n, steps, device=dev) for s_ in range(steps)]
                     if (batches is None and batch_order == "interleave") else None)
    for ep in range(T):
        if fixed_batches is not None:   # deterministic interleaved mini-batches, the same every epoch
            ep_batches = fixed_batches
        elif batches is None:
            perm = torch.randperm(n, generator=gen, device=dev)
            ep_batches = [perm[s * B:(s + 1) * B] for s in range(steps)]
        else:
            ep_batches = batches
        for idx in ep_batches:
            alpha = alpha0 * (eps + (1 - eps) * 0.5 * (1 + math.cos(math.pi * t / M)))
            t += 1
            gamma = 1.0 - alpha
            xb, wb = X[idx], w[idx]
            if bal:
                Cc = state.C
                a, _ = _assign(xb * sv, Cc * sv)
                diff = (xb - Cc[a]) ** 2
                dg_, da_ = diff[:, :geo_dims].sum(1), diff[:, geo_dims:].sum(1)
                ws = wb.sum().clamp_min(1e-20)
                bg, ba = (wb * dg_).sum() / ws, (wb * da_).sum() / ws
                Jg_ = bg if Jg_ is None else gamma * Jg_ + alpha * bg
                Ja_ = ba if Ja_ is None else gamma * Ja_ + alpha * ba
                lg, la = 0.5 / Jg_.clamp_min(1e-12).sqrt(), 0.5 / Ja_.clamp_min(1e-12).sqrt()
                dist = lg * dg_ + la * da_                     # per-token cost of the majorizer (donor score E)
                sv = torch.cat([lg.sqrt().expand(geo_dims), la.sqrt().expand(d - geo_dims)])
            elif tl:
                a, dist = _assign(xb, state.C)
                gb = groups[idx]
                dreg = ((xb[:, :geo_dims] - state.C[a, :geo_dims]) ** 2).sum(1) if tilt_geo else dist
                gW = gamma * gW + alpha * torch.zeros_like(gW).index_add_(0, gb, wb)
                gE = gamma * gE + alpha * torch.zeros_like(gE).index_add_(0, gb, wb * dreg)
                Dg = gE / gW.clamp_min(1e-20)
                Dbar = (pi_g * Dg).sum().clamp_min(1e-20)
                z_ = (tilt / Dbar) * Dg
                psi = torch.exp(z_ - z_.max())
                psi = psi / (pi_g * psi).sum().clamp_min(1e-20)
                wb = wb * psi[gb]
            elif ot:
                a, dist = _assign(xb, state.C, g=g)
            elif Fx is None:
                a, dist = _assign(xb, state.C)
            else:
                a, dist = _assign(xb, torch.cat([Fx, state.C]))
                fr = a >= m                                    # points owned by a free centroid
                xb, wb, a, dist = xb[fr], wb[fr], a[fr] - m, dist[fr]
            n_j, s_j = _weighted_stats(xb, wb, a, k)
            if rp:
                Db = (wb * dist).sum() / wb.sum().clamp_min(1e-20)
                rho = (dist / Db.clamp_min(1e-20)).pow(hpow)
                nt_j, st_j = _weighted_stats(xb, wb * rho, a, k)
                state.Nt = gamma * state.Nt + alpha * nt_j
                state.St = gamma * state.St + alpha * st_j
                e_j = torch.zeros(k, device=dev).index_add_(0, a, wb * rho * dist)
            else:
                e_j = torch.zeros(k, device=dev).index_add_(0, a, wb * dist)
            state.N = gamma * state.N + alpha * n_j
            state.S = gamma * state.S + alpha * s_j
            state.E = gamma * state.E + alpha * e_j
            if ot:
                # one dual-ascent step on the prices, with e-means' EMA cell mass as the mass estimate
                Db = (wb * dist).sum() / wb.sum().clamp_min(1e-20)
                m_ = state.N / state.N.sum().clamp_min(1e-20)
                if math.isinf(ot_rho):
                    g = g + alpha * Db * k * (1.0 / k - m_)
                else:      # damped closed-form price of the KL-relaxed marginal: g_k = -rho log(k m_k)
                    g = (1 - alpha) * g + alpha * (-(ot_rho * Db) * torch.log((k * m_).clamp(1e-3, 1e3)))
                continue
            if revive_every and t % revive_every == 0:
                if revive_impl == "det":
                    _revive_det(state, tau, split_delta, xb, a, dist, by=revive_by)
                elif revive_impl == "nosync":
                    _revive_nosync(state, tau, split_delta, gen, sign, by=revive_by)
                else:
                    _revive(state, tau, split_delta, gen, sign, by=revive_by)

    # finalization: assignment-based weighted means (the paper's last-epoch mean)
    C = state.C
    if Fx is not None:
        for _ in range(max(final_lloyd, 0)):
            labels, dist = _assign(X, torch.cat([Fx, C]))
            fr = labels >= m
            n_j, s_j = _weighted_stats(X[fr], w[fr], labels[fr] - m, k)
            ok = n_j > 0
            C = torch.where(ok[:, None], s_j / n_j.clamp_min(1e-20)[:, None], C)
        C = torch.cat([Fx, C])
        labels, dist = _assign(X, C)
        return C, labels, dist, state
    if ot:
        for _ in range(max(final_lloyd, 0)):
            g, labels, dist = _ot_prices_full(X, w, C, g, k, iters=ot_iters, rho_c=ot_rho)
            n_j, s_j = _weighted_stats(X, w, labels, k)
            ok = n_j > 0
            C = torch.where(ok[:, None], s_j / n_j.clamp_min(1e-20)[:, None], C)
        g, labels, dist = _ot_prices_full(X, w, C, g, k, iters=ot_iters, rho_c=ot_rho)
        state.g = g
        return C, labels, dist, state
    if bal:
        for _ in range(max(final_lloyd, 0)):
            labels, _ = _assign(X * sv, C * sv)
            n_j, s_j = _weighted_stats(X, w, labels, k)
            ok = n_j > 0
            C = torch.where(ok[:, None], s_j / n_j.clamp_min(1e-20)[:, None], C)
        labels, dist = _assign(X * sv, C * sv)
        state.scale = sv
        return C, labels, dist, state
    if tl:
        w = w * psi[groups]
        state.psi = psi
    for _ in range(max(final_lloyd, 0)):
        labels, dist = _assign(X, C)
        if rp:
            C = _rpow_step(X, w, labels, dist, C, k, float(rpow))
            continue
        n_j, s_j = _weighted_stats(X, w, labels, k)
        ok = n_j > 0
        C = torch.where(ok[:, None], s_j / n_j.clamp_min(1e-20)[:, None], C)
    labels, dist = _assign(X, C)
    return C, labels, dist, state


def _revive(state: EMeansState, tau: float, delta: float, gen, sign, by: str = "E"):
    """Split live clusters into the dead ones. Donors are drawn in proportion to their weighted distortion E
    (by="E", default) or to their weighted count N (by="N", the original e-means rule)."""
    N = state.N
    mean_n = N.mean()
    dead = torch.where(N < tau * mean_n)[0]
    if dead.numel() == 0:
        return
    live = torch.where(N >= tau * mean_n)[0]
    if live.numel() == 0:
        return
    nd = min(int(dead.numel()), int(live.numel()))
    dead = dead[:nd]
    score = (state.E[live] if by == "E" else N[live]).clamp_min(0) + 1e-12
    donors = live[torch.multinomial(score / score.sum(), nd, replacement=False, generator=gen)]
    C = state.C
    cd = C[donors]
    rad = (state.E[donors] / N[donors].clamp_min(1e-20)).clamp_min(1e-12).sqrt()  # RMS radius
    v = torch.randn(cd.shape, generator=gen, device=cd.device)
    v = F.normalize(v, dim=1) * (delta * rad)[:, None]
    half = N[donors] / 2
    Eh = state.E[donors] / 4  # each child keeps ~half of the points at ~half the spread
    C_new = C.clone()
    C_new[dead] = cd + v
    C_new[donors] = cd - v
    N = N.clone()
    N[donors] = half
    N[dead] = half
    E = state.E.clone()
    E[donors] = Eh
    E[dead] = Eh
    state.N = N
    state.S = C_new * N[:, None]
    state.E = E
    if state.St is not None:          # r-power: split the IRLS mass the same way, so both children keep C_new
        Nt = state.Nt.clone()
        half_t = Nt[donors] / 2
        Nt[donors] = half_t
        Nt[dead] = half_t
        state.Nt = Nt
        state.St = C_new * Nt[:, None]


def _revive_nosync(state: EMeansState, tau: float, delta: float, gen, sign, by: str = "E"):
    """_revive without host-device synchronization (fixed shapes only), for low-latency selection.

    Same rule as _revive: the nd = min(#dead, #live) lowest-index dead clusters (N < tau * mean N) are paired, in order,
    with nd live donors drawn without replacement with probability proportional to E (by="E") or N; donor c is split
    into c - v and c + v (the latter moves into the dead slot), |v| = delta * RMS radius, both halves get N/2 and E/4,
    and S is rebuilt from the new centroids. If nd = 0 the state is unchanged.
    Differences: the ordered donor sample uses the Gumbel-top-k trick (argsort of log score + Gumbel noise over the live
    clusters), which has the same law as sequential sampling without replacement (Kool et al., ICML 2019), and the
    random numbers are drawn for all k slots every call; so the random stream, not the rule, differs from _revive.
    Inactive slots write into a dummy row, so every update is a fixed-shape scatter."""
    N = state.N
    k = N.shape[0]
    dev = N.device
    dead_m = N < tau * N.mean()
    live_m = ~dead_m
    nd = torch.minimum(dead_m.sum(), live_m.sum())                      # 0-d tensor (no sync)
    ar = torch.arange(k, device=dev)
    dead_ord = torch.argsort(torch.where(dead_m, ar, ar + k))           # dead clusters first, ascending index
    score = (state.E if by == "E" else N).clamp_min(0) + 1e-12
    u = torch.rand(k, generator=gen, device=dev).clamp(1e-12, 1.0 - 1e-7)
    key = torch.where(live_m, torch.log(score) - torch.log(-torch.log(u)), torch.full_like(score, -float("inf")))
    don_ord = torch.argsort(key, descending=True)                       # sampled live donors first
    act = ar < nd
    t_dead = torch.where(act, dead_ord, torch.full_like(dead_ord, k))   # inactive -> dummy row k
    t_don = torch.where(act, don_ord, torch.full_like(don_ord, k))
    C = state.C
    cd = C[don_ord]
    Nd, Ed = N[don_ord], state.E[don_ord]
    rad = (Ed / Nd.clamp_min(1e-20)).clamp_min(1e-12).sqrt()
    v = torch.randn(cd.shape, generator=gen, device=dev)
    v = F.normalize(v, dim=1) * (delta * rad)[:, None]
    C_new = torch.cat([C, C.new_zeros(1, C.shape[1])])
    C_new[t_dead] = cd + v
    C_new[t_don] = cd - v
    N_new = torch.cat([N, N.new_zeros(1)])
    N_new[t_don] = Nd / 2
    N_new[t_dead] = Nd / 2
    E_new = torch.cat([state.E, N.new_zeros(1)])
    E_new[t_don] = Ed / 4
    E_new[t_dead] = Ed / 4
    C_new, N_new, E_new = C_new[:k], N_new[:k], E_new[:k]
    any_ = nd > 0
    state.N = N_new
    state.E = E_new
    state.S = torch.where(any_, C_new * N_new[:, None], state.S)        # _revive leaves S untouched when nd = 0
    if state.St is not None:
        Nt = state.Nt
        Nt_new = torch.cat([Nt, Nt.new_zeros(1)])
        half_t = Nt[don_ord] / 2
        Nt_new[t_don] = half_t
        Nt_new[t_dead] = half_t
        Nt_new = Nt_new[:k]
        state.Nt = Nt_new
        state.St = torch.where(any_, C_new * Nt_new[:, None], state.St)


def _fps_init(P, k, w, frozen=None):
    """Deterministic initialization: weighted farthest-point sampling, next = argmax_i w_i * D(i, S)^2 (the greedy,
    randomness-free form of weighted k-means++). Starts from the most central token (weighted mean), or, with frozen
    centroids, continues from them. Sync-free (0-d tensor indices)."""
    P = P.float()
    n = P.shape[0]
    if frozen is not None and frozen.shape[0] > 0:
        d = torch.cdist(P, frozen.float()).min(1).values.pow(2)
        cur = torch.argmax(w * d)
    else:
        mu = (w[:, None] * P).sum(0) / w.sum().clamp_min(1e-20)
        cur = torch.argmin(((P - mu) ** 2).sum(1))
        d = torch.full((n,), float("inf"), device=P.device)
    out = torch.empty(k, dtype=torch.long, device=P.device)
    for j in range(k):
        out[j] = cur
        d = torch.minimum(d, ((P - P.index_select(0, cur.view(1))) ** 2).sum(1))
        cur = torch.argmax(w * d)
    return out


def _revive_det(state: EMeansState, tau: float, delta: float, xb, a, dist, by: str = "E"):
    """Deterministic revival (same rule as _revive_nosync, no random numbers): the nd lowest-index dead clusters are
    paired with the nd live clusters of highest distortion E (stable order), and donor c is split into c -/+ v with v
    pointing from c to its farthest member in the current batch (|v| = delta * RMS radius); a donor without a member in
    the batch splits along the first coordinate axis. Masses N/2, E/4 as in _revive; S rebuilt; unchanged if nd = 0."""
    N = state.N
    k = N.shape[0]
    dev = N.device
    dead_m = N < tau * N.mean()
    live_m = ~dead_m
    nd = torch.minimum(dead_m.sum(), live_m.sum())
    ar = torch.arange(k, device=dev)
    dead_ord = torch.argsort(torch.where(dead_m, ar, ar + k))
    score = state.E if by == "E" else N
    key = torch.where(live_m, score, torch.full_like(score, -float("inf")))
    don_ord = torch.argsort(key, descending=True, stable=True)
    C = state.C
    nb = a.numel()
    if nb > 0:
        far_d = torch.full((k,), -1.0, device=dev).scatter_reduce(0, a, dist.float(), reduce="amax", include_self=True)
        ids = torch.arange(nb, device=dev)
        far_i = torch.full((k,), nb, dtype=torch.long, device=dev).scatter_reduce(
            0, a, torch.where(dist.float() == far_d[a], ids, torch.full_like(ids, nb)), reduce="amin", include_self=True)
        has = far_i < nb
        xfar = xb[far_i.clamp(max=nb - 1)].float()
    else:
        has = torch.zeros(k, dtype=torch.bool, device=dev)
        xfar = C
    act = ar < nd
    t_dead = torch.where(act, dead_ord, torch.full_like(dead_ord, k))
    t_don = torch.where(act, don_ord, torch.full_like(don_ord, k))
    cd = C[don_ord]
    Nd, Ed = N[don_ord], state.E[don_ord]
    rad = (Ed / Nd.clamp_min(1e-20)).clamp_min(1e-12).sqrt()
    dirv = xfar[don_ord] - cd
    nrm = dirv.norm(dim=1, keepdim=True)
    e0 = torch.zeros_like(cd)
    e0[:, 0] = 1.0
    ok = (has[don_ord] & (nrm[:, 0] > 1e-12))[:, None]
    v = torch.where(ok, dirv / nrm.clamp_min(1e-12), e0) * (delta * rad)[:, None]
    C_new = torch.cat([C, C.new_zeros(1, C.shape[1])])
    C_new[t_dead] = cd + v
    C_new[t_don] = cd - v
    N_new = torch.cat([N, N.new_zeros(1)])
    N_new[t_don] = Nd / 2
    N_new[t_dead] = Nd / 2
    E_new = torch.cat([state.E, N.new_zeros(1)])
    E_new[t_don] = Ed / 4
    E_new[t_dead] = Ed / 4
    C_new, N_new, E_new = C_new[:k], N_new[:k], E_new[:k]
    state.N, state.E = N_new, E_new
    state.S = torch.where(nd > 0, C_new * N_new[:, None], state.S)


@torch.no_grad()
def lloyd(X, k, w=None, iters=20, init="kmeans++", seed=0):
    """Reference weighted Lloyd (k-means++ init) for ablations."""
    X = X.float()
    n = X.shape[0]
    w = torch.ones(n, device=X.device) if w is None else w.float()
    gen = torch.Generator(device=X.device).manual_seed(int(seed))
    idx = kmeanspp_init(X, k, w, gen) if init == "kmeans++" else weighted_sample_without_replacement(w, k, gen)
    C = X[idx].clone()
    for _ in range(iters):
        labels, dist = _assign(X, C)
        n_j, s_j = _weighted_stats(X, w, labels, k)
        ok = n_j > 0
        C = torch.where(ok[:, None], s_j / n_j.clamp_min(1e-20)[:, None], C)
    labels, dist = _assign(X, C)
    return C, labels, dist


def weighted_sse(dist, w):
    return float((dist * w).sum() / w.sum())


# ----------------------------------------------------------------------------
# token-space utilities
# ----------------------------------------------------------------------------
def joint_embedding(feat: torch.Tensor, xyz: torch.Tensor, lam: float = 1.0, rank: int = 64,
                    basis: Optional[torch.Tensor] = None):
    """Geometry-semantic embedding z = [p / sigma_p, sqrt(lam) * PCA(f) / sigma_f].

    Both blocks are scaled to unit total variance, so lam = 1 gives space and
    appearance equal say in the k-means distortion. Returns (z, basis).
    """
    f = F.normalize(feat.float(), dim=-1)
    f = f - f.mean(0, keepdim=True)
    if basis is None:
        q = min(rank, f.shape[1], max(1, f.shape[0] - 1))
        _, _, V = torch.pca_lowrank(f, q=q, center=False, niter=3)
        basis = V[:, :q]
    fz = f @ basis
    fz = fz / fz.pow(2).sum(1).mean().clamp_min(1e-12).sqrt()
    p = xyz.float() - xyz.float().mean(0, keepdim=True)
    p = p / p.pow(2).sum(1).mean().clamp_min(1e-12).sqrt()
    return torch.cat([p, math.sqrt(lam) * fz], dim=1), basis


def adaptive_voxel_size(xyz: torch.Tensor, n_target: float, lo: float = 0.02, hi: float = 5.0,
                        iters: int = 20, tol: float = 0.05):
    """Voxel edge (m) whose grid has about n_target occupied voxels, by bisection (occupancy falls as the edge
    grows). Used to set the coverage prior's resolution from the budget: n_target = c * K. Returns (edge, G)."""
    mid, G = (lo + hi) / 2, 0
    for _ in range(iters):
        mid = (lo + hi) / 2
        G = torch.unique(torch.floor(xyz / mid).long(), dim=0).shape[0]
        if G > n_target * (1 + tol):
            lo = mid
        elif G < n_target * (1 - tol):
            hi = mid
        else:
            break
    return mid, G


def voxel_skeleton(xyz: torch.Tensor, z: torch.Tensor, w: torch.Tensor, voxel: float):
    """One token per occupied voxel of edge `voxel`: the voxel's weighted 1-medoid in the joint space,
    argmin_{s in v} sum_{i in v} w_i ||z_i - z_s||^2. Since that sum equals W_v ||z_s - mu_v||^2 + const
    (W_v = sum w_i, mu_v = weighted mean), the medoid is the member nearest mu_v; computed exactly in O(n d).
    Returns local token indices, one per occupied voxel (first index on ties)."""
    z = z.float()
    w = w.float()
    n = z.shape[0]
    _, inv = torch.unique(torch.floor(xyz / voxel).long(), dim=0, return_inverse=True)
    G = int(inv.max()) + 1
    W = torch.zeros(G, device=z.device).index_add_(0, inv, w)
    M = torch.zeros(G, z.shape[1], device=z.device).index_add_(0, inv, w[:, None] * z)
    mu = M / W.clamp_min(1e-20)[:, None]
    d = ((z - mu[inv]) ** 2).sum(1)
    best = torch.full((G,), float("inf"), device=z.device).scatter_reduce_(0, inv, d, reduce="amin", include_self=True)
    ids = torch.arange(n, device=z.device)
    first = torch.full((G,), n, dtype=torch.long, device=z.device)
    first.scatter_reduce_(0, inv, torch.where(d == best[inv], ids, torch.full_like(ids, n)), reduce="amin",
                          include_self=True)
    return first


def voxel_density_weights(xyz: torch.Tensor, voxel: float = 0.1):
    """w_i = 1 / (#tokens in the voxel of i), normalized to mean 1.

    Every occupied voxel then has the same total mass: k-means allocates
    centroids by surface area instead of by how many patches observed it.
    """
    vid = torch.floor(xyz / voxel).long()
    _, inv = torch.unique(vid, dim=0, return_inverse=True)
    cnt = torch.bincount(inv).float()
    w = 1.0 / cnt[inv]
    return w / w.mean()


def diffuse_3d(score: torch.Tensor, xyz: torch.Tensor, sigma: float = 0.5, eta: float = 0.5,
               knn: int = 32, chunk: int = 4096):
    """r~ = (1-eta) r + eta * (Gaussian 3D kernel smoothing of r), kernel over the knn nearest.

    Spreads question attention from the referenced objects to their 3D
    surroundings (ScanQA answers are often a neighbour of what the question names).
    """
    if eta <= 0:
        return score
    n = xyz.shape[0]
    out = torch.empty_like(score)
    kk = min(knn, n)
    for s in range(0, n, chunk):
        d2 = torch.cdist(xyz[s:s + chunk].float(), xyz.float()).pow(2)
        v, i = d2.topk(kk, largest=False, dim=1)
        g = torch.exp(-v / (2 * sigma * sigma))
        out[s:s + chunk] = (g * score[i]).sum(1) / g.sum(1).clamp_min(1e-12)
    return (1 - eta) * score + eta * out


def cluster_representatives(z: torch.Tensor, C: torch.Tensor, labels: torch.Tensor, k: int,
                            prefer: Optional[torch.Tensor] = None, bonus: Optional[torch.Tensor] = None):
    """One member per non-empty cluster: the one nearest its centroid (or the
    one with the largest `prefer`, centroid distance breaking ties).
    bonus (n,): penalized medoid, argmax_i (bonus_i - d_i) within each cluster (best-view emission passes
    bonus_i = eta * s_a(i) * log q_i). bonus=None is the plain medoid."""
    n = z.shape[0]
    d = ((z - C[labels]) ** 2).sum(1)
    key = -d if prefer is None else prefer.float() * 1e6 - d
    if bonus is not None:
        key = key + bonus.float()
    best = torch.full((k,), -float("inf"), device=z.device)
    best.scatter_reduce_(0, labels, key, reduce="amax", include_self=True)
    is_rep = key == best[labels]
    first = torch.full((k,), n, device=z.device, dtype=torch.long)
    ids = torch.arange(n, device=z.device)
    first.scatter_reduce_(0, labels, torch.where(is_rep, ids, torch.full_like(ids, n)), reduce="amin", include_self=True)
    nonempty = first < n
    return first[nonempty], nonempty, d


def exact_budget(reps: torch.Tensor, K: int, fill_score: torch.Tensor):
    """Trim or top up `reps` to exactly K token indices. Top-up takes the
    highest `fill_score` tokens not already chosen (e.g. w * distortion)."""
    if reps.numel() >= K:
        return reps[:K]
    taken = torch.zeros(fill_score.shape[0], dtype=torch.bool, device=reps.device)
    taken[reps] = True
    sc = fill_score.clone().float()
    sc[taken] = -float("inf")
    need = min(K - reps.numel(), int((~taken).sum()))
    extra = sc.topk(need).indices
    return torch.cat([reps, extra])


def patch_log_quality(xyz: torch.Tensor, valid: torch.Tensor, grid: int = 27):
    """log q_i, with q_i = 1 / A_i the number of patches per unit surface area with which patch i's view samples
    the surface (best-view emission).

    A_i = || dP/du x dP/dv || is the area of the surface parallelogram spanned by the steps to the neighbouring patch
    centres on the view's grid: central differences, one-sided where a neighbour is invalid or off the grid. For a
    pinhole camera A = s^2 z^2 cos(phi) / (f^2 cos(theta)) (z depth, theta incidence angle, phi off-axis angle), so q
    rewards near, frontal views; at a depth discontinuity the step spans the gap, A is large and the mixed patch is
    penalized. xyz (V, grid*grid, 3) world points, valid (V, grid*grid). Returns (V, grid*grid), NaN where A is
    undefined (no valid neighbour in u or in v)."""
    V = xyz.shape[0]
    P = xyz.float().view(V, grid, grid, 3).clone()
    ok = valid.view(V, grid, grid)
    P[~ok] = float("nan")
    nanrow = torch.full_like(P[:, :1], float("nan"))
    nancol = torch.full_like(P[:, :, :1], float("nan"))

    def deriv(Pp, along):
        if along == 1:      # rows (v direction)
            fwd = torch.cat([Pp[:, 1:] - Pp[:, :-1], nanrow], 1)
            bwd = torch.cat([nanrow, Pp[:, 1:] - Pp[:, :-1]], 1)
        else:               # columns (u direction)
            fwd = torch.cat([Pp[:, :, 1:] - Pp[:, :, :-1], nancol], 2)
            bwd = torch.cat([nancol, Pp[:, :, 1:] - Pp[:, :, :-1]], 2)
        f_ok = torch.isfinite(fwd).all(-1, keepdim=True)
        b_ok = torch.isfinite(bwd).all(-1, keepdim=True)
        cen = torch.where(f_ok & b_ok, (fwd + bwd) / 2, torch.where(f_ok, fwd, bwd))
        return cen

    du = deriv(P, 2)
    dv = deriv(P, 1)
    A = torch.linalg.cross(du, dv, dim=-1).norm(dim=-1)
    lq = -torch.log(A.clamp_min(1e-12))
    lq[~torch.isfinite(A) | ~ok] = float("nan")
    return lq.view(V, grid * grid)


def dpow_seed(X: torch.Tensor, k: int, w: torch.Tensor, s: float, gen=None, rounds: int = 16):
    """D^s seeding: k-means++ generalized to the s-power objective (Arthur & Vassilvitskii 2007, Thm 5.5:
    sequential D^l seeding gives E[phi^[l]] <= 2^(l+2) (ln k + 2) phi_OPT), batched: `rounds` rounds of
    ~k/rounds draws without replacement (Efraimidis-Spirakis), D refreshed between rounds. s = 0 is plain
    w-sampling (EMQ's default init), s = 2 is k-means++, s -> inf is farthest-point sampling (CoVeR's stage 2).
    The sequential guarantee is not inherited by the batched form; on test data it matches the sequential
    allocation (docs/emq_math.md §9.9)."""
    X = X.float()
    n = X.shape[0]
    k = int(min(k, int((w > 0).sum())))
    rounds = max(1, min(int(rounds), k))
    per = [k // rounds + (1 if i < k % rounds else 0) for i in range(rounds)]
    idx = weighted_sample_without_replacement(w, per[0], gen)
    _, d2 = _assign(X, X[idx])
    for m in per[1:]:
        p = w * ((d2 / d2.mean().clamp_min(1e-20)).pow(s / 2.0) + 1e-12)   # +eps: exact duplicates stay drawable
        p[idx] = 0                                                          # chosen tokens are never redrawn
        new = weighted_sample_without_replacement(p, m, gen)
        idx = torch.cat([idx, new])
        _, dn = _assign(X, X[new])
        d2 = torch.minimum(d2, dn)
    return idx


# ----------------------------------------------------------------------------
# perspectives 5-7 of the 8-idea study (docs/emq_math.md §9.14)
# ----------------------------------------------------------------------------
def knn_3d(P: torch.Tensor, k: int):
    """k nearest neighbours in 3D (excluding self). Returns (dist (n,k), idx (n,k))."""
    D = torch.cdist(P.float(), P.float())
    d, idx = D.topk(k + 1, largest=False)
    return d[:, 1:], idx[:, 1:]


def connected_components(n: int, src: torch.Tensor, dst: torch.Tensor, max_iter: int = 200):
    """Connected components of an undirected graph by min-label propagation. Returns labels 0..S-1."""
    lab = torch.arange(n, device=src.device)
    for _ in range(max_iter):
        new = lab.clone()
        new.scatter_reduce_(0, src, lab[dst], reduce="amin", include_self=True)
        new.scatter_reduce_(0, dst, lab[src], reduce="amin", include_self=True)
        new = new[new]                                   # pointer jumping
        if torch.equal(new, lab):
            break
        lab = new
    return torch.unique(lab, return_inverse=True)[1]


def group_sqrt_mass_weights(base_w: torch.Tensor, groups: torch.Tensor):
    """w_i = base_i * A_g^(-1/2), A_g = sum_{j in g} base_j. Then sum_{i in g} w_i = sqrt(A_g) exactly: every group's
    mass grows as the square root of its area (between area-uniform, A_g, and group-uniform, 1), and inside a group the
    base weights (voxel equalization, Lemma 1) are kept. Normalized to mean 1."""
    G = int(groups.max()) + 1
    A = torch.zeros(G, device=base_w.device).index_add_(0, groups, base_w)
    w = base_w * A.clamp_min(1e-20).rsqrt()[groups]
    return w / w.mean()


def appearance_segments(P: torch.Tensor, A: torch.Tensor, voxel: float, k: int = 8):
    """Unsupervised object-like segments: connected components of the 3D kNN graph whose edges join tokens closer than
    2*voxel in 3D AND more similar in appearance (cosine of the appearance block) than the median kNN pair of the scene
    (scene-adaptive threshold, no labels)."""
    d, idx = knn_3d(P, k)
    An = F.normalize(A.float(), dim=1)
    cos = (An[:, None, :] * An[idx]).sum(-1)
    thr = cos.median()
    keep = (d < 2 * voxel) & (cos >= thr)
    src = torch.arange(P.shape[0], device=P.device)[:, None].expand_as(idx)[keep]
    return connected_components(P.shape[0], src, idx[keep])


def azimuth_sectors(P: torch.Tensor, base_w: torch.Tensor, n_sectors: int = 16):
    """Direction bins around the scene's area centroid (base_w-weighted mean of x, y; ScanNet z is up)."""
    c = (base_w[:, None] * P[:, :2]).sum(0) / base_w.sum()
    th = torch.atan2(P[:, 1] - c[1], P[:, 0] - c[0])
    return ((th + math.pi) / (2 * math.pi) * n_sectors).long().clamp(0, n_sectors - 1)


def graph_lowpass(P: torch.Tensor, A: torch.Tensor, k: int = 10, iters: int = 50, alpha: Optional[float] = None):
    """Graph Tikhonov low-pass filter of the appearance block on the 3D kNN graph:
    A' = argmin_X ||X - A||^2 + alpha tr(X^T L X) = (I + alpha L)^(-1) A, L = Deg - W the combinatorial Laplacian of the
    symmetrized Gaussian kNN graph (sigma = median kNN distance). Frequency response 1/(1 + alpha mu) per Laplacian
    eigenvalue mu: smooth along surfaces, keep edges between them. alpha = 1/median degree (one-hop smoothing scale).
    Solved by conjugate gradient (I + alpha L is SPD). Returns (A', relative residual)."""
    n = P.shape[0]
    d, idx = knn_3d(P, k)
    sig = d.median().clamp_min(1e-6)
    wv = torch.exp(-(d / sig) ** 2)
    rows = torch.arange(n, device=P.device)[:, None].expand_as(idx).reshape(-1)
    cols = idx.reshape(-1)
    W = torch.sparse_coo_tensor(torch.stack([torch.cat([rows, cols]), torch.cat([cols, rows])]),
                                torch.cat([wv.reshape(-1), wv.reshape(-1)]) / 2, (n, n)).coalesce()
    deg = torch.sparse.sum(W, 1).to_dense()
    a = float(1.0 / deg.median().clamp_min(1e-6)) if alpha is None else float(alpha)
    B = A.float()

    def op(X):
        return X + a * (deg[:, None] * X - torch.sparse.mm(W, X))
    X = B.clone()
    R = B - op(X)
    Pd = R.clone()
    rs = (R * R).sum(0)
    for _ in range(iters):
        Ap = op(Pd)
        al = rs / (Pd * Ap).sum(0).clamp_min(1e-30)
        X = X + al * Pd
        R = R - al * Ap
        rs_new = (R * R).sum(0)
        if float(rs_new.sum().sqrt() / (B * B).sum().sqrt().clamp_min(1e-30)) < 1e-5:
            rs = rs_new
            break
        Pd = R + (rs_new / rs.clamp_min(1e-30)) * Pd
        rs = rs_new
    res = float((B - op(X)).norm() / B.norm().clamp_min(1e-30))
    return X, res, W, deg, a


# ----------------------------------------------------------------------------
# low-latency, bit-identical implementations (same kernels, operands and order of floating-point operations)
# ----------------------------------------------------------------------------
_VOX_OFF = 1 << 20          # voxel index offset; |floor(xyz / edge)| < 2^20 per axis keeps the 21-bit fields injective


def _voxel_key(xyz: torch.Tensor, edge: float) -> torch.Tensor:
    """One int64 per point identifying its voxel: the same voxel index floor(xyz / edge) as adaptive_voxel_size and
    voxel_density_weights (identical expression), packed into three 21-bit fields. Injective while every index lies
    in (-2^20, 2^20), so the partition of points into voxels is exactly that of unique(dim=0) on the index rows."""
    q = torch.floor(xyz / edge).long() + _VOX_OFF
    return (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]


def _voxel_key_ok(xyz: torch.Tensor, lo: float) -> bool:
    """the packed key is injective for every edge >= lo (one host sync)"""
    return float(xyz.abs().max()) / lo < _VOX_OFF - 2


def adaptive_voxel_size_fast(xyz: torch.Tensor, n_target: float, lo: float = 0.02, hi: float = 5.0,
                             iters: int = 20, tol: float = 0.05, check: bool = True):
    """adaptive_voxel_size with identical bisection decisions and result: the occupancy G at each probed edge is the
    number of distinct packed voxel keys (1-D unique, radix sort) instead of row-wise unique(dim=0); both count the
    same set of occupied voxels (_voxel_key). Falls back to the original if the key could overflow."""
    if check and not _voxel_key_ok(xyz, lo):
        return adaptive_voxel_size(xyz, n_target, lo, hi, iters, tol)
    mid, G = (lo + hi) / 2, 0
    for _ in range(iters):
        mid = (lo + hi) / 2
        G = torch.unique(_voxel_key(xyz, mid)).numel()
        if G > n_target * (1 + tol):
            lo = mid
        elif G < n_target * (1 - tol):
            hi = mid
        else:
            break
    return mid, G


def voxel_density_weights_fast(xyz: torch.Tensor, voxel: float = 0.1, check: bool = True):
    """voxel_density_weights with identical output: w_i = 1 / (#points in i's voxel) normalized to mean 1. The voxel
    labels come from the packed key, so they are a relabeling of unique(dim=0)'s; cnt[inv] (the count of i's own
    voxel) and everything after it are the same numbers in the same token order."""
    if check and not _voxel_key_ok(xyz, voxel):
        return voxel_density_weights(xyz, voxel)
    _, inv = torch.unique(_voxel_key(xyz, voxel), return_inverse=True)
    cnt = torch.bincount(inv).float()
    w = 1.0 / cnt[inv]
    return w / w.mean()


_SIDE = {}
_POOL = {}


def _graph_pool(dev):
    """one memory pool shared by every capture of e_means_fast on this device (graphs are replayed strictly one
    after another on one stream, never concurrently), so repeated calls reuse the same memory instead of each
    capture reserving a new private pool"""
    key = str(dev)
    if key not in _POOL:
        # torch releases a pool when its last graph is destroyed; a tiny anchor graph kept alive here holds it open,
        # so the blocks freed by each call's graphs return to this pool and are reused by the next call
        h = torch.cuda.graph_pool_handle()
        s = _side_stream(dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        anchor = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s):
            anchor.capture_begin(pool=h)
            buf = torch.zeros(1, device=dev)
            buf.add_(1)
            anchor.capture_end()
        torch.cuda.current_stream(dev).wait_stream(s)
        _POOL[key] = (h, anchor, buf)
    return _POOL[key][0]


def _side_stream(dev):
    """one capture stream per device, warmed up once (cuBLAS workspace bound outside any capture)"""
    key = str(dev)
    if key not in _SIDE:
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            a = torch.randn(64, 67, device=dev)
            (a @ a.T).sum()
            torch.argsort(torch.randn(4099, device=dev), descending=True)
        torch.cuda.current_stream(dev).wait_stream(s)
        torch.cuda.synchronize(dev)
        _SIDE[key] = s
    return _SIDE[key]


@torch.no_grad()
def e_means_fast(X: torch.Tensor, k: int, w: Optional[torch.Tensor] = None, T: int = 5, seed: int = 0,
                 eps: float = 0.1, tau: float = 0.1, split_delta: float = 0.25, final_lloyd: int = 1,
                 revive_by: str = "E", graph: bool = True, lazy: bool = False, caps=(32, 256),
                 share_pool: bool = True):
    """Bit-identical to e_means(X, k, w, T, seed=seed, eps=eps, tau=tau, split_delta=split_delta,
    final_lloyd=final_lloyd, revive_by=revive_by, revive_impl="nosync") on that path (random mini-batches of the
    batch law, revival every step, no fixed / rpow / ot / tilt / bal / state / init_idx), restructured for latency:

      * random numbers: e_means draws randperm(n) per epoch and, inside every revival, rand(k) then randn(k, d) from
        one generator. Here the same calls with the same shapes are made eagerly, in the same order, into static
        buffers (out=), so they return the same values;
      * one mini-batch step (assignment, statistics, EMA update, sync-free revival) is written once with exactly the
        operations of _assign / _weighted_stats / e_means / _revive_nosync and, with graph=True, captured as a CUDA
        graph and replayed for every step. alpha and gamma = 1 - alpha enter as 0-d device tensors filled with the
        Python doubles, i.e. the float32 values float(alpha), float(gamma) that the eager kernels use for the scalar
        operand; everything else is the same kernel on the same operands.
    So the floating-point operations and their order are those of e_means; only host dispatch changes (~6 launches
    per step instead of ~100). graph=False runs the same step eagerly (a check of the restructuring).

    lazy=True (with graph=True): the step is split in two graphs. A = assignment, statistics, EMA and the dead test
    (nd = min(#dead, #live)); the host reads nd (one small device-to-host copy per step). If nd = 0 the revival is
    skipped: _revive_nosync then leaves N, E, S unchanged (its writes only reach the dummy row and S is kept), so
    skipping it is exact; the step's random numbers are still drawn. Otherwise graph B_cap runs with cap = the
    smallest bucket >= nd (caps, then k): slots i >= nd only ever wrote into the dummy row, so restricting the
    donor rows, splits and scatters to the first cap slots leaves every real row unchanged. The per-row norm of v is
    still taken over the full (k, d) buffer, the same reduction as F.normalize in _revive_nosync.

    Reproducibility: index_add_ accumulates with float atomics, so e_means itself reproduces its centroids only up
    to ~1e-7 between runs (labels and the selected medoids are reproduced). e_means_fast matches e_means at exactly
    that level: identical labels and selection, centroids equal up to the same atomic-order rounding
    (scripts/check_fast.py checks the selection on every scene and budget)."""
    X = X.float()
    n, d = X.shape
    dev = X.device
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    w = torch.ones(n, device=dev) if w is None else w.float().clamp_min(0).to(dev)
    k = int(min(k, int((w > 0).sum())))
    B = batch_law(n, k, T)
    B = max(1, min(B, n))
    steps = max(1, n // B)
    alpha0 = decay_law(k, B, n, T)
    M = T * steps

    init_idx = weighted_sample_without_replacement(w, k, gen)
    C0 = X[init_idx]
    # state lives in static buffers with one extra (dummy) row: the revival's inactive slots write there.
    # N_s, E_s, S_s are views of the first k rows; the dummy row is never read.
    Nb = torch.empty(k + 1, device=dev)
    Eb = torch.zeros(k + 1, device=dev)
    Cb = torch.empty(k + 1, d, device=dev)
    N_s, E_s = Nb[:k], Eb[:k]
    N_s.fill_(1e-10)
    S_s = N_s[:, None] * C0
    st_idx = torch.empty(B, dtype=torch.long, device=dev)
    st_u = torch.empty(k, device=dev)
    st_v = torch.empty(k, d, device=dev)
    st_a = torch.empty((), device=dev)
    st_g = torch.empty((), device=dev)
    ar = torch.arange(k, device=dev)
    ar_k = ar + k
    neg_inf = torch.full((k,), -float("inf"), device=dev)
    dummy = torch.full((k,), k, dtype=torch.long, device=dev)

    def step():
        # _assign(xb, state.C)  (one chunk: B <= 16384)
        xb, wb = X[st_idx], w[st_idx]
        C = S_s / N_s.clamp_min(1e-20)[:, None]
        cn = (C * C).sum(1)
        dd = cn[None, :] - 2.0 * (xb @ C.T)
        v_, a = dd.min(1)
        dist = (v_ + (xb * xb).sum(1)).clamp_min(0)
        # _weighted_stats + E statistic
        n_j = torch.zeros(k, dtype=X.dtype, device=dev).index_add_(0, a, wb)
        s_j = torch.zeros(k, d, dtype=X.dtype, device=dev).index_add_(0, a, wb[:, None] * xb)
        e_j = torch.zeros(k, device=dev).index_add_(0, a, wb * dist)
        # EMA, in place: x <- gamma * x + alpha * x_j (the same two products and one sum as e_means)
        N_s.mul_(st_g).add_(st_a * n_j)
        S_s.mul_(st_g).add_(st_a * s_j)
        E_s.mul_(st_g).add_(st_a * e_j)
        # _revive_nosync with u = rand(k), v = randn(k, d) from the static buffers. Every read of the post-EMA
        # state (dead test, scores, C2, donor gathers) happens before the scatters into Nb / Eb / Cb.
        dead_m = N_s < tau * N_s.mean()
        n_dead = dead_m.sum()
        nd = torch.minimum(n_dead, k - n_dead)                       # live count = k - dead count (integers)
        dead_ord = torch.argsort(torch.where(dead_m, ar, ar_k))
        score = (E_s if revive_by == "E" else N_s).clamp_min(0) + 1e-12
        u = st_u.clamp(1e-12, 1.0 - 1e-7)
        key = torch.where(dead_m, neg_inf, torch.log(score) - torch.log(-torch.log(u)))
        don_ord = torch.argsort(key, descending=True)
        act = ar < nd
        t_dead = torch.where(act, dead_ord, dummy)
        t_don = torch.where(act, don_ord, dummy)
        torch.div(S_s, N_s.clamp_min(1e-20)[:, None], out=Cb[:k])      # C2 = state.C
        cd = Cb[don_ord]
        Nd, Ed = N_s[don_ord], E_s[don_ord]
        rad = (Ed / Nd.clamp_min(1e-20)).clamp_min(1e-12).sqrt()
        vv = F.normalize(st_v, dim=1) * (split_delta * rad)[:, None]
        Cb[t_dead] = cd + vv
        Cb[t_don] = cd - vv
        Nh, Eq = Nd / 2, Ed / 4
        Nb[t_don] = Nh
        Nb[t_dead] = Nh
        Eb[t_don] = Eq
        Eb[t_dead] = Eq
        torch.where(nd > 0, Cb[:k] * N_s[:, None], S_s, out=S_s)      # _revive_nosync leaves S when nd = 0

    def part_a():
        xb, wb = X[st_idx], w[st_idx]
        C = S_s / N_s.clamp_min(1e-20)[:, None]
        cn = (C * C).sum(1)
        dd = cn[None, :] - 2.0 * (xb @ C.T)
        v_, a = dd.min(1)
        dist = (v_ + (xb * xb).sum(1)).clamp_min(0)
        n_j = torch.zeros(k, dtype=X.dtype, device=dev).index_add_(0, a, wb)
        s_j = torch.zeros(k, d, dtype=X.dtype, device=dev).index_add_(0, a, wb[:, None] * xb)
        e_j = torch.zeros(k, device=dev).index_add_(0, a, wb * dist)
        N_s.mul_(st_g).add_(st_a * n_j)
        S_s.mul_(st_g).add_(st_a * s_j)
        E_s.mul_(st_g).add_(st_a * e_j)
        dead_m = N_s < tau * N_s.mean()
        n_dead = dead_m.sum()
        nd = torch.minimum(n_dead, k - n_dead)
        return dead_m, nd

    def part_b(cap, dead_m, nd):
        dead_ord = torch.argsort(torch.where(dead_m, ar, ar_k))
        score = (E_s if revive_by == "E" else N_s).clamp_min(0) + 1e-12
        u = st_u.clamp(1e-12, 1.0 - 1e-7)
        key = torch.where(dead_m, neg_inf, torch.log(score) - torch.log(-torch.log(u)))
        don_ord = torch.argsort(key, descending=True)
        act = ar[:cap] < nd
        t_dead = torch.where(act, dead_ord[:cap], dummy[:cap])
        t_don = torch.where(act, don_ord[:cap], dummy[:cap])
        torch.div(S_s, N_s.clamp_min(1e-20)[:, None], out=Cb[:k])
        dc = don_ord[:cap]
        cd = Cb[dc]
        Nd, Ed = N_s[dc], E_s[dc]
        rad = (Ed / Nd.clamp_min(1e-20)).clamp_min(1e-12).sqrt()
        denom = st_v.norm(2.0, 1, keepdim=True).clamp_min(1e-12)       # F.normalize's denominator, full buffer
        vv = (st_v[:cap] / denom[:cap].expand(cap, d)) * (split_delta * rad)[:, None]
        Cb[t_dead] = cd + vv
        Cb[t_don] = cd - vv
        Nh, Eq = Nd / 2, Ed / 4
        Nb[t_don] = Nh
        Nb[t_dead] = Nh
        Eb[t_don] = Eq
        Eb[t_dead] = Eq
        torch.where(nd > 0, Cb[:k] * N_s[:, None], S_s, out=S_s)

    def capture(fn):
        s_ = _side_stream(dev)
        s_.wait_stream(torch.cuda.current_stream(dev))
        g_ = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s_):
            g_.capture_begin(pool=_graph_pool(dev) if share_pool else None)
            out_ = fn()
            g_.capture_end()
        torch.cuda.current_stream(dev).wait_stream(s_)
        return g_, out_

    if graph and lazy:
        buckets = sorted({min(int(c), k) for c in caps} | {k})
        gA, (dead_out, nd_out) = capture(part_a)
        gB = {}
        nd_hist = []
        t = 0
        for ep in range(T):
            perm = torch.randperm(n, generator=gen, device=dev)
            for s_ in range(steps):
                alpha = alpha0 * (eps + (1 - eps) * 0.5 * (1 + math.cos(math.pi * t / M)))
                t += 1
                gamma = 1.0 - alpha
                st_idx.copy_(perm[s_ * B:(s_ + 1) * B])
                st_a.fill_(alpha)
                st_g.fill_(gamma)
                torch.rand(k, generator=gen, out=st_u)
                torch.randn(k, d, generator=gen, out=st_v)
                gA.replay()
                ndv = int(nd_out)                                      # waits for A
                nd_hist.append(ndv)
                if ndv > 0:
                    cap = next(c for c in buckets if c >= ndv)
                    if cap not in gB:
                        gB[cap] = capture(lambda: part_b(cap, dead_out, nd_out))[0]
                    gB[cap].replay()
        del gA, gB
        e_means_fast.last_nd = nd_hist
        state = EMeansState(N_s.clone(), S_s, E_s.clone())
        C = state.C
        for _ in range(max(final_lloyd, 0)):
            labels, dist = _assign(X, C)
            n_j, s_j = _weighted_stats(X, w, labels, k)
            ok = n_j > 0
            C = torch.where(ok[:, None], s_j / n_j.clamp_min(1e-20)[:, None], C)
        labels, dist = _assign(X, C)
        return C, labels, dist, state

    g = None
    if graph:
        s = _side_stream(dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s):
            g.capture_begin(pool=_graph_pool(dev) if share_pool else None)
            step()
            g.capture_end()
        torch.cuda.current_stream(dev).wait_stream(s)

    t = 0
    for ep in range(T):
        perm = torch.randperm(n, generator=gen, device=dev)
        for s_ in range(steps):
            alpha = alpha0 * (eps + (1 - eps) * 0.5 * (1 + math.cos(math.pi * t / M)))
            t += 1
            gamma = 1.0 - alpha
            st_idx.copy_(perm[s_ * B:(s_ + 1) * B])
            st_a.fill_(alpha)
            st_g.fill_(gamma)
            torch.rand(k, generator=gen, out=st_u)
            torch.randn(k, d, generator=gen, out=st_v)
            if g is not None:
                g.replay()
            else:
                step()
    del g

    # finalization (as e_means): assignment-based weighted means, then the final assignment
    state = EMeansState(N_s.clone(), S_s, E_s.clone())
    C = state.C
    for _ in range(max(final_lloyd, 0)):
        labels, dist = _assign(X, C)
        n_j, s_j = _weighted_stats(X, w, labels, k)
        ok = n_j > 0
        C = torch.where(ok[:, None], s_j / n_j.clamp_min(1e-20)[:, None], C)
    labels, dist = _assign(X, C)
    return C, labels, dist, state
