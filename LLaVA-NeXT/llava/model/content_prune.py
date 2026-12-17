"""Feature-space token selection and compression.

Coordinates are not the selection criterion. Geometry is used only to drop
patches with no depth (padding and holes). Every kept token is written into an
existing patch slot and emitted in raster order (left-to-right, top-to-bottom,
view by view):

- P1 / P9: the original projector feature, at the medoid patch.
- P5: the mean projector feature of a merged component, at that component's
  vision-space medoid.
- P5b: the same merge, with the pair score reduced by a depth-boundary term.
- P5v: the P5b merge, with per-view quotas proportional to the number of
  voxel skeletons each view wins (CoVeR's stage-1 allocation, no FPS).
- P5x: the P5b merge to a looser per-view budget, then components are
  deduplicated across views by 3D voxel: one pooled component per occupied
  voxel survives, so a surface seen by several views keeps one token.
- P5d: budget-free merge. A group grows while its feature distortion and its
  depth-boundary score stay under fixed thresholds, then a component is dropped
  only when another view's component already covers its 3D points.
- P5c: seeded region growing. The P5 pair score decides which neighbor joins.
  Two groups that already contain a seed never merge, and a region with no
  seed is left as its original patches. The number of groups is not a target.
- P7: the mean projector feature of a quadtree leaf, at the leaf's first valid
  pixel in raster order.
- P6: original features at the medoid patches, plus mean summaries of the
  discarded tokens at the first discarded pixel of each summary cell.
"""
import torch
import torch.nn.functional as F


def attention_excess(scores):
    """Attention above the median. The median is the background level of a flat tail.

    Patches at or below it contribute nothing, so a mass cutoff no longer has to
    walk through thousands of near-ties to reach rho.
    """
    s = scores.float().clamp_min(0)
    if s.numel() == 0:
        return s
    return (s - s.median()).clamp_min(0)


def mass_keep(scores, rho):
    """Smallest index set whose scores cover at least rho of the total mass.

    scores are question-to-patch attention, one per visual patch. The returned
    indices follow score order. The caller writes a mask; emission stays in
    view and raster order. rho >= 1, or a zero total, keeps every patch.
    """
    s = scores.float().clamp_min(0)
    n = int(s.numel())
    everything = torch.arange(n, device=s.device)
    if n == 0 or float(rho) >= 1.0 or float(s.sum()) <= 0:
        return everything, n
    order = torch.argsort(s, descending=True, stable=True)
    covered = torch.cumsum(s[order], 0) / s.sum()
    k = int(torch.searchsorted(covered, covered.new_tensor(float(rho))).item()) + 1
    k = min(k, n)
    return order[:k], k


def otsu_threshold(x, bins=256):
    """Otsu's threshold on a 1-D sample: the split that maximises between-class variance."""
    x = x.float()
    lo, hi = float(x.min()), float(x.max())
    if hi <= lo:
        return lo
    hist = torch.histc(x, bins=bins, min=lo, max=hi)
    p = hist / hist.sum()
    centers = lo + (torch.arange(bins, device=x.device, dtype=torch.float32) + 0.5) * (hi - lo) / bins
    w0 = torch.cumsum(p, 0)
    m0 = torch.cumsum(p * centers, 0)
    w1 = 1.0 - w0
    mu0 = m0 / w0.clamp_min(1e-12)
    mu1 = (m0[-1] - m0) / w1.clamp_min(1e-12)
    between = w0 * w1 * (mu0 - mu1) ** 2
    between = between.masked_fill((w0 <= 0) | (w1 <= 0), -1.0)
    t = int(torch.argmax(between))
    return lo + (t + 1) * (hi - lo) / bins


def otsu_keep(scores):
    """Indices whose log-attention falls in Otsu's upper class.

    Question attention over a scene is a bright foreground on a dim background.
    Otsu's split of the log histogram separates the two with no count and no
    tuned threshold.
    """
    s = scores.float().clamp_min(0)
    pos = torch.where(s > 0)[0]
    if pos.numel() < 2:
        return pos
    ls = torch.log(s[pos])
    thr = otsu_threshold(ls)
    keep = pos[ls > thr]
    return keep if keep.numel() > 0 else pos


def rank_keep(scores, frac):
    """Top fraction of the pool by score. The count follows the pool size."""
    s = scores.float()
    n = int(s.numel())
    if n == 0:
        return torch.arange(0, device=s.device)
    k = max(1, min(n, int(round(float(frac) * n))))
    return torch.argsort(s, descending=True, stable=True)[:k]


def gap_keep(scores):
    """Keep the prefix before the largest drop in sorted log-attention."""
    s = scores.float().clamp_min(0)
    n = int(s.numel())
    if n < 3:
        return torch.arange(n, device=s.device)
    order = torch.argsort(s, descending=True, stable=True)
    ys = torch.log(s[order].clamp_min(1e-12))
    drop = ys[:-1] - ys[1:]
    k = int(torch.argmax(drop)) + 1
    return order[:k]


def z_keep(scores):
    """Log-attention above mean + one standard deviation."""
    s = scores.float().clamp_min(0)
    pos = torch.where(s > 0)[0]
    if pos.numel() < 2:
        return pos
    ls = torch.log(s[pos])
    thr = ls.mean() + ls.std(unbiased=False)
    keep = pos[ls > thr]
    return keep if keep.numel() > 0 else pos[:1]


def knee_keep(scores):
    """Indices before the knee of the sorted attention curve (Kneedle).

    The curve from the largest to the smallest attention is convex. The knee is
    the point farthest below the chord joining its two ends.
    """
    s = scores.float().clamp_min(0)
    n = int(s.numel())
    if n < 3:
        return torch.arange(n, device=s.device)
    order = torch.argsort(s, descending=True, stable=True)
    ys = s[order]
    rng = float(ys[0] - ys[-1])
    if rng <= 0:
        return order
    ys = (ys - ys[-1]) / rng
    xs = torch.arange(n, device=s.device, dtype=torch.float32) / (n - 1)
    below = (1.0 - xs) - ys
    k = int(torch.argmax(below)) + 1
    return order[:k]


def quotas(K, caps, weights=None, k_min=0):
    """Nonnegative integers summing to at most K, each at most caps[i]."""
    B = len(caps)
    caps = [int(c) for c in caps]
    if weights is None:
        raw = [1.0] * B
    else:
        raw = [float(w) for w in weights]
    k_min = min(int(k_min), min(caps) if caps else 0)
    quota = [min(k_min, c) for c in caps]
    remain = K - sum(quota)
    room = [c - q for c, q in zip(caps, quota)]
    w = [r if room[i] > 0 else 0.0 for i, r in enumerate(raw)]
    guard = 0
    while remain > 0 and sum(room) > 0 and guard < B + 2:
        guard += 1
        sw = sum(w)
        if sw <= 0:
            w = [1.0 if room[i] > 0 else 0.0 for i in range(B)]
            sw = sum(w)
        if sw <= 0:
            break
        exact = [remain * w[i] / sw for i in range(B)]
        give = [min(room[i], int(exact[i])) for i in range(B)]
        left = remain - sum(give)
        frac = sorted(((exact[i] - int(exact[i]), i) for i in range(B) if room[i] > give[i]), reverse=True)
        for _, i in frac:
            if left <= 0:
                break
            if give[i] < room[i]:
                give[i] += 1
                left -= 1
        for i in range(B):
            quota[i] += give[i]
            room[i] -= give[i]
            if room[i] <= 0:
                w[i] = 0.0
        remain = left
    return quota


def feature_medoids(feats, q, valid):
    """Approximate k-medoids on cosine distance. feats (N, C), valid (N,)."""
    idx = torch.where(valid)[0]
    q = int(q)
    if q <= 0 or idx.numel() == 0:
        return idx[:0]
    if idx.numel() <= q:
        return idx
    f = F.normalize(feats[idx].float(), dim=-1)
    M = f.shape[0]
    mean = F.normalize(f.mean(0), dim=-1)
    chosen = torch.empty(q, dtype=torch.long, device=f.device)
    chosen[0] = (f @ mean).argmax()
    min_dist = 1.0 - (f @ f[chosen[0]])
    min_dist[chosen[0]] = -1.0
    for t in range(1, q):
        far = min_dist.argmax()
        chosen[t] = far
        min_dist = torch.minimum(min_dist, 1.0 - (f @ f[far]))
        min_dist[far] = -1.0
    for _ in range(2):
        assign = (f @ f[chosen].T).argmax(-1)
        new = []
        for c in range(q):
            mem = torch.where(assign == c)[0]
            if mem.numel() == 0:
                new.append(chosen[c])
                continue
            cen = F.normalize(f[mem].mean(0), dim=-1)
            new.append(mem[(f[mem] @ cen).argmax()])
        chosen = torch.stack(new)
        chosen = torch.unique(chosen, sorted=False)
        if chosen.numel() < q:
            taken = torch.zeros(M, dtype=torch.bool, device=f.device)
            taken[chosen] = True
            dist = 1.0 - (f @ f[chosen].T).max(-1).values
            dist[taken] = -1.0
            extra = dist.topk(q - int(chosen.numel())).indices
            chosen = torch.cat([chosen, extra])
    return idx[chosen]


def effective_rank(feats, valid):
    """Participation ratio of singular values. feats (N, C)."""
    idx = torch.where(valid)[0]
    if idx.numel() < 2:
        return 1.0
    f = feats[idx].float()
    f = f - f.mean(0, keepdim=True)
    s = torch.linalg.svdvals(f)
    return float((s.sum() ** 2) / s.square().sum().clamp_min(1e-8))


def _component_anchors(vision, vsum, psum, vcnt, valid, parent):
    """Medoid pixel of each component, and the mean projector feature.

    The medoid is the member closest in cosine to the vision sum. Cosine is
    invariant to scaling, so this is the same pixel as the one closest to the mean.
    Ties keep the earliest pixel in raster order.
    """
    H, W, _ = vision.shape
    HW = H * W
    device = vision.device
    vis = vision.reshape(HW, -1).float()
    root = parent
    for _ in range(10):
        root = root[root]
    flat_valid = valid.reshape(-1)
    alive = flat_valid & (vcnt[root] > 0)
    if not bool(alive.any()):
        return torch.empty(0, dtype=torch.long, device=device), psum[:0]
    score = (F.normalize(vis, dim=-1) * F.normalize(vsum, dim=-1)[root]).sum(-1)
    score = torch.where(alive, score, torch.full_like(score, -2.0))
    maxs = torch.full((HW,), -3.0, device=device)
    maxs.scatter_reduce_(0, root, score, reduce="amax", include_self=True)
    idx = torch.arange(HW, device=device)
    cand = torch.where((score == maxs[root]) & alive, idx, torch.full_like(idx, HW))
    med = torch.full((HW,), HW, dtype=torch.long, device=device)
    med.scatter_reduce_(0, root, cand, reduce="amin", include_self=True)
    is_root = (root == idx) & (vcnt > 0)
    anchors = med[is_root]
    means = psum[is_root] / vcnt[is_root].clamp_min(1e-6).unsqueeze(-1)
    return anchors, means


def _ward_delta(psum, vcnt, ii, jj):
    """Increase in projector SSE from merging each pair. Pairs must be disjoint."""
    na = vcnt[ii].clamp_min(1e-6)
    nb = vcnt[jj].clamp_min(1e-6)
    diff = psum[ii] / na.unsqueeze(-1) - psum[jj] / nb.unsqueeze(-1)
    return (na * nb) / (na + nb) * diff.square().sum(-1)


def error_quotas(curves, caps, K, k_min):
    """Give each view at least k_min tokens, then spend the rest where the next merge costs the most.

    curves[v] lists Ward ΔE in the order the merges were accepted, from the full
    valid set down to k_min. Undoing the last merge is the first extra token.
    """
    import heapq

    caps = [int(c) for c in caps]
    quota = [min(int(k_min), c) for c in caps]
    if sum(quota) >= K:
        return quotas(K, caps, k_min=0)
    remain = K - sum(quota)
    heap = []
    for v, curve in enumerate(curves):
        q = quota[v]
        idx = caps[v] - q - 1
        if q < caps[v] and 0 <= idx < len(curve):
            heapq.heappush(heap, (-curve[idx], v))
    while remain > 0 and heap:
        neg, v = heapq.heappop(heap)
        if -neg <= 1e-6:
            break
        quota[v] += 1
        remain -= 1
        q = quota[v]
        idx = caps[v] - q - 1
        if q < caps[v] and 0 <= idx < len(curves[v]):
            heapq.heappush(heap, (-curves[v][idx], v))
    if remain > 0:
        room = [c - q for c, q in zip(caps, quota)]
        extra = quotas(remain, room)
        quota = [q + e for q, e in zip(quota, extra)]
    return quota


def patch_median_depth(crop, patchsize):
    """Median positive depth inside each patch. crop is (B, Hpix, Wpix), metres."""
    ps = int(patchsize)
    B = crop.shape[0]
    h, w = crop.shape[-2] // ps, crop.shape[-1] // ps
    pix = crop[:, : h * ps, : w * ps]
    pix = pix.reshape(B, h, ps, w, ps).permute(0, 1, 3, 2, 4).reshape(B, h, w, ps * ps)
    pix = pix.masked_fill(pix <= 0, float("nan"))
    med = torch.nanmedian(pix, dim=-1).values
    return torch.nan_to_num(med, nan=0.0)


def _edge_boundary(depth, ea, eb, eps=1e-6):
    """Soft boundary on each original 4-neighbor edge.

    g = |log(d_i+ε) - log(d_j+ε)|. Per view, τ = median(g) + 3 MAD(g).
    b = clip((g-τ)/(τ+ε), 0, 1). The written range is the unit interval.
    """
    d = depth.reshape(-1).float()
    g = (d[ea] + eps).log().sub((d[eb] + eps).log()).abs()
    med = g.median()
    mad = (g - med).abs().median()
    tau = med + 3.0 * mad
    b = ((g - tau) / (tau + eps)).clamp(0.0, 1.0)
    return b, float(med), float(mad), float(tau)


def voxel_skeleton_wins(xyz, view_of_point, B, K, voxel_ratio=0.4):
    """How many voxel skeletons each view wins, CoVeR's stage-1 rule.

    xyz (M, 3) world positions of the candidate points, view_of_point (M,).
    The voxel size is binary-searched so about voxel_ratio*K voxels are
    occupied. Each voxel elects the point nearest its leave-one-out centroid
    (lowest index on ties); the electing view gets one win.
    """
    M = xyz.shape[0]
    device = xyz.device
    n_voxel = max(1, int(K * voxel_ratio))
    lo, hi = 0.02, 5.0
    mid = (lo + hi) / 2
    for _ in range(16):
        mid = (lo + hi) / 2
        G = torch.unique(torch.floor(xyz / mid).long(), dim=0).shape[0]
        if G > n_voxel * 1.05:
            lo = mid
        elif G < n_voxel * 0.95:
            hi = mid
        else:
            break
    vids = torch.floor(xyz / mid).long()
    _, lab = torch.unique(vids, dim=0, return_inverse=True)
    G = int(lab.max()) + 1
    cnt = torch.bincount(lab, minlength=G).float()
    s = torch.zeros(G, 3, device=device)
    s.scatter_add_(0, lab[:, None].expand(-1, 3), xyz)
    mean_others = (s[lab] - xyz) / (cnt[lab].clamp(min=2) - 1).unsqueeze(-1)
    key = -(xyz - mean_others).norm(dim=-1)
    ext = torch.full((G,), float("-inf"), device=device)
    ext.scatter_reduce_(0, lab, key, reduce="amax", include_self=True)
    is_skel = key == ext[lab]
    tid = torch.arange(M, device=device)
    first = torch.full((G,), M, dtype=torch.long, device=device)
    first.scatter_reduce_(0, lab, torch.where(is_skel, tid, torch.full_like(tid, M)),
                          reduce="amin", include_self=True)
    wins = torch.bincount(view_of_point[first], minlength=B).float()
    return wins


def local_merge(vision, proj, valid, q, record_de=False, depth=None, boundary_lambda=1.0, boundary_stats=None,
                return_labels=False):
    """Merge 4-neighbor, feature-similar tokens until q remain.

    vision, proj: (H, W, C). The emitted feature is the mean of the projector
    features in the component, written later onto the medoid pixel.
    record_de returns the Ward ΔE of each accepted merge and skips anchors.
    depth (H, W), when given, changes only the pair score:
    S(A,B) = cos(mean f_A, mean f_B) - λ * mean b over original edges between A and B.
    return_labels additionally returns, in anchor order, the component root ids,
    member counts, and the per-pixel root map (for 3D centroids).
    """
    H, W, _ = vision.shape
    HW = H * W
    device = vision.device
    flat_valid = valid.reshape(-1)
    parent = torch.arange(HW, device=device)
    vsum = vision.reshape(HW, -1).float().clone()
    psum = proj.reshape(HW, -1).float().clone()
    vcnt = flat_valid.float().clone()
    alive_n = int(flat_valid.sum())
    costs = []
    if alive_n <= q:
        if record_de:
            return costs
        idx = torch.where(flat_valid)[0]
        if return_labels:
            return idx, psum[idx], idx, torch.ones_like(idx, dtype=torch.float), parent
        return idx, psum[idx]

    right = valid[:, :-1] & valid[:, 1:]
    down = valid[:-1, :] & valid[1:, :]
    ry, rx = torch.where(right)
    dy, dx = torch.where(down)
    ea = torch.cat([ry * W + rx, dy * W + dx])
    eb = torch.cat([ry * W + rx + 1, (dy + 1) * W + dx])
    if ea.numel() == 0:
        if record_de:
            return costs
        idx = torch.where(flat_valid)[0][:q]
        if return_labels:
            return idx, psum[idx], idx, torch.ones_like(idx, dtype=torch.float), parent
        return idx, psum[idx]

    b_edge = None
    if depth is not None:
        b_edge, g_med, g_mad, tau = _edge_boundary(depth, ea, eb)
        if boundary_stats is not None:
            boundary_stats.append({
                "g_median": g_med,
                "g_mad": g_mad,
                "tau": tau,
                "b_mean": float(b_edge.mean()),
            })

    def compress():
        # pointer doubling: 10 rounds reach any chain in a 729-pixel grid
        p = parent.clone()
        for _ in range(10):
            p = p[p]
        return p

    while alive_n > q:
        root = compress()
        ra, rb = root[ea], root[eb]
        differ = ra != rb
        if not bool(differ.any()):
            break
        bf = None if b_edge is None else b_edge[differ]
        ra, rb = ra[differ], rb[differ]
        swap = ra > rb
        a = torch.where(swap, rb, ra)
        b = torch.where(swap, ra, rb)
        rf = F.normalize(vsum / vcnt.clamp_min(1e-6).unsqueeze(-1), dim=-1)
        sims = (rf[a] * rf[b]).sum(-1)
        keys = a * HW + b
        uniq, inv = torch.unique(keys, return_inverse=True)
        maxsim = torch.full((uniq.numel(),), -2.0, device=device)
        maxsim.scatter_reduce_(0, inv, sims, reduce="amax", include_self=True)
        if bf is None:
            score = maxsim
        else:
            bsum = torch.zeros(uniq.shape[0], device=device)
            bsum.scatter_reduce_(0, inv, bf, reduce="sum", include_self=True)
            bcnt = torch.zeros(uniq.shape[0], device=device)
            bcnt.scatter_reduce_(0, inv, torch.ones_like(bf), reduce="sum", include_self=True)
            score = maxsim - float(boundary_lambda) * (bsum / bcnt.clamp_min(1))
        order = torch.argsort(score, descending=True)
        ua = uniq // HW
        ub = uniq % HW
        order_cpu = order.tolist()
        ua_cpu = ua.tolist()
        ub_cpu = ub.tolist()
        used = set()
        keep_i, keep_j = [], []
        for t in order_cpu:
            if alive_n - len(keep_i) <= q:
                break
            i, j = ua_cpu[t], ub_cpu[t]
            if i in used or j in used or i == j:
                continue
            used.add(i)
            used.add(j)
            keep_i.append(i)
            keep_j.append(j)
        if not keep_i:
            break
        ii = torch.tensor(keep_i, device=device, dtype=torch.long)
        jj = torch.tensor(keep_j, device=device, dtype=torch.long)
        if record_de:
            costs.extend(float(x) for x in _ward_delta(psum, vcnt, ii, jj).tolist())
        parent[jj] = ii
        vsum.index_add_(0, ii, vsum[jj])
        psum.index_add_(0, ii, psum[jj])
        vcnt.index_add_(0, ii, vcnt[jj])
        vsum[jj] = 0
        psum[jj] = 0
        vcnt[jj] = 0
        alive_n -= len(keep_i)
    if record_de:
        return costs
    if return_labels:
        anchors, means = _component_anchors(vision, vsum, psum, vcnt, valid, parent)
        root = parent
        for _ in range(10):
            root = root[root]
        idx = torch.arange(HW, device=device)
        is_root = (root == idx) & (vcnt > 0)
        root_ids = torch.where(is_root)[0]
        return anchors, means, root_ids, vcnt[is_root], root
    return _component_anchors(vision, vsum, psum, vcnt, valid, parent)


def seeded_local_merge(vision, proj, valid, seeds, depth=None, boundary_lambda=1.0, return_labels=False):
    """Grow one region per seed. There is no target count.

    The pair score is the P5b score: cosine of the vision means, minus
    boundary_lambda times the mean depth-boundary weight of the edges between
    the groups. A round merges disjoint pairs, highest score first, and a
    group merges at most once per round.

    A pair is eligible only when exactly one side already contains a seed, so
    two seeded groups never join and a connected region with no seed stays as
    its original patches. Returned anchors are in raster order. Each token is
    the mean projector feature of its group.
    """
    H, W, _ = vision.shape
    HW = H * W
    device = vision.device
    flat_valid = valid.reshape(-1)
    seed = (seeds.reshape(-1) & flat_valid).clone()
    parent = torch.arange(HW, device=device)
    vsum = vision.reshape(HW, -1).float().clone()
    psum = proj.reshape(HW, -1).float().clone()
    vcnt = flat_valid.float().clone()
    if int(flat_valid.sum()) == 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, psum[:0]

    right = valid[:, :-1] & valid[:, 1:]
    down = valid[:-1, :] & valid[1:, :]
    ry, rx = torch.where(right)
    dy, dx = torch.where(down)
    ea = torch.cat([ry * W + rx, dy * W + dx])
    eb = torch.cat([ry * W + rx + 1, (dy + 1) * W + dx])
    if ea.numel() == 0:
        anchors, means = _component_anchors(vision, vsum, psum, vcnt, valid, parent)
        order = torch.argsort(anchors)
        return anchors[order], means[order]

    b_edge = None if depth is None else _edge_boundary(depth, ea, eb)[0]

    def compress():
        p = parent.clone()
        for _ in range(10):
            p = p[p]
        return p

    for _ in range(HW):
        root = compress()
        ra, rb = root[ea], root[eb]
        differ = ra != rb
        if not bool(differ.any()):
            break
        sa = seed[ra]
        sb = seed[rb]
        eligible = differ & (sa ^ sb)
        if not bool(eligible.any()):
            break
        bf = None if b_edge is None else b_edge[eligible]
        ra, rb = ra[eligible], rb[eligible]
        swap = ra > rb
        a = torch.where(swap, rb, ra)
        b = torch.where(swap, ra, rb)
        rf = F.normalize(vsum / vcnt.clamp_min(1e-6).unsqueeze(-1), dim=-1)
        sims = (rf[a] * rf[b]).sum(-1)
        keys = a * HW + b
        uniq, inv = torch.unique(keys, return_inverse=True)
        maxsim = torch.full((uniq.numel(),), -2.0, device=device)
        maxsim.scatter_reduce_(0, inv, sims, reduce="amax", include_self=True)
        if bf is None:
            score = maxsim
        else:
            bsum = torch.zeros(uniq.shape[0], device=device)
            bsum.scatter_reduce_(0, inv, bf, reduce="sum", include_self=True)
            bcnt = torch.zeros(uniq.shape[0], device=device)
            bcnt.scatter_reduce_(0, inv, torch.ones_like(bf), reduce="sum", include_self=True)
            score = maxsim - float(boundary_lambda) * (bsum / bcnt.clamp_min(1))
        order = torch.argsort(score, descending=True)
        ua = uniq // HW
        ub = uniq % HW
        used = set()
        keep_i, keep_j = [], []
        for t in order.tolist():
            i, j = int(ua[t]), int(ub[t])
            if i in used or j in used or i == j:
                continue
            si = bool(seed[i].item())
            sj = bool(seed[j].item())
            if (si and sj) or not (si or sj):
                continue
            used.add(i)
            used.add(j)
            keep_i.append(i)
            keep_j.append(j)
        if not keep_i:
            break
        ii = torch.tensor(keep_i, device=device, dtype=torch.long)
        jj = torch.tensor(keep_j, device=device, dtype=torch.long)
        parent[jj] = ii
        joined = seed[ii] | seed[jj]
        seed[ii] = joined
        seed[jj] = False
        vsum.index_add_(0, ii, vsum[jj])
        psum.index_add_(0, ii, psum[jj])
        vcnt.index_add_(0, ii, vcnt[jj])
        vsum[jj] = 0
        psum[jj] = 0
        vcnt[jj] = 0
    anchors, means = _component_anchors(vision, vsum, psum, vcnt, valid, parent)
    order = torch.argsort(anchors)
    anchors, means = anchors[order], means[order]
    if not return_labels:
        return anchors, means
    root = parent
    for _ in range(10):
        root = root[root]
    return anchors, means, root.view(H, W)


def inspect_seed_absorption():
    """Show that one seed absorbs every connected patch, including a second object.

    This is not an accuracy result. The right half is an orthogonal feature,
    and it is still one component with the left half because the two halves touch.
    A one-column gap keeps the unseeded object as its original patches.
    """
    H, W = 6, 8
    vision = torch.zeros(H, W, 2)
    vision[:, :4, 0] = 1
    vision[:, 4:, 1] = 1
    valid = torch.ones(H, W, dtype=torch.bool)
    seeds = torch.zeros(H, W, dtype=torch.bool)
    seeds[3, 1] = True
    _, _, labels = seeded_local_merge(vision, vision.clone(), valid, seeds, return_labels=True)
    flat = labels.reshape(-1)
    n_comp = int(torch.unique(flat).numel())
    gapped = valid.clone()
    gapped[:, 3:5] = False
    vision_g = vision.clone()
    _, _, labels_g = seeded_local_merge(vision_g, vision_g.clone(), gapped, seeds, return_labels=True)
    right = labels_g[:, 5:]
    return {
        "connected": {
            "components": n_comp,
            "labels": labels.tolist(),
            "note": "one seed, two orthogonal halves, no gap",
        },
        "gapped": {
            "components": int(torch.unique(labels_g[gapped]).numel()),
            "right_components": int(torch.unique(right).numel()),
            "labels": labels_g.tolist(),
            "note": "the unseeded half stays as original patches",
        },
    }


def cross_view_dedup(centroids, counts, K):
    """One component per occupied 3D voxel, about K voxels.

    centroids (M, 3) component positions, counts (M,) member pixels.
    The voxel size is binary-searched so about K voxels are occupied. Each
    voxel keeps its largest component (earliest on ties). The kept set is then
    trimmed to exactly K by dropping the smallest keepers, or topped up with
    the largest dropped components.
    Returns a bool mask (M,) of kept components.
    """
    M = centroids.shape[0]
    device = centroids.device
    if M <= K:
        return torch.ones(M, dtype=torch.bool, device=device)
    lo, hi = 0.02, 5.0
    mid = (lo + hi) / 2
    for _ in range(16):
        mid = (lo + hi) / 2
        G = torch.unique(torch.floor(centroids / mid).long(), dim=0).shape[0]
        if G > K * 1.02:
            lo = mid
        elif G < K * 0.98:
            hi = mid
        else:
            break
    vids = torch.floor(centroids / mid).long()
    _, lab = torch.unique(vids, dim=0, return_inverse=True)
    G = int(lab.max()) + 1
    vmax = torch.full((G,), float("-inf"), device=device)
    vmax.scatter_reduce_(0, lab, counts.float(), reduce="amax", include_self=True)
    is_top = counts.float() == vmax[lab]
    gid = torch.arange(M, device=device)
    first = torch.full((G,), M, dtype=torch.long, device=device)
    first.scatter_reduce_(0, lab, torch.where(is_top, gid, torch.full_like(gid, M)),
                          reduce="amin", include_self=True)
    keep = torch.zeros(M, dtype=torch.bool, device=device)
    keep[first] = True
    n = int(keep.sum())
    if n > K:
        kept_idx = torch.where(keep)[0]
        order = torch.argsort(counts[kept_idx].float() * (M + 1) - kept_idx.float(), descending=True)
        keep[:] = False
        keep[kept_idx[order[:K]]] = True
    elif n < K:
        rest = torch.where(~keep)[0]
        order = torch.argsort(counts[rest].float() * (M + 1) - rest.float(), descending=True)
        keep[rest[order[: K - n]]] = True
    return keep


def _integral(feat, valid):
    """feat (H, W, C) -> padded inclusive sums of feat, ||feat||^2, and count."""
    H, W, C = feat.shape
    f = feat.float() * valid.unsqueeze(-1).float()
    n2 = f.square().sum(-1)
    cnt = valid.float()
    sum_f = f.new_zeros(H + 1, W + 1, C)
    sum_n = n2.new_zeros(H + 1, W + 1)
    sum_c = cnt.new_zeros(H + 1, W + 1)
    sum_f[1:, 1:] = f.cumsum(0).cumsum(1)
    sum_n[1:, 1:] = n2.cumsum(0).cumsum(1)
    sum_c[1:, 1:] = cnt.cumsum(0).cumsum(1)
    return sum_f, sum_n, sum_c


def _box_stats(sum_f, sum_n, sum_c, boxes):
    """boxes (L, 4) int -> feature sum (L, C), sse scalar (L,), count (L,)."""
    y0, x0, y1, x1 = boxes.T
    s = sum_f[y1, x1] - sum_f[y0, x1] - sum_f[y1, x0] + sum_f[y0, x0]
    n2 = sum_n[y1, x1] - sum_n[y0, x1] - sum_n[y1, x0] + sum_n[y0, x0]
    n = sum_c[y1, x1] - sum_c[y0, x1] - sum_c[y1, x0] + sum_c[y0, x0]
    sse = n2 - s.square().sum(-1) / n.clamp_min(1)
    sse = torch.where(n > 0, sse, torch.zeros_like(sse))
    return s, sse, n


def _child_boxes(boxes, two):
    """Four or two children per box. Invalid (empty) children have y0==y1."""
    y0, x0, y1, x1 = boxes.T
    h, w = y1 - y0, x1 - x0
    ym, xm = y0 + torch.div(h, 2, rounding_mode="floor"), x0 + torch.div(w, 2, rounding_mode="floor")
    if two:
        wide = (w >= h) & (w > 1)
        tall = ~wide & (h > 1)
        c0 = torch.stack([
            torch.where(wide, y0, y0), torch.where(wide, x0, x0),
            torch.where(wide, y1, ym), torch.where(wide, xm, x1),
        ], -1)
        c1 = torch.stack([
            torch.where(wide, y0, ym), torch.where(wide, xm, x0),
            torch.where(wide, y1, y1), torch.where(wide, x1, x1),
        ], -1)
        none = ~(wide | tall)
        c0[none] = torch.stack([y0, x0, y0, x0], -1)[none]
        c1[none] = c0[none]
        return [c0, c1]
    kids = [
        torch.stack([y0, x0, ym, xm], -1),
        torch.stack([y0, xm, ym, x1], -1),
        torch.stack([ym, x0, y1, xm], -1),
        torch.stack([ym, xm, y1, x1], -1),
    ]
    # a 1-pixel side collapses; caller drops empty counts
    return kids


def quadtree_pool(proj, valid, q):
    """Split the cell whose split most reduces feature SSE per new token.

    Returns anchors (first valid pixel of each leaf) and the leaf mean.
    """
    H, W, _ = proj.shape
    device = proj.device
    sum_f, sum_n, sum_c = _integral(proj, valid)
    if float(sum_c[H, W]) <= 0 or q <= 0:
        return torch.empty(0, dtype=torch.long, device=device), proj.new_zeros(0, proj.shape[-1])
    leaves = torch.tensor([[0, 0, H, W]], device=device, dtype=torch.long)

    while leaves.shape[0] < q:
        need = q - leaves.shape[0]
        two = need < 3
        kids = _child_boxes(leaves, two=two)
        _, sse, n = _box_stats(sum_f, sum_n, sum_c, leaves)
        kid_sse, kid_n = [], []
        for c in kids:
            _, cs, cn = _box_stats(sum_f, sum_n, sum_c, c)
            kid_sse.append(cs)
            kid_n.append(cn)
        kid_sse = torch.stack(kid_sse)
        kid_n = torch.stack(kid_n)
        usable = kid_n > 0
        n_kids = usable.sum(0)
        e_kids = (kid_sse * usable).sum(0)
        gain = (sse - e_kids) / (n_kids - 1).clamp_min(1).float()
        gain = torch.where(n_kids >= 2, gain, torch.full_like(gain, -1e9))
        pick = int(gain.argmax())
        if float(gain[pick]) < -1e8:
            break
        chosen = [kids[i][pick] for i in range(len(kids)) if bool(usable[i, pick])]
        keep = torch.ones(leaves.shape[0], dtype=torch.bool, device=device)
        keep[pick] = False
        leaves = torch.cat([leaves[keep], torch.stack(chosen)], 0)

    s, _, n = _box_stats(sum_f, sum_n, sum_c, leaves)
    anchors, means = [], []
    for i in range(leaves.shape[0]):
        if float(n[i]) <= 0:
            continue
        y0, x0, y1, x1 = [int(v) for v in leaves[i].tolist()]
        yy, xx = torch.where(valid[y0:y1, x0:x1])
        if yy.numel() == 0:
            continue
        anchors.append((y0 + int(yy[0])) * W + (x0 + int(xx[0])))
        means.append(s[i] / n[i])
    if not anchors:
        return torch.empty(0, dtype=torch.long, device=device), proj.new_zeros(0, proj.shape[-1])
    return torch.tensor(anchors, device=device), torch.stack(means)


def _pair_distortion(u, root, usum, vcnt, pa, pb):
    """90th percentile of 1 - cos(u_i, direction of A∪B), over members of both groups.

    Two singletons have the same cosine to their sum, so the percentile is
    1 - sqrt((1+cos)/2) with no gather. Larger groups are padded and scored
    in one quantile.
    """
    cos = F.cosine_similarity(usum[pa], usum[pb], dim=-1)
    out = 1.0 - torch.sqrt(((1.0 + cos).clamp_min(0) / 2.0))
    rest = torch.where((vcnt[pa] != 1) | (vcnt[pb] != 1))[0]
    if rest.numel() == 0:
        return out
    device = u.device
    HW = root.shape[0]
    mu = F.normalize(usum[pa[rest]] + usum[pb[rest]], dim=-1)
    roots = torch.unique(torch.cat([pa[rest], pb[rest]]))
    pix = torch.where(torch.isin(root, roots))[0]
    rid = root[pix]
    order = torch.argsort(rid)
    pix, rid = pix[order], rid[order]
    change = torch.ones(rid.shape[0], dtype=torch.bool, device=device)
    change[1:] = rid[1:] != rid[:-1]
    starts = torch.where(change)[0]
    ends = torch.cat([starts[1:], rid.new_tensor([rid.shape[0]])])
    lengths = ends - starts
    row_of = torch.full((HW,), -1, dtype=torch.long, device=device)
    row_of[rid[starts]] = torch.arange(starts.shape[0], device=device)
    pos = torch.arange(rid.shape[0], device=device) - starts[row_of[rid]]
    max_g = int(lengths.max())
    table = torch.zeros(starts.shape[0], max_g, dtype=torch.long, device=device)
    table[row_of[rid], pos] = pix
    ra, rb = row_of[pa[rest]], row_of[pb[rest]]
    la, lb = lengths[ra], lengths[rb]
    nrest = rest.shape[0]
    max_n = int((la + lb).max())
    cols = torch.arange(max_g, device=device)
    a_mask = cols[None, :] < la[:, None]
    b_mask = cols[None, :] < lb[:, None]
    idx = torch.zeros(nrest, max_n, dtype=torch.long, device=device)
    mask = torch.zeros(nrest, max_n, dtype=torch.bool, device=device)
    idx[:, :max_g][a_mask] = table[ra][a_mask]
    mask[:, :max_g][a_mask] = True
    dest = (la[:, None] + cols[None, :])[b_mask]
    rows = torch.arange(nrest, device=device)[:, None].expand(nrest, max_g)[b_mask]
    idx[rows, dest] = table[rb][b_mask]
    mask[rows, dest] = True
    # score in chunks so a wide feature does not build one giant gather
    chunk = max(1, int(3.2e7 // max(1, max_n * u.shape[-1] * 4)))
    q = torch.empty(nrest, device=device)
    for s in range(0, nrest, chunk):
        e = min(nrest, s + chunk)
        dist = 1.0 - (u[idx[s:e]] * mu[s:e, None, :]).sum(-1)
        dist = dist.masked_fill(~mask[s:e], float("nan"))
        q[s:e] = torch.nan_to_num(torch.nanquantile(dist, 0.90, dim=1), nan=1e9)
    out = out.clone()
    out[rest] = q
    return out


def adaptive_local_merge(vision, proj, valid, depth, tau_f, tau_d):
    """Merge 4-neighbors while the union stays coherent and off a depth edge.

    Stops when no adjacent pair has 90th-percentile feature distortion ≤ τ_f
    and mean boundary score ≤ τ_d. Returns anchors, projector means, raw
    feature means, member counts, and the per-pixel root map.
    """
    H, W, _ = vision.shape
    HW = H * W
    device = vision.device
    flat_valid = valid.reshape(-1)
    parent = torch.arange(HW, device=device)
    raw = vision.reshape(HW, -1).float()
    u = F.normalize(raw, dim=-1)
    u = torch.where(flat_valid[:, None], u, torch.zeros_like(u))
    usum = u.clone()
    vsum = raw.clone()
    psum = proj.reshape(HW, -1).float().clone()
    vcnt = flat_valid.float().clone()
    alive_n = int(flat_valid.sum())
    empty = torch.empty(0, dtype=torch.long, device=device)
    if alive_n == 0:
        return empty, psum[:0], vsum[:0], vcnt[:0], parent

    right = valid[:, :-1] & valid[:, 1:]
    down = valid[:-1, :] & valid[1:, :]
    ry, rx = torch.where(right)
    dy, dx = torch.where(down)
    if ry.numel() + dy.numel() == 0:
        anchors, means = _component_anchors(vision, vsum, psum, vcnt, valid, parent)
        return anchors, means, vsum[anchors], vcnt[anchors], parent
    ea = torch.cat([ry * W + rx, dy * W + dx])
    eb = torch.cat([ry * W + rx + 1, (dy + 1) * W + dx])
    b_edge, _, _, _ = _edge_boundary(depth, ea, eb)

    def compress():
        p = parent.clone()
        for _ in range(10):
            p = p[p]
        return p

    guard = 0
    while guard < HW:
        guard += 1
        root = compress()
        ra, rb = root[ea], root[eb]
        differ = ra != rb
        if not bool(differ.any()):
            break
        bf = b_edge[differ]
        ra, rb = ra[differ], rb[differ]
        swap = ra > rb
        a = torch.where(swap, rb, ra)
        b = torch.where(swap, ra, rb)
        keys = a * HW + b
        uniq, inv = torch.unique(keys, return_inverse=True)
        bsum = torch.zeros(uniq.shape[0], device=device)
        bsum.scatter_reduce_(0, inv, bf, reduce="sum", include_self=True)
        bcnt = torch.zeros(uniq.shape[0], device=device)
        bcnt.scatter_reduce_(0, inv, torch.ones_like(bf), reduce="sum", include_self=True)
        boundary = bsum / bcnt.clamp_min(1)
        keep_edge = boundary <= float(tau_d)
        if not bool(keep_edge.any()):
            break
        pa, pb = (uniq // HW)[keep_edge], (uniq % HW)[keep_edge]
        distortion = _pair_distortion(u, root, usum, vcnt, pa, pb)
        ok = distortion <= float(tau_f)
        if not bool(ok.any()):
            break
        pa, pb = pa[ok], pb[ok]
        sim = F.cosine_similarity(vsum[pa], vsum[pb], dim=-1)
        order = torch.argsort(sim, descending=True, stable=True)
        used = set()
        keep_i, keep_j = [], []
        pa_l, pb_l = pa.tolist(), pb.tolist()
        for t in order.tolist():
            i, j = pa_l[t], pb_l[t]
            if i in used or j in used or i == j:
                continue
            used.add(i)
            used.add(j)
            keep_i.append(i)
            keep_j.append(j)
        if not keep_i:
            break
        ii = torch.tensor(keep_i, device=device, dtype=torch.long)
        jj = torch.tensor(keep_j, device=device, dtype=torch.long)
        parent[jj] = ii
        for acc in (usum, vsum, psum):
            acc.index_add_(0, ii, acc[jj])
            acc[jj] = 0
        vcnt.index_add_(0, ii, vcnt[jj])
        vcnt[jj] = 0
        alive_n -= len(keep_i)
    if parent.device != vision.device:
        parent = parent.to(vision.device)
        vsum = vsum.to(vision.device)
        psum = psum.to(vision.device)
        vcnt = vcnt.to(vision.device)
    device = vision.device
    anchors, means = _component_anchors(vision, vsum, psum, vcnt, valid, parent)
    root = compress()
    idx = torch.arange(HW, device=device)
    is_root = (root == idx) & (vcnt > 0)
    feat = vsum[is_root] / vcnt[is_root].clamp_min(1).unsqueeze(-1)
    counts = vcnt[is_root]
    return anchors, means, feat, counts, root


def coverage_dedup(points, counts, features, views, anchors, eps, tau_overlap, tau_sem,
                   packed=None, spans=None):
    """Drop C when a larger already-kept component in another view covers its points.

    points is a list of (n_i, 3) tensors. Ties in size break by view, then anchor,
    so the earlier view is tested first and becomes the representative.
    packed + spans=(starts, ends) is the same point set without one tensor per
    component. Returns a bool mask over the input components.
    """
    if packed is None:
        m = len(points)
    else:
        m = len(spans[0])
    device = features.device
    keep = torch.zeros(m, dtype=torch.bool)
    if m == 0 or float(eps) <= 0:
        return keep.to(device)
    eps = float(eps)
    feat = F.normalize(features.float(), dim=-1).detach()
    counts_c = counts.detach().float().cpu().tolist()
    views_c = [int(v) for v in views.detach().cpu().tolist()]
    anchors_c = [int(a) for a in anchors.detach().cpu().tolist()]
    if packed is None:
        packed = torch.cat([p.detach().float().reshape(-1, 3) for p in points], 0)
        sizes = [int(p.reshape(-1, 3).shape[0]) for p in points]
        offs = [0]
        for s in sizes:
            offs.append(offs[-1] + s)
        span_s, span_e = offs[:-1], offs[1:]
    else:
        span_s, span_e = spans
    coords = torch.floor(packed.detach().float().cpu() / eps).to(torch.int32).numpy()
    cells_of = []
    for s, e in zip(span_s, span_e):
        if e == s + 1:
            c = coords[s]
            cells_of.append([(int(c[0]), int(c[1]), int(c[2]))])
        else:
            cells_of.append(list({(int(coords[j, 0]), int(coords[j, 1]), int(coords[j, 2]))
                                  for j in range(s, e)}))
    order = sorted(range(m), key=lambda i: (-counts_c[i], views_c[i], anchors_c[i]))
    grid = {}
    kept_ids = []
    for i in order:
        cells = cells_of[i]
        cand = set()
        for x, y, z in cells:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        hit = grid.get((x + dx, y + dy, z + dz))
                        if hit:
                            cand.update(hit)
        redundant = False
        if cand:
            ids = [kept_ids[s] for s in cand if views_c[kept_ids[s]] != views_c[i]]
            if ids:
                idt = torch.tensor(ids, device=feat.device)
                dots = feat[idt] @ feat[i]
                hit = torch.where(dots >= float(tau_sem))[0]
                s0, e0 = span_s[i], span_e[i]
                for h in hit.tolist():
                    r = ids[h]
                    sr, er = span_s[r], span_e[r]
                    near = _frac_near(packed, s0, e0, sr, er, eps)
                    if near >= float(tau_overlap):
                        redundant = True
                        break
        if redundant:
            continue
        slot = len(kept_ids)
        kept_ids.append(i)
        keep[i] = True
        for x, y, z in cells:
            grid.setdefault((x, y, z), []).append(slot)
    return keep.to(device)


def _frac_near(packed, s0, e0, s1, e1, eps):
    """Fraction of packed[s0:e0] whose nearest point in packed[s1:e1] is < eps."""
    a = packed[s0:e0].float()
    b = packed[s1:e1].float()
    if a.device.type != "cpu":
        a, b = a.cpu(), b.cpu()
    return float((torch.cdist(a, b).amin(1) < eps).float().mean())


def compress_views(vision, proj, valid, mode, K, depth=None, boundary_lambda=1.0, quota_weights=None,
                   xyz=None, dedup_alpha=2.0, tau_f=0.05, tau_d=0.0, eps_xyz=0.10,
                   tau_overlap=0.70, tau_sem=0.80):
    """Per-view compression.

    vision (B, N, C), proj (B, N, D), valid (B, N) bool.
    xyz (B, N, 3) world patch positions, needed by p5x.
    Returns mask (B, N) and proj with pooled features written at anchors.
    """
    B, N, _ = vision.shape
    H = W = int(N ** 0.5)
    device = proj.device
    v = vision.reshape(B, H, W, -1)
    p = proj.reshape(B, H, W, -1).clone()
    m = valid.reshape(B, H, W)
    caps = [int(m[b].sum()) for b in range(B)]
    if mode == "tome":
        # Same local distortion merge as p5d, without the cross-view coverage
        # pass. That pass walks a Python voxel grid and only drops a few percent
        # of components. The question cutoff still decides what is kept.
        if depth is None:
            raise ValueError("tome requires per-patch depth")
        mask = torch.zeros(B, N, dtype=torch.bool, device=device)
        flat_p = p.reshape(B, N, -1)
        kept = []
        for b in range(B):
            anc, means, _, _, _ = adaptive_local_merge(
                v[b], p[b], m[b], depth[b], tau_f, tau_d)
            if anc.numel() == 0:
                kept.append(0)
                continue
            flat_p[b, anc] = means.to(flat_p.dtype)
            mask[b, anc] = True
            kept.append(int(anc.numel()))
        info = {"quotas": kept, "kept": int(mask.sum()), "before_dedup": int(sum(kept))}
        return mask, flat_p, info
    if mode == "p5d":
        if depth is None or xyz is None:
            raise ValueError("p5d requires per-patch depth and 3D positions")
        mask = torch.zeros(B, N, dtype=torch.bool, device=device)
        flat_p = p.reshape(B, N, -1)
        blocks, span_s, span_e = [], [], []
        counts, feats, views, anchors, tokens = [], [], [], [], []
        cursor = 0
        for b in range(B):
            anc, means, feat, cnt, root = adaptive_local_merge(
                v[b], p[b], m[b], depth[b], tau_f, tau_d)
            if anc.numel() == 0:
                continue
            pos = xyz[b].reshape(N, 3).float()
            mv = m[b].reshape(-1)
            comp = root[anc]
            pix = torch.where(mv)[0]
            rid = root[pix]
            inv = torch.full((N,), -1, dtype=torch.long, device=device)
            inv[comp] = torch.arange(anc.numel(), device=device)
            slot = inv[rid]
            good = slot >= 0
            pix, slot = pix[good], slot[good]
            order = torch.argsort(slot)
            pix, slot = pix[order], slot[order]
            change = torch.ones(slot.numel(), dtype=torch.bool, device=device)
            if slot.numel() > 1:
                change[1:] = slot[1:] != slot[:-1]
            starts = torch.where(change)[0]
            ends = torch.cat([starts[1:], slot.new_tensor([slot.numel()])])
            ordered = pos[pix]
            blocks.append(ordered)
            span_s.extend((cursor + int(s)) for s in starts.tolist())
            span_e.extend((cursor + int(e)) for e in ends.tolist())
            cursor += int(ordered.shape[0])
            tokens.append(means)
            counts.append(cnt)
            feats.append(feat)
            views.append(torch.full((anc.numel(),), b, dtype=torch.long, device=device))
            anchors.append(anc)
        n_before = sum(int(a.numel()) for a in anchors)
        if n_before == 0:
            return mask, flat_p.reshape(B, N, -1), {"quotas": [0] * B, "kept": 0, "before_dedup": 0}
        keep = coverage_dedup(
            [], torch.cat(counts), torch.cat(feats), torch.cat(views), torch.cat(anchors),
            eps_xyz, tau_overlap, tau_sem,
            packed=torch.cat(blocks, 0), spans=(span_s, span_e))
        vb = torch.cat(views)[keep]
        ab = torch.cat(anchors)[keep]
        tb = torch.cat(tokens)[keep]
        flat_p[vb, ab] = tb.to(flat_p.dtype)
        mask[vb, ab] = True
        info = {
            "quotas": [int((vb == b).sum()) for b in range(B)],
            "kept": int(mask.sum()),
            "before_dedup": n_before,
        }
        return mask.reshape(B, N), flat_p.reshape(B, N, -1), info
    if mode == "p5x":
        if depth is None or xyz is None:
            raise ValueError("p5x requires per-patch depth and 3D positions")
        q0 = max(1, int(round(dedup_alpha * K / B)))
        mask = torch.zeros(B, N, dtype=torch.bool, device=device)
        boundary_stats = []
        all_cent, all_cnt, all_view, all_anchor, all_mean = [], [], [], [], []
        for b in range(B):
            anchors, means, root_ids, cnts, root = local_merge(
                v[b], p[b], m[b], min(q0, caps[b]), depth=depth[b],
                boundary_lambda=boundary_lambda, boundary_stats=boundary_stats,
                return_labels=True)
            if anchors.numel() == 0:
                continue
            mv = m[b].reshape(-1)
            pos = xyz[b].reshape(N, 3).float()
            csum = torch.zeros(N, 3, device=device)
            csum.index_add_(0, root[mv], pos[mv])
            ccnt = torch.zeros(N, device=device)
            ccnt.index_add_(0, root[mv], torch.ones(int(mv.sum()), device=device))
            cent = csum[root_ids] / ccnt[root_ids].clamp_min(1.0).unsqueeze(-1)
            all_cent.append(cent)
            all_cnt.append(cnts)
            all_view.append(torch.full((anchors.numel(),), b, dtype=torch.long, device=device))
            all_anchor.append(anchors)
            all_mean.append(means)
        cent = torch.cat(all_cent)
        cnts = torch.cat(all_cnt)
        views = torch.cat(all_view)
        anchors = torch.cat(all_anchor)
        means = torch.cat(all_mean)
        keep = cross_view_dedup(cent, cnts, K)
        kb, ka, km = views[keep], anchors[keep], means[keep]
        flat_p = p.reshape(B, N, -1)
        flat_p[kb, ka] = km.to(flat_p.dtype)
        mask[kb, ka] = True
        info = {"quotas": [int((kb == b).sum()) for b in range(B)], "kept": int(mask.sum())}
        if boundary_stats:
            info["boundary"] = boundary_stats
        return mask.reshape(B, N), flat_p.reshape(B, N, -1), info
    if mode == "p9":
        ranks = [effective_rank(v[b].reshape(N, -1), m[b].reshape(-1)) for b in range(B)]
        qs = quotas(K, caps, weights=ranks, k_min=max(1, K // (B * 4)))
    elif mode == "p5q":
        k_min = max(1, K // (B * 4))
        curves = []
        for b in range(B):
            if caps[b] <= k_min:
                curves.append([])
            else:
                curves.append(local_merge(v[b], p[b], m[b], k_min, record_de=True))
        qs = error_quotas(curves, caps, K, k_min)
    elif mode == "p5v":
        if quota_weights is None:
            raise ValueError("p5v requires voxel-skeleton quota weights")
        qs = quotas(K, caps, weights=[float(w) for w in quota_weights], k_min=max(1, K // (B * 4)))
    else:
        qs = quotas(K, caps, weights=None, k_min=0)
    mask = torch.zeros(B, N, dtype=torch.bool, device=device)
    info = {"quotas": qs}
    boundary_stats = []
    for b in range(B):
        q = qs[b]
        vb = v[b].reshape(N, -1)
        pb = p[b]
        mb = m[b]
        if mode in ("p1", "p9"):
            anchors = feature_medoids(vb, q, mb.reshape(-1))
            mask[b, anchors] = True
        elif mode in ("p5b", "p5v"):
            if depth is None:
                raise ValueError(f"{mode} requires a per-patch depth map")
            anchors, means = local_merge(
                v[b], pb, mb, q, depth=depth[b], boundary_lambda=boundary_lambda,
                boundary_stats=boundary_stats,
            )
            if anchors.numel():
                pb.reshape(N, -1)[anchors] = means.to(pb.dtype)
                mask[b, anchors] = True
        elif mode in ("p5", "p5a", "p5q"):
            # p5 and p5q write the projector mean; p5a keeps g at the same anchor
            anchors, means = local_merge(v[b], pb, mb, q)
            if anchors.numel():
                if mode in ("p5", "p5q"):
                    pb.reshape(N, -1)[anchors] = means.to(pb.dtype)
                mask[b, anchors] = True
        elif mode == "p7":
            anchors, means = quadtree_pool(pb, mb, q)
            if anchors.numel():
                pb.reshape(N, -1)[anchors] = means.to(pb.dtype)
                mask[b, anchors] = True
        elif mode == "p6":
            n_rep = int(round(0.8 * q))
            n_sum = q - n_rep
            reps = feature_medoids(vb, n_rep, mb.reshape(-1))
            mask[b, reps] = True
            discarded = mb.reshape(-1).clone()
            discarded[reps] = False
            # summaries only where something was actually dropped
            if int(discarded.sum()) > 0 and n_sum > 0:
                disc_grid = discarded.reshape(H, W)
                # pool in projector space, restricted to discarded pixels
                anchors, means = quadtree_pool(pb, disc_grid, min(n_sum, int(discarded.sum())))
                if anchors.numel():
                    pb.reshape(N, -1)[anchors] = means.to(pb.dtype)
                    mask[b, anchors] = True
            have = int(mask[b].sum())
            if have < q:
                rest = mb.reshape(-1) & ~mask[b]
                extra = feature_medoids(vb, q - have, rest)
                mask[b, extra] = True
        else:
            raise ValueError(mode)
    info["kept"] = int(mask.sum())
    if boundary_stats:
        info["boundary"] = boundary_stats
    return mask.reshape(B, N), p.reshape(B, N, -1), info


def mass_keep_groups(scores, groups, rho):
    """mass_keep inside each group, then the union. A quiet view keeps its own peaks."""
    parts = []
    for g in torch.unique(groups):
        member = groups == g
        local, _ = mass_keep(attention_excess(scores[member]), rho)
        if local.numel():
            parts.append(torch.where(member)[0][local])
    if not parts:
        return torch.arange(scores.numel(), device=scores.device)
    return torch.cat(parts)


def knee_keep_groups(scores, groups):
    """Knee cutoff inside each group, then the union."""
    parts = []
    for g in torch.unique(groups):
        member = groups == g
        local = knee_keep(scores[member])
        if local.numel():
            parts.append(torch.where(member)[0][local])
    if not parts:
        return torch.arange(scores.numel(), device=scores.device)
    return torch.cat(parts)


def head_knee_keep(scores):
    """Knee of the above-median head.

    On the full sorted curve the chord ends in a near-zero tail of thousands of
    tokens, so Kneedle fires in the first couple of hundred. The median is the
    background. The knee of what sits above it is the elbow of the head.
    """
    s = scores.float().clamp_min(0)
    if s.numel() < 3:
        return knee_keep(s)
    pos = torch.where(s > s.median())[0]
    if pos.numel() < 3:
        return knee_keep(s)
    return pos[knee_keep(s[pos])]


def cum_knee_keep(scores):
    """Where the cumulative above-median attention stops pulling away from a straight line.

    Raw Kneedle watches the score values and stops at the first cliff. The
    cumulative curve keeps going while later tokens still carry mass, and stops
    when they do not.
    """
    s = attention_excess(scores)
    n = int(s.numel())
    if n < 3 or float(s.sum()) <= 0:
        return knee_keep(scores)
    order = torch.argsort(s, descending=True, stable=True)
    ys = torch.cumsum(s[order], 0)
    ys = ys / ys[-1]
    xs = torch.arange(n, device=s.device, dtype=torch.float32) / (n - 1)
    k = int(torch.argmax(ys - xs)) + 1
    if k >= n:
        return knee_keep(scores)
    return order[:k]


def cum_knee_groups(scores, groups):
    """Cumulative-mass knee inside each group, then the union."""
    parts = []
    for g in torch.unique(groups):
        member = groups == g
        local = cum_knee_keep(scores[member])
        if local.numel():
            parts.append(torch.where(member)[0][local])
    if not parts:
        return torch.arange(scores.numel(), device=scores.device)
    return torch.cat(parts)


def two_knee_keep(scores):
    """First knee, plus the knee of the remainder when that remainder still has an elbow."""
    first = knee_keep(scores)
    n = int(scores.numel())
    if first.numel() == 0 or first.numel() >= n - 2:
        return first
    taken = torch.zeros(n, dtype=torch.bool, device=scores.device)
    taken[first] = True
    rest_idx = torch.where(~taken)[0]
    rest = scores.float()[rest_idx]
    if float(rest.max()) <= 0:
        return first
    second = knee_keep(rest)
    # A flat tail has no elbow, and knee_keep then returns nearly all of it.
    if second.numel() * 2 >= rest_idx.numel():
        return first
    return torch.cat([first, rest_idx[second]])


def shoulder_keep(scores):
    """Knee, extended through tokens still at least half the knee-edge attention.

    The knee drops the floor and the couch on situated questions. Tokens just
    below it are still peaks. The flat tail, which mass95 keeps, is not.
    """
    order = torch.argsort(scores.float().clamp_min(0), descending=True, stable=True)
    knee = knee_keep(scores)
    k = int(knee.numel())
    n = int(scores.numel())
    if k == 0 or k >= n:
        return knee
    edge = float(scores.float()[order[k - 1]])
    if edge <= 0:
        return knee
    floor = edge * 0.5
    while k < n and float(scores[order[k]]) >= float(floor):
        k += 1
    return order[:k]


def view_geom_keep(scores, xyz, views, rho):
    """Per-view attention peaks, plus 3D-far leftovers in that view.

    Each view keeps its own mass cutoff. Leftover tokens farther than the
    view's own peak spacing (the upper quartile of nearest-neighbor distances)
    are added by farthest-point sampling, and that sequence is cut at its
    largest distance drop.
    """
    base = mass_keep_groups(scores, views, rho)
    xyz = xyz.to(device=scores.device, dtype=torch.float32)
    chosen = [base]
    finite = torch.isfinite(xyz).all(dim=-1)
    for v in torch.unique(views):
        in_view = torch.where((views == v) & finite)[0]
        if in_view.numel() < 2:
            continue
        is_kept = torch.zeros(scores.numel(), dtype=torch.bool, device=scores.device)
        is_kept[base] = True
        kept = in_view[is_kept[in_view]]
        left = in_view[~is_kept[in_view]]
        if kept.numel() < 2 or left.numel() == 0:
            continue
        pk = xyz[kept]
        nn = torch.cdist(pk, pk)
        nn.fill_diagonal_(float("inf"))
        scale = torch.quantile(nn.min(dim=1).values, 0.75)
        if float(scale) <= 1e-4:
            continue
        sel = kept
        jumps = []
        picked = []
        for _ in range(int(left.numel())):
            dist = torch.cdist(xyz[left], xyz[sel]).min(dim=1).values
            j = int(torch.argmax(dist))
            jump = float(dist[j])
            if jump <= float(scale):
                break
            jumps.append(jump)
            picked.append(left[j])
            sel = torch.cat([sel, left[j].view(1)])
            left = torch.cat([left[:j], left[j + 1:]])
            if len(jumps) >= 32:
                break
        if not picked:
            continue
        k = len(picked)
        if len(jumps) >= 3:
            drop = torch.tensor(jumps[:-1]) - torch.tensor(jumps[1:])
            k = int(torch.argmax(drop)) + 1
        extra = torch.stack(picked[:k])
        chosen.append(extra)
    return torch.unique(torch.cat(chosen))


def fused_fps_keep(scores, xyz, feats, base, lam=0.5):
    """Add leftover pool tokens with SeGPruner's fused farthest-point step.

    base is the attention cut. The first added token is the highest-attention
    token base did not keep. Each later token maximises
    lam * (3D distance / first-step max) + (1-lam) * (1 - cosine)
    against the tokens already chosen from this leftover set. The walk stops
    when the best remaining score collapses, and the number kept is the knee
    of that score curve. There is no target count.
    """
    scores = scores.float()
    xyz = xyz.to(device=scores.device, dtype=torch.float32)
    feats = feats.to(device=scores.device, dtype=torch.float32)
    m = int(scores.numel())
    if base is None or m < 3 or base.numel() == 0 or int(base.numel()) >= m:
        return base
    taken = torch.zeros(m, dtype=torch.bool, device=scores.device)
    taken[base] = True
    cand = torch.where(~taken)[0]
    finite = torch.isfinite(xyz[cand]).all(dim=-1)
    cand = cand[finite]
    if cand.numel() == 0:
        return base
    cand = cand[torch.argsort(scores[cand], descending=True, stable=True)]
    pts = xyz[cand]
    feat = F.normalize(feats[cand], dim=-1)
    r = int(cand.numel())
    distance = torch.full((r,), 1e10, device=scores.device)
    farthest = 0
    dx = None
    chosen = []
    margins = []
    picked = torch.zeros(r, dtype=torch.bool, device=scores.device)
    for _ in range(r):
        picked[farthest] = True
        chosen.append(farthest)
        dist = torch.norm(pts - pts[farthest], dim=-1)
        cos = feat @ feat[farthest]
        if dx is None:
            dx = dist.max().clamp_min(1e-6)
        fuse = float(lam) * dist / dx + (1.0 - float(lam)) * (1.0 - cos)
        distance = torch.where(fuse < distance, fuse, distance)
        distance[picked] = -1.0
        margin = float(distance.max())
        margins.append(margin)
        farthest = int(torch.argmax(distance))
        if margin < 0.05 * max(margins[0], 1e-6):
            break
        if len(chosen) >= 512:
            pref = knee_keep(torch.tensor(margins, dtype=torch.float32))
            chosen = [chosen[int(i)] for i in pref.tolist()]
            break
    extra = cand[torch.tensor(chosen, device=scores.device, dtype=torch.long)]
    return torch.unique(torch.cat([base.to(extra.device), extra]))
