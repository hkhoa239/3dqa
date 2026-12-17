"""
Two-level decoder-metric selection (the user-approved in-LLM track, 2026-12-03).

Level 1 (before the LLM): DIEM keeps M visual tokens (question-free, the report's method at budget M).
Level 2 (inside the answer's own forward pass, before decoder layer ell): the M kept tokens are reduced to B by
minimizing the truncated transport cost

    J_tau(S) = sum_t a_t * min( tau, min_{j in S} ||z_t - z_j||^2 ),

    z_t  = [ p_t / sigma_p ; kv_t / sigma_kv ]  3D point and layer-ell key/value (input of layer ell's attention,
                                                pre-RoPE keys of all KV heads, values), each block at unit total variance
    a_t  = m_t * rel_t^beta                     m_t: level-1 transported mass (coverage-weighted share of the scene
                                                whose nearest kept token in the level-1 space is t); rel_t: mean
                                                question-to-token attention at layer ell (mean 1 over the candidates)
                                                beta = 0: question-free; beta = 1: question-aware

Limits (proofs in docs/two_level_math.md):
  (P1) tau below every pairwise squared distance: J_tau = tau * (sum a - sum_{S} a), minimized by the top-B tokens by a.
  (P2) tau above every squared distance: J_tau is the weighted B-medoid objective.
  (P3) the solver (Lloyd steps on J_tau with a null centre at constant cost tau, from an initial set S0) never
       increases J_tau of the centres; the emitted set is the better of {medoid set, S0} under J_tau evaluated on the
       emitted tokens, so J_tau(output) <= J_tau(S0) always. With S0 = CORA's top-B (question-aware) the output is
       never worse than CORA's cut under J_tau, and tau = 0 returns S0 exactly.
CORA's layer-(L+1) score (arXiv 2611.39210, Eqs. 6-7): s = minmax(peak over question tokens, mean over heads) +
minmax(mean over question tokens and heads); top-B.
"""
import math

import torch


def compute_M(K, n_layers=28, ell=16, r=0.5):
    """compute-matched early count (CORA Eq. 1): ell * M + (n_layers - ell) * r * M = n_layers * K"""
    M = int(round(n_layers * K / (ell + (n_layers - ell) * r)))
    return M, int(round(r * M))


def minmax(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo).clamp_min(1e-12)


def cora_score(A):
    """A (H, nq, nv): softmax attention of the question rows on the visual candidates. Returns (s, mean_attn)."""
    peak = A.max(1).values.mean(0)             # (1/H) sum_h max_q A
    mean = A.mean((0, 1))                      # (1/(H|Q|)) sum_h sum_q A
    return minmax(peak) + minmax(mean), mean


def joint_space(P, KV):
    """z = [p / sigma_p ; kv / sigma_kv], both blocks centred and at unit total variance (as DIEM's joint embedding)"""
    p = P.float() - P.float().mean(0, keepdim=True)
    p = p / p.pow(2).sum(1).mean().clamp_min(1e-12).sqrt()
    f = KV.float() - KV.float().mean(0, keepdim=True)
    f = f / f.pow(2).sum(1).mean().clamp_min(1e-12).sqrt()
    return torch.cat([p, f], 1)


def nn_scale(Z, a):
    """a-weighted median of the squared distance from each candidate to its nearest other candidate"""
    D = torch.cdist(Z, Z).pow(2)
    D.fill_diagonal_(float("inf"))
    d = D.min(1).values
    o = torch.argsort(d)
    cw = torch.cumsum(a[o], 0)
    return float(d[o][int(torch.searchsorted(cw, cw[-1] * 0.5).clamp_max(d.numel() - 1))])


def j_tau(Z, a, sel, tau):
    """J_tau of the token set sel (indices into Z)"""
    d = torch.cdist(Z, Z[sel]).pow(2).min(1).values
    return float((a * d.clamp(max=tau)).sum())


def jtau_select(Z, a, B, init, tau, T=10, trace=None):
    """exactly B distinct indices; Lloyd steps on J_tau (null centre at cost tau) from the centres Z[init], medoid
    emission (the inlier nearest its centre; a centre with no inliers emits its nearest token), top-up by the largest
    a * min(tau, d^2), then the better of {emitted set, init} under J_tau (P3). tau <= 0 returns init.
    trace (list, optional): J_tau of the centres before each Lloyd step and after the last."""
    n = Z.shape[0]
    init = torch.as_tensor(init, device=Z.device).long()
    assert init.numel() == B and int(init.unique().numel()) == B
    if B >= n:
        return torch.arange(n, device=Z.device)
    if tau <= 0:
        return init
    C = Z[init].clone()
    for _ in range(T):
        D = torch.cdist(Z, C).pow(2)
        dmin, asg = D.min(1)
        if trace is not None:
            trace.append(float((a * dmin.clamp(max=tau)).sum()))
        inl = dmin <= tau
        W = torch.zeros(B, device=Z.device).index_add_(0, asg[inl], a[inl])
        S = torch.zeros_like(C).index_add_(0, asg[inl], a[inl, None] * Z[inl])
        C = torch.where((W > 0)[:, None], S / W.clamp_min(1e-30)[:, None], C)
    D = torch.cdist(Z, C).pow(2)
    dmin, asg = D.min(1)
    if trace is not None:
        trace.append(float((a * dmin.clamp(max=tau)).sum()))
    inl = dmin <= tau
    # medoid: per centre, the inlier with the smallest distance to it; no inlier -> nearest token overall
    big = torch.full((n, B), float("inf"), device=Z.device)
    rows = torch.arange(n, device=Z.device)
    big[rows[inl], asg[inl]] = D[rows[inl], asg[inl]]
    best, med = big.min(0)
    med = torch.where(torch.isfinite(best), med, D.argmin(0))
    sel = torch.unique(med)
    if sel.numel() < B:
        d = torch.cdist(Z, Z[sel]).pow(2).min(1).values
        score = (a * d.clamp(max=tau))
        score[sel] = -float("inf")
        sel = torch.cat([sel, torch.topk(score, B - sel.numel()).indices])
    assert sel.numel() == B and int(sel.unique().numel()) == B
    if j_tau(Z, a, sel, tau) > j_tau(Z, a, init, tau):
        return init
    return sel


def fl_greedy_select(Z, a, B, tau, guard=None):
    """greedy minimization of J_tau (round 2). With s_tj = max(0, tau - ||z_t - z_j||^2),
        J_tau(S) = tau * sum(a) - G(S),   G(S) = sum_t a_t max_{j in S} s_tj   (facility location, G(empty) = 0),
    G is monotone submodular, so greedy (largest marginal gain each step) attains G >= (1 - 1/e) max G
    (Nemhauser, Wolsey & Fisher 1978). tau -> 0: s_tj = tau [t = j] and greedy picks the top-B by a; tau = inf is
    replaced by the largest pairwise squared distance (then s >= 0 everywhere: weighted B-medoids).
    guard (indices, optional): return the guard set instead when its J_tau is lower (P3)."""
    n = Z.shape[0]
    if B >= n:
        return torch.arange(n, device=Z.device)
    D = torch.cdist(Z, Z).pow(2)
    if math.isinf(tau):
        tau = float(D.max())
    S = (tau - D).clamp_min(0)                  # (n, n) similarity, s_tj
    cur = torch.zeros(n, device=Z.device)
    taken = torch.zeros(n, dtype=torch.bool, device=Z.device)
    sel = []
    for _ in range(B):
        gain = (a[:, None] * (S - cur[:, None]).clamp_min(0)).sum(0)
        gain = gain.masked_fill(taken, -1.0)
        j = int(gain.argmax())
        sel.append(j)
        taken[j] = True
        cur = torch.maximum(cur, S[:, j])
    sel = torch.tensor(sel, device=Z.device)
    if guard is not None and j_tau(Z, a, guard, tau) < j_tau(Z, a, sel, tau):
        return torch.as_tensor(guard, device=Z.device).long()
    return sel


@torch.no_grad()
def view_bias(loga, view, P, V, r_dup=0.10, ridge=1e-3):
    """per-view log-bias of the question attention, identified from cross-view duplicates (docs/cut3d_math.md):
    model log a_t = beta_view(t) + log rho(x_t) + eps_t. For each token t its nearest token u from another view within
    r_dup metres is a duplicate; log a_t - log a_u = beta_v(t) - beta_v(u) + noise (rho cancels). Least squares over
    the pairs = the weighted view-graph Laplacian system (L + ridge I) beta = b; beta centred to mean 0.
    Returns (beta (V,), number of pairs)."""
    D = torch.cdist(P, P)
    D = D.masked_fill(view[:, None] == view[None, :], float("inf"))
    dmin, nn = D.min(1)
    t = torch.where(dmin < r_dup)[0]
    u = nn[t]
    vt, vu = view[t], view[u]
    d = (loga[t] - loga[u]).double()
    Lm = torch.zeros(V, V, dtype=torch.float64, device=P.device)
    b = torch.zeros(V, dtype=torch.float64, device=P.device)
    one = torch.ones_like(d)
    Lm.index_put_((vt, vt), one, accumulate=True)
    Lm.index_put_((vu, vu), one, accumulate=True)
    Lm.index_put_((vt, vu), -one, accumulate=True)
    Lm.index_put_((vu, vt), -one, accumulate=True)
    b.index_add_(0, vt, d)
    b.index_add_(0, vu, -d)
    beta = torch.linalg.solve(Lm + ridge * torch.eye(V, dtype=torch.float64, device=P.device), b)
    present = torch.bincount(view, minlength=V) > 0
    beta = beta - beta[present].mean()
    return beta.float(), int(t.numel())


@torch.no_grad()
def fuse3d(a, P, sigma=0.10):
    """Nadaraya-Watson estimate of the relevance field at every token from all tokens (all views) within ~sigma:
    rho_t = sum_u K(|x_t - x_u|) a_u / sum_u K(|x_t - x_u|), Gaussian K with scale sigma metres"""
    W = torch.exp(-torch.cdist(P, P).pow(2) / (2 * sigma ** 2))
    return (W @ a) / W.sum(1)


@torch.no_grad()
def visual_kv(layer, h, vrows, KVH, HD):
    """question-free part of question_attention: pre-RoPE keys (k_proj over all rows, then indexed, as in
    question_attention) and values of the visual rows at the input of `layer`, (nv, 2 * KVH * HD)"""
    att = layer.self_attn
    hn = layer.input_layernorm(h)
    N = hn.shape[1]
    kraw = att.k_proj(hn).view(1, N, KVH, HD).transpose(1, 2)
    v = att.v_proj(hn[:, vrows])
    return torch.cat([kraw[0][:, vrows].transpose(0, 1).reshape(vrows.numel(), KVH * HD), v[0]], 1)


@torch.no_grad()
def question_attention(layer, h, pos, qrows, vrows, H, KVH, HD, apply_rotary_pos_emb, repeat_kv):
    """softmax attention (H, nq, nv) of the question rows on the visual rows at decoder layer `layer`, computed from
    its input (RMSNorm, q/k projections, RoPE at the tokens' position ids, causal softmax over all earlier keys);
    also returns the pre-RoPE keys and the values of the visual rows, (nv, KVH*HD) each."""
    att = layer.self_attn
    hn = layer.input_layernorm(h)                                     # (1, N, D)
    N = hn.shape[1]
    nq = qrows.numel()
    q = att.q_proj(hn[:, qrows]).view(1, nq, H, HD).transpose(1, 2)
    kraw = att.k_proj(hn).view(1, N, KVH, HD).transpose(1, 2)
    v = att.v_proj(hn[:, vrows])
    cos, sin = att.rotary_emb(kraw, seq_len=int(pos.max()) + 1)
    q = apply_rotary_pos_emb(q, q, cos, sin, pos[:, qrows])[0]
    k = apply_rotary_pos_emb(kraw, kraw, cos, sin, pos)[0]
    k = repeat_kv(k, H // KVH)
    logit = torch.matmul(q.float(), k.float().transpose(-1, -2))[0] / math.sqrt(HD)     # (H, nq, N)
    causal = torch.arange(N, device=h.device)[None, :] > qrows[:, None]                # key after query row
    logit = logit.masked_fill(causal[None], -float("inf"))
    A = torch.softmax(logit, -1)[:, :, vrows]                                          # (H, nq, nv)
    kv = torch.cat([kraw[0][:, vrows].transpose(0, 1).reshape(vrows.numel(), KVH * HD), v[0]], 1)
    return A, kv
