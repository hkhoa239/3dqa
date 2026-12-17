"""
Fused weighted farthest-point initialization for deterministic e-means (emeans._fps_init), as one Triton program.

emeans._fps_init runs K sequential steps of ~8 small kernels each (index, subtract, square, sum, minimum, multiply,
argmax, store), so at K = 787..2274 it is bound by kernel-launch latency (+20..57 ms per selection). Here the whole loop
runs inside a single program that keeps the scene's 3D points, weights and running distances in registers.

Bit-identical by construction (checked by scripts/check_fps_fused.py):
  * the start index and the initial distances (weighted mean / frozen-set cdist) use the same torch code as _fps_init;
  * per step, the same IEEE fp32 operations in the same order: d_i = min(d_i, (dx^2 + dz^2) + dy^2), with dx = x_i - x_cur
    etc. (torch's sum over the 3 coordinates adds them in this order on this device; verified), v_i = w_i * d_i,
    cur = argmax_i v_i with ties to the lowest index (torch.argmax and tl.argmax(tie_break_left=True) agree);
  * multiplications and additions use round-to-nearest intrinsics (mul_rn / add_rn), so the compiler cannot contract
    them into fused multiply-adds, which round differently.

install() replaces emeans._fps_init by fps_init_fused (e_means looks the name up at call time); uninstall() restores it.
"""
import math

import torch
import triton
import triton.language as tl

from llava.model import emeans as em

_REF = em._fps_init


@triton.jit
def _fps_kernel(px, py, pz, w_ptr, d_ptr, out_ptr, n, k, cur0, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(px + offs, mask=m, other=0.0)
    y = tl.load(py + offs, mask=m, other=0.0)
    z = tl.load(pz + offs, mask=m, other=0.0)
    w = tl.load(w_ptr + offs, mask=m, other=0.0)
    d = tl.load(d_ptr + offs, mask=m, other=0.0)
    cur = cur0
    for j in range(0, k):
        tl.store(out_ptr + j, cur)
        cx = tl.load(px + cur)
        cy = tl.load(py + cur)
        cz = tl.load(pz + cur)
        dx = x - cx
        dy = y - cy
        dz = z - cz
        s = tl.math.add_rn(tl.math.add_rn(tl.math.mul_rn(dx, dx), tl.math.mul_rn(dz, dz)), tl.math.mul_rn(dy, dy))
        d = tl.minimum(d, s)
        v = tl.math.mul_rn(w, d)
        v = tl.where(m, v, float("-inf"))
        cur = tl.argmax(v, axis=0, tie_break_left=True)


def fps_init_fused(P, k, w, frozen=None):
    """Same contract and output as emeans._fps_init (weighted farthest-point sampling, next = argmax_i w_i D(i,S)^2,
    from the most central token or continued from `frozen`). Falls back to the reference off-GPU or for n > 16384."""
    P = P.float()
    n = P.shape[0]
    if (not P.is_cuda) or n > 16384 or k <= 0:
        return _REF(P, k, w, frozen)
    if frozen is not None and frozen.shape[0] > 0:
        d = torch.cdist(P, frozen.float()).min(1).values.pow(2)
        cur = torch.argmax(w * d)
    else:
        mu = (w[:, None] * P).sum(0) / w.sum().clamp_min(1e-20)
        cur = torch.argmin(((P - mu) ** 2).sum(1))
        d = torch.full((n,), float("inf"), device=P.device)
    Pc = P.contiguous()
    px, py, pz = Pc[:, 0].contiguous(), Pc[:, 1].contiguous(), Pc[:, 2].contiguous()
    wc = w.float().contiguous()
    dc = d.float().contiguous()
    out = torch.empty(k, dtype=torch.int64, device=P.device)
    BLOCK = max(1024, triton.next_power_of_2(n))
    nw = 16 if BLOCK <= 8192 else 32
    _fps_kernel[(1,)](px, py, pz, wc, dc, out, n, k, int(cur), BLOCK=BLOCK, num_warps=nw)
    return out


def install():
    em._fps_init = fps_init_fused


def uninstall():
    em._fps_init = _REF


@torch.no_grad()
def e_means_det_fast(X, k, w=None, T=10, eps=0.1, tau=0.1, split_delta=0.25, final_lloyd=1, revive_by="E"):
    """Deterministic e-means on the low-latency path: the same computation as
    emeans.e_means(X, k, w, T, eps=eps, tau=tau, split_delta=split_delta, final_lloyd=final_lloyd, revive_by=revive_by,
    init="fps", batch_order="interleave", revive_impl="det") without frozen centres (beta = 0), restructured for latency:

      * initialization: fps_init_fused (bit-identical to emeans._fps_init);
      * the interleaved batches have at most two sizes (floor / ceil of n/steps, Lemma "interleaved batches"); one
        mini-batch step (assignment as in _assign's single chunk, _weighted_stats, the E statistic, the EMA update and
        emeans._revive_det itself) is captured once per batch size as a CUDA graph and replayed for every step, with
        the batch indices copied into that graph's static index buffer;
      * alpha and gamma = 1 - alpha enter as 0-d float32 device tensors (the float32 values the eager kernels use for
        the Python scalars, as in emeans.e_means_fast); the EMA is gamma * x + alpha * x_j, the same two products and
        sum as e_means; _revive_det's outputs are copied back into the static state buffers (exact copies);
      * finalization (one weighted Lloyd step, final assignment) is e_means' own eager code.
    Only host dispatch changes. index_add_ accumulates with float atomics, so, as for e_means itself, centroids are
    reproduced up to atomic-order rounding; labels and the selection match (scripts/check_det_fast.py)."""
    X = X.float()
    n, d = X.shape
    dev = X.device
    w = torch.ones(n, device=dev) if w is None else w.float().clamp_min(0).to(dev)
    k = int(min(k, int((w > 0).sum())))
    B = em.batch_law(n, k, T)
    B = max(1, min(B, n))
    steps = max(1, n // B)
    alpha0 = em.decay_law(k, B, n, T)
    M = T * steps

    init_idx = fps_init_fused(X[:, :3], k, w)
    C0 = X[init_idx]
    N_s = torch.full((k,), 1e-10, device=dev)
    S_s = N_s[:, None] * C0
    E_s = torch.zeros_like(N_s)
    st_a = torch.empty((), device=dev)
    st_g = torch.empty((), device=dev)
    batches = [torch.arange(s_, n, steps, device=dev) for s_ in range(steps)]
    sizes = sorted({int(b.numel()) for b in batches})
    idx_buf = {sz: torch.empty(sz, dtype=torch.long, device=dev) for sz in sizes}

    def make_step(ib):
        def step():
            xb, wb = X[ib], w[ib]
            C = S_s / N_s.clamp_min(1e-20)[:, None]
            cn = (C * C).sum(1)
            dd = cn[None, :] - 2.0 * (xb @ C.T)
            v_, a = dd.min(1)
            dist = (v_ + (xb * xb).sum(1)).clamp_min(0)
            n_j = torch.zeros(k, dtype=X.dtype, device=dev).index_add_(0, a, wb)
            s_j = torch.zeros(k, d, dtype=X.dtype, device=dev).index_add_(0, a, wb[:, None] * xb)
            e_j = torch.zeros(k, device=dev).index_add_(0, a, wb * dist)
            N_s.copy_(st_g * N_s + st_a * n_j)
            S_s.copy_(st_g * S_s + st_a * s_j)
            E_s.copy_(st_g * E_s + st_a * e_j)
            stt = em.EMeansState(N_s, S_s, E_s)
            em._revive_det(stt, tau, split_delta, xb, a, dist, by=revive_by)
            N_s.copy_(stt.N)
            E_s.copy_(stt.E)
            S_s.copy_(stt.S)
        return step

    graphs = {}
    s = em._side_stream(dev)
    for sz in sizes:
        s.wait_stream(torch.cuda.current_stream(dev))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s):
            g.capture_begin(pool=em._graph_pool(dev))
            make_step(idx_buf[sz])()
            g.capture_end()
        torch.cuda.current_stream(dev).wait_stream(s)
        graphs[sz] = g

    t = 0
    for ep in range(T):
        for idx in batches:
            alpha = alpha0 * (eps + (1 - eps) * 0.5 * (1 + math.cos(math.pi * t / M)))
            t += 1
            gamma = 1.0 - alpha
            sz = int(idx.numel())
            idx_buf[sz].copy_(idx)
            st_a.fill_(alpha)
            st_g.fill_(gamma)
            graphs[sz].replay()
    del graphs

    state = em.EMeansState(N_s.clone(), S_s.clone(), E_s.clone())
    C = state.C
    for _ in range(max(final_lloyd, 0)):
        labels, dist = em._assign(X, C)
        n_j, s_j = em._weighted_stats(X, w, labels, k)
        ok = n_j > 0
        C = torch.where(ok[:, None], s_j / n_j.clamp_min(1e-20)[:, None], C)
    labels, dist = em._assign(X, C)
    return C, labels, dist, state


@torch.no_grad()
def select_det_fast(Z, K, w, T=10, revive_by="E", final_lloyd=1):
    """quantize(..., det=True) without a focus set, on the low-latency path: e_means_det_fast, then medoids and the
    exact-budget top-up exactly as quantize. Returns local token indices (exactly K)."""
    C, labels, dist, _ = e_means_det_fast(Z, K, w=w, T=T, revive_by=revive_by, final_lloyd=final_lloyd)
    reps, _, dd = em.cluster_representatives(Z, C, labels, C.shape[0])
    return em.exact_budget(reps, K, w * dd)
