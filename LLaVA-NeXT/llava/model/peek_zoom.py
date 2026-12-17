"""
Peek-and-Zoom (PnZ). Proposal: papers/proposal_peek_zoom.md; math: docs/pnz_math.md.

  prefix   [t0 (system); P block] with the P block = the report's DIEM at budget P (per view: kept tokens in raster
           order, then the view's newline). Question-free: computed once per scene and budget, all 28 layers, cached.
  peek     the question rows (the question text, no answer template) are run through layers 0..ell_p-1 against the
           cached prefix; r_c = attention of the question rows on prefix token c at layer ell_p (mean over heads and
           question rows), from the layer's own projections, RoPE and causal softmax over every earlier key.
  zoom     cells: every valid scene token belongs to its nearest P medoid in DIEM's joint space z. q_c new members per
           cell by water-filling (weights r_c^gamma; gamma = inf: fill the most-attended cells first), members of a cell
           in farthest-point order in z from the medoid. Q block: per view, the zoom tokens in raster order, then that
           view's newline (views with no zoom tokens are omitted).
  answer   [Q block; t1 (question + template)] prefilled against the cached prefix, all layers; greedy decode.
By causality (Proposition 1, docs/pnz_math.md) the answer pass equals one forward over [t0; P; Q; t1].
Variant "after": the peek runs the question rows through all layers and stays in the cache; the answer pass appends
[Q block; template] after it (no question re-run).
"""
import math

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

from llava.model import vda

NTOK = 729


def macs_chunk(n_rows, cache_len, n_layers):
    """exact MACs of a chunk of n_rows rows appended after cache_len cached rows, run through n_layers layers"""
    pairs = n_rows * cache_len + n_rows * (n_rows + 1) // 2
    return n_layers * (n_rows * vda.MAC_ACTIVE + pairs * vda.MAC_PAIR)


@torch.no_grad()
def run_chunk(mdl, h, start_pos, cache, layers=None):
    """run rows h (1, n, D) at positions start_pos.. through the given layers (default all), appending to cache.
    Returns the output hidden state after the last layer run."""
    n = h.shape[1]
    pos = torch.arange(start_pos, start_pos + n, device=h.device)[None]
    for li in (range(len(mdl.layers)) if layers is None else layers):
        h = mdl.layers[li](h, attention_mask=None, position_ids=pos, past_key_value=cache, use_cache=True)[0]
    return h


@torch.no_grad()
def build_prefix(mdl, t0, visP):
    """prefix prefill [t0; P block] through all layers -> snapshot (vda.snapshot_cache), prefix length"""
    cache = DynamicCache()
    emb = torch.cat([t0, visP], 0)[None]
    run_chunk(mdl, emb, 0, cache)
    return vda.snapshot_cache(cache), emb.shape[1]


@torch.no_grad()
def peek(mdl, snap, plen, q_emb, vrows, ell=16, keep_all_layers=False):
    """question rows q_emb (nq, D) at positions plen.. against the cached prefix; returns (r over prefix rows vrows,
    cache): r = mean over heads and question rows of the softmax attention at layer ell (causal, over every earlier
    key: prefix and the earlier question rows). keep_all_layers: also run layers ell..27 (variant "after"); the returned
    cache then holds prefix + question in every layer."""
    cache = vda.resume_cache(snap, len(snap[0]))
    nq = q_emb.shape[0]
    h = run_chunk(mdl, q_emb[None], plen, cache, range(ell))
    layer = mdl.layers[ell]
    att = layer.self_attn
    H, KVH, HD = att.num_heads, att.num_key_value_heads, att.head_dim
    hn = layer.input_layernorm(h)
    pos = torch.arange(plen, plen + nq, device=h.device)[None]
    q = att.q_proj(hn).view(1, nq, H, HD).transpose(1, 2)
    kq = att.k_proj(hn).view(1, nq, KVH, HD).transpose(1, 2)
    cos, sin = att.rotary_emb(kq, seq_len=plen + nq)
    q, kq = apply_rotary_pos_emb(q, kq, cos, sin, pos)
    K = torch.cat([snap[0][ell], kq], 2)                                  # prefix keys are cached post-RoPE
    logit = torch.matmul(q.float(), repeat_kv(K, H // KVH).float().transpose(-1, -2))[0] / math.sqrt(HD)   # (H, nq, plen+nq)
    causal = torch.arange(plen + nq, device=h.device)[None, :] > (plen + torch.arange(nq, device=h.device))[:, None]
    A = torch.softmax(logit.masked_fill(causal[None], -float("inf")), -1)[:, :, vrows]
    r = A.mean((0, 1))
    if keep_all_layers:
        run_chunk(mdl, h, plen, cache, range(ell, len(mdl.layers)))
    return r, cache


def waterfill(r, n, s2, Q, gamma):
    """q_c new members per cell (proposal section 5): minimise sum_c r_c^gamma n_c s2_c (q_c + 1)^(-1) (d = 2) subject to
    sum q_c = Q, 0 <= q_c <= n_c - 1. gamma = inf: fill cells in decreasing r. Integer by largest remainder.
    r, n, s2: (C,) tensors (relevance, cell sizes incl. the medoid, cell spread). Returns long (C,)."""
    cap = (n - 1).clamp_min(0).double()
    Q = int(min(Q, int(cap.sum())))
    if Q <= 0:
        return torch.zeros_like(n)
    if math.isinf(gamma):
        q = torch.zeros_like(cap)
        left = Q
        for c in torch.argsort(r, descending=True).tolist():
            take = min(left, int(cap[c]))
            q[c] = take
            left -= take
            if left == 0:
                break
        return q.long()
    w = (r.double().clamp_min(1e-30) / r.double().max().clamp_min(1e-30)).pow(gamma) * n.double() * s2.double().clamp_min(1e-12)
    a = w.sqrt()                                                           # (q_c + 1) = kappa * a_c, d = 2
    lo, hi = 0.0, float((cap + 1).max() / a.clamp_min(1e-300).min())
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        tot = float((mid * a - 1).clamp(min=0).minimum(cap).sum())
        lo, hi = (mid, hi) if tot < Q else (lo, mid)
    x = (hi * a - 1).clamp(min=0).minimum(cap)
    q = x.floor()
    rem = Q - int(q.sum())
    if rem > 0:                                                            # largest remainder, respecting the caps
        frac = (x - q).masked_fill(q >= cap, -1.0)
        q[torch.topk(frac, rem).indices] += 1
    elif rem < 0:
        frac = (x - q).masked_fill(q <= 0, 2.0)
        q[torch.topk(-frac, -rem).indices] -= 1
    return q.long()


@torch.no_grad()
def zoom_tokens(Z, cell, medoid_local, q):
    """members to add: per cell c with q_c > 0, farthest-point order in z from the medoid. Returns local indices."""
    out = []
    for c in torch.where(q > 0)[0].tolist():
        mem = torch.where(cell == c)[0]
        mem = mem[mem != medoid_local[c]]
        k = int(q[c])
        if k >= mem.numel():
            out.append(mem)
            continue
        Zm = Z[mem].float()
        d = (Zm - Z[medoid_local[c]].float()).pow(2).sum(1)
        sel = []
        for _ in range(k):
            j = int(d.argmax())
            sel.append(j)
            d = torch.minimum(d, (Zm - Zm[j]).pow(2).sum(1))
            d[j] = -1.0
        out.append(mem[torch.tensor(sel, device=mem.device)])
    return torch.cat(out) if out else torch.zeros(0, dtype=torch.long, device=Z.device)


def q_block(proj, newline, gidx_zoom, V):
    """Q block embeddings: per view the zoom tokens in raster order, then the view's newline; empty views omitted.
    Returns (emb (n, D), n_newlines)."""
    out, nl = [], 0
    g = torch.sort(gidx_zoom).values
    for v in range(V):
        idx = g[(g >= v * NTOK) & (g < (v + 1) * NTOK)] - v * NTOK
        if idx.numel():
            out.append(proj[v, idx])
            out.append(newline[None].to(proj.dtype))
            nl += 1
    if not out:
        return proj.new_zeros((0, proj.shape[-1])), 0
    return torch.cat(out, 0), nl


# ------------------------------------------------------------------------------------------------------------------
# Zoom-then-cut (ZnC): the prefix runs only to layer ell; the zoomed pool [P; Q] is cut at layer ell by the question's
# attention (CORA's score), and layers ell..27 run on the kept rows. Exact two-level semantics: layers < ell keep every
# row in their KV cache, layers >= ell only the kept rows (as scripts/eval_two_level.py).
# ------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def build_prefix_to(mdl, t0, visP, ell):
    """prefix [t0; P block] through layers 0..ell-1 -> (snapshot of those layers, prefix length, layer-ell input h)"""
    cache = DynamicCache()
    emb = torch.cat([t0, visP], 0)[None]
    h = run_chunk(mdl, emb, 0, cache, range(ell))
    return vda.snapshot_cache(cache), emb.shape[1], h


@torch.no_grad()
def layer_keys(layer, h, start_pos):
    """post-RoPE keys of rows h (1, n, D) at positions start_pos.. for `layer` (its input RMSNorm and k_proj)"""
    att = layer.self_attn
    n = h.shape[1]
    k = att.k_proj(layer.input_layernorm(h)).view(1, n, att.num_key_value_heads, att.head_dim).transpose(1, 2)
    cos, sin = att.rotary_emb(k, seq_len=start_pos + n)
    pos = torch.arange(start_pos, start_pos + n, device=h.device)[None]
    return apply_rotary_pos_emb(k, k, cos, sin, pos)[0]


@torch.no_grad()
def peek_partial(mdl, snap, plen, h_pre, q_emb, vrows, ell=16):
    """peek against a prefix cached only to layer ell: the prefix keys at layer ell come from its layer-ell input h_pre.
    Same attention as peek() (U2 of check_znc_unit.py)."""
    att = mdl.layers[ell].self_attn
    H, KVH, HD = att.num_heads, att.num_key_value_heads, att.head_dim
    cache = vda.resume_cache(snap, ell)
    nq = q_emb.shape[0]
    h = run_chunk(mdl, q_emb[None], plen, cache, range(ell))
    layer = mdl.layers[ell]
    hn = layer.input_layernorm(h)
    pos = torch.arange(plen, plen + nq, device=h.device)[None]
    q = att.q_proj(hn).view(1, nq, H, HD).transpose(1, 2)
    kq = att.k_proj(hn).view(1, nq, KVH, HD).transpose(1, 2)
    cos, sin = att.rotary_emb(kq, seq_len=plen + nq)
    q, kq = apply_rotary_pos_emb(q, kq, cos, sin, pos)
    K = torch.cat([layer_keys(layer, h_pre, 0), kq], 2)
    logit = torch.matmul(q.float(), repeat_kv(K, H // KVH).float().transpose(-1, -2))[0] / math.sqrt(HD)
    causal = torch.arange(plen + nq, device=h.device)[None, :] > (plen + torch.arange(nq, device=h.device))[:, None]
    A = torch.softmax(logit.masked_fill(causal[None], -float("inf")), -1)[:, :, vrows]
    return A.mean((0, 1))


@torch.no_grad()
def znc_prefill(mdl, snap, plen, h_pre, rows, vis_tok, qrows, B, score_fn, ell=16, keep=None):
    """rows (nr, D) = [Q block; t1] at positions plen..; vis_tok (plen + nr,) bool: visual token rows (P and Q tokens,
    not newlines or text); qrows: absolute question rows. Layers 0..ell-1 for rows against the prefix cache; at layer
    ell, score_fn(layer, h_all, pos, qrows, cand) -> scores over cand = visual token rows, top B kept (or the given
    `keep`, absolute rows); layers ell..27 on [non-visual rows + kept]. Returns cache, normed last hidden, last pos,
    kept absolute rows, n rows after the cut."""
    cache = vda.resume_cache(snap, ell)
    plen_rows = rows.shape[0]
    h_rows = run_chunk(mdl, rows[None], plen, cache, range(ell))
    h = torch.cat([h_pre, h_rows], 1)
    N = h.shape[1]
    pos = torch.arange(N, device=h.device)[None]
    cand = torch.where(vis_tok)[0]
    if keep is None:
        s = score_fn(mdl.layers[ell], h, pos, qrows, cand)
        keep = cand[torch.topk(s, min(B, cand.numel())).indices]
    sel = torch.ones(N, dtype=torch.bool, device=h.device)
    sel[cand] = False
    sel[keep] = True
    h, pos = h[:, sel], pos[:, sel]
    for li in range(ell, len(mdl.layers)):
        h = mdl.layers[li](h, attention_mask=None, position_ids=pos, past_key_value=cache, use_cache=True)[0]
    return cache, mdl.norm(h)[:, -1], int(pos[0, -1]), keep, int(sel.sum())


# ------------------------------------------------------------------------------------------------------------------
# Low-latency zoom (docs/znc_fast.md). Same outputs as waterfill / zoom_tokens / q_block, fewer host synchronisations.
# ------------------------------------------------------------------------------------------------------------------
import struct  # noqa: E402

import numpy as np  # noqa: E402


def _d2i(x):
    return struct.unpack("<q", struct.pack("<d", x))[0]


def _i2d(i):
    return struct.unpack("<d", struct.pack("<q", i))[0]


def waterfill_fast(r, n, s2, Q, gamma):
    """waterfill with the same result (docs/znc_fast.md, Proposition F1). waterfill bisects on
    tot(k) = sum_c min(cap_c, max(0, k a_c - 1)), computed by device ops that make tot nondecreasing in k, so each of its
    tests "tot(mid) < Q" equals "mid < k*", k* = the smallest double with tot(k*) >= Q. Here k* is found with the same
    device tot (host estimate, then bisection over the integer representation of doubles: about 25 evaluations), and
    waterfill's 200 steps are replayed on the host with that test."""
    cap = (n - 1).clamp_min(0).double()
    Q = int(min(Q, int(cap.sum())))
    if Q <= 0:
        return torch.zeros_like(n)
    if math.isinf(gamma):
        return waterfill(r, n, s2, Q, gamma)
    w = (r.double().clamp_min(1e-30) / r.double().max().clamp_min(1e-30)).pow(gamma) * n.double() * s2.double().clamp_min(1e-12)
    a = w.sqrt()
    hi0 = float((cap + 1).max() / a.clamp_min(1e-300).min())

    def tot(k):
        return float((k * a - 1).clamp(min=0).minimum(cap).sum())     # waterfill's expression, k a Python float
    if tot(hi0) < Q:
        kstar = math.inf                                               # every mid <= hi0 has tot(mid) < Q
    else:
        an, cn = a.cpu().numpy(), cap.cpu().numpy()
        lo_, hi_ = 0.0, hi0
        for _ in range(2000):                                          # host estimate (float64, numpy's summation)
            mid = 0.5 * (lo_ + hi_)
            if mid <= lo_ or mid >= hi_:
                break
            lo_, hi_ = (mid, hi_) if np.minimum(np.maximum(mid * an - 1, 0), cn).sum() < Q else (lo_, mid)
        eps = 1e-9
        while True:                                                    # bracket with the device tot; eps >= 1 gives [0, hi0]
            lo, hi = max(0.0, hi_ * (1 - eps)), min(hi0, hi_ * (1 + eps))
            if tot(lo) < Q and tot(hi) >= Q:
                break
            eps *= 1e3
        L, U = _d2i(lo), _d2i(hi)
        while U - L > 1:
            Mi = (L + U) // 2
            if tot(_i2d(Mi)) < Q:
                L = Mi
            else:
                U = Mi
        kstar = _i2d(U)                                                # tot(L) < Q <= tot(U), L and U adjacent
    lo, hi = 0.0, hi0                                                  # waterfill's loop, test replaced by mid < k*
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if mid < kstar else (lo, mid)
    x = (hi * a - 1).clamp(min=0).minimum(cap)                         # waterfill's tail, unchanged
    q = x.floor()
    rem = Q - int(q.sum())
    if rem > 0:
        frac = (x - q).masked_fill(q >= cap, -1.0)
        q[torch.topk(frac, rem).indices] += 1
    elif rem < 0:
        frac = (x - q).masked_fill(q <= 0, 2.0)
        q[torch.topk(-frac, -rem).indices] -= 1
    return q.long()


@torch.no_grad()
def zoom_tokens_fast(Z, cell, medoid_local, q):
    """zoom_tokens with the same result (docs/znc_fast.md, Proposition F2): member lists are built on the host from one
    copy of (cell, medoid_local, q); the farthest-point steps run the same device kernels on the same shapes, with the
    argmax kept on the device (1-element index tensors) instead of read back at every step."""
    cell_h, med_h, q_h = cell.cpu().numpy(), medoid_local.cpu().numpy(), q.cpu().numpy()
    order = np.argsort(cell_h, kind="stable")                          # members of each cell in increasing index
    cnt = np.bincount(cell_h, minlength=q_h.shape[0])
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    mems, ks = [], []
    for c in np.nonzero(q_h > 0)[0]:
        mem = order[start[c]:start[c] + cnt[c]]
        mems.append(mem[mem != med_h[c]])
        ks.append(int(q_h[c]))
    if not mems:
        return torch.zeros(0, dtype=torch.long, device=Z.device)
    sizes = [m.shape[0] for m in mems]
    allm = torch.from_numpy(np.concatenate(mems)).to(Z.device, non_blocking=False)
    meds = torch.from_numpy(np.array([med_h[c] for c in np.nonzero(q_h > 0)[0]])).to(Z.device)
    out = []
    for i, mem in enumerate(torch.split(allm, sizes)):
        k = ks[i]
        if k >= sizes[i]:
            out.append(mem)
            continue
        Zm = Z[mem].float()
        d = (Zm - Z[meds[i:i + 1]].float()).pow(2).sum(1)
        sel = []
        for _ in range(k):
            j = d.argmax().view(1)
            sel.append(j)
            d = torch.minimum(d, (Zm - Zm[j]).pow(2).sum(1))
            d = d.index_fill(0, j, -1.0)
        out.append(mem[torch.cat(sel)])
    return torch.cat(out)


def q_block_fast(proj, newline, gidx_zoom, V):
    """q_block with the same result, plus the Q block's token mask (False at the newline rows); one host read."""
    g = torch.sort(gidx_zoom).values
    cnt = torch.bincount(g // NTOK, minlength=V).tolist()
    if not sum(cnt):
        return proj.new_zeros((0, proj.shape[-1])), 0, torch.zeros(0, dtype=torch.bool, device=proj.device)
    rows = proj.reshape(-1, proj.shape[-1])[g]
    nlr = newline[None].to(proj.dtype)
    out, mask, nl = [], [], 0
    for c, part in zip(cnt, torch.split(rows, cnt)):
        if c:
            out += [part, nlr]
            mask += [True] * c + [False]
            nl += 1
    return torch.cat(out, 0), nl, torch.tensor(mask, device=proj.device)
