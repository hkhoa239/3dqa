"""
[DIEM] Decoder-Induced e-Means: the appearance metric of EMQ's joint embedding, derived from the frozen language
decoder's first-layer parameters instead of PCA of SigLIP features (docs/diem_math.md).

Nothing here runs a decoder layer. Only parameters are read: the layer-0 input RMSNorm (weight, eps), the layer-0
q/k/v projections (weights and biases) and the vocabulary embedding table.

    u_i      = RMSNorm_0(x_i)                                   x_i: projected visual token (what the LLM receives)
    C_E      = mean_t  RMSNorm_0(e_t) RMSNorm_0(e_t)^T           over the tokenizer's vocabulary rows
    C_Q,h    = E_t[(W_Q,h e~_t + b_Q,h)(W_Q,h e~_t + b_Q,h)^T]   second moment of the affine query projection
    M_K      = (1/H) sum_h W_K,g(h)^T C_Q,h W_K,g(h) / d_h        expected squared content-only logit difference
    M_V      = (1/H) sum_h W_V,g(h)^T W_V,g(h)                    squared value difference
    M        = 1/2 M_K / tr(M_K) + 1/2 M_V / tr(M_V)
    M_r      = U_r Lambda_r U_r^T (top r eigenpairs),  B = Lambda_r^{1/2} U_r^T
    f_i      = B u_i,   ||f_i - f_j||^2 = (u_i - u_j)^T M_r (u_i - u_j)

g(h) = h // (H / G) is the grouped-query map of HF's repeat_kv (key/value head g serves query heads
g*H/G .. (g+1)*H/G - 1). Key and value biases cancel in differences u_i - u_j; the query bias does not cancel in
C_Q,h and is included.
"""

import math
import os
import time

import torch


def rmsnorm(x, weight, eps):
    """Qwen2RMSNorm in fp32: weight * x / sqrt(mean(x^2) + eps). (HF casts the normalized states back to the
    input dtype before the weight multiply; this real-valued map omits that rounding.)"""
    x = x.float()
    return weight.float() * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


def _layer0(model):
    lm = model.get_model() if hasattr(model, "get_model") else model.model
    layer = lm.layers[0]
    at = layer.self_attn
    cfg = model.config
    H = int(cfg.num_attention_heads)
    G = int(getattr(cfg, "num_key_value_heads", H))
    d = int(cfg.hidden_size)
    dh = int(getattr(at, "head_dim", d // H))
    assert at.q_proj.weight.shape == (H * dh, d), at.q_proj.weight.shape
    assert at.k_proj.weight.shape == (G * dh, d), at.k_proj.weight.shape
    assert at.v_proj.weight.shape == (G * dh, d), at.v_proj.weight.shape
    assert H % G == 0
    norm = layer.input_layernorm
    eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))
    return lm, layer, at, norm, eps, H, G, d, dh


def kv_group(h, H, G):
    """Key/value head used by query head h under HF repeat_kv."""
    return h // (H // G)


@torch.no_grad()
def build_metric(model, vocab_rows, rank=128, device="cuda", chunk=8192, keep_full=False):
    """Decoder-induced metric from frozen parameters. Returns a dict with B (rank x d, fp32), the RMSNorm weight
    and eps, the full spectrum of M, the block traces and timing. keep_full=True also returns M_K, M_V, M (fp64)
    and the per-head C_Q (for verification)."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    lm, layer, at, norm, eps, H, G, d, dh = _layer0(model)
    dev = torch.device(device)
    wn = norm.weight.detach().to(dev, torch.float32)
    E = lm.embed_tokens.weight
    T = int(min(vocab_rows, E.shape[0]))
    # C_E and mean of the normalized vocabulary embeddings (fp64 accumulation)
    S = torch.zeros(d, d, dtype=torch.float64, device=dev)
    mu = torch.zeros(d, dtype=torch.float64, device=dev)
    for s in range(0, T, chunk):
        e = rmsnorm(E[s:min(T, s + chunk)].detach().to(dev), wn, eps).double()
        S += e.T @ e
        mu += e.sum(0)
    CE = S / T
    mu = mu / T
    Wq = at.q_proj.weight.detach().to(dev, torch.float64)
    bq = at.q_proj.bias.detach().to(dev, torch.float64) if at.q_proj.bias is not None else torch.zeros(H * dh, dtype=torch.float64, device=dev)
    Wk = at.k_proj.weight.detach().to(dev, torch.float64)
    Wv = at.v_proj.weight.detach().to(dev, torch.float64)
    TQ = Wq @ CE                      # (H*dh, d)
    mq = Wq @ mu                      # (H*dh,)
    CQ = []
    for h in range(H):
        sl = slice(h * dh, (h + 1) * dh)
        c = TQ[sl] @ Wq[sl].T
        c = c + torch.outer(mq[sl], bq[sl]) + torch.outer(bq[sl], mq[sl]) + torch.outer(bq[sl], bq[sl])
        CQ.append(0.5 * (c + c.T))
    MK = torch.zeros(d, d, dtype=torch.float64, device=dev)
    MV = torch.zeros(d, d, dtype=torch.float64, device=dev)
    for g in range(G):
        sl = slice(g * dh, (g + 1) * dh)
        Ag = sum(CQ[h] for h in range(H) if kv_group(h, H, G) == g)
        MK += Wk[sl].T @ Ag @ Wk[sl]
        MV += (H // G) * (Wv[sl].T @ Wv[sl])
    MK = MK / (H * dh)
    MV = MV / H
    MK = 0.5 * (MK + MK.T)
    MV = 0.5 * (MV + MV.T)
    trK, trV = float(torch.trace(MK)), float(torch.trace(MV))
    M = 0.5 * MK / trK + 0.5 * MV / trV
    M = 0.5 * (M + M.T)
    ev, U = torch.linalg.eigh(M)       # ascending
    ev, U = ev.flip(0), U.flip(1)
    r = int(min(rank, d))
    lam_r = ev[:r].clamp_min(0.0)
    B = (lam_r.sqrt()[:, None] * U[:, :r].T).float().contiguous()
    torch.cuda.synchronize()
    out = dict(B=B, norm_w=wn, eps=eps, rank=r, eig=ev.cpu(), trK=trK, trV=trV,
               lam_r1=float(ev[r]) if r < d else 0.0, energy=float(lam_r.sum() / ev.clamp_min(0).sum()),
               H=H, G=G, d=d, dh=dh, vocab_rows=T, t_build=time.perf_counter() - t0,
               peak_gb=torch.cuda.max_memory_allocated(dev) / 2 ** 30)
    if keep_full:
        out.update(MK=MK, MV=MV, M=M, CQ=CQ, CE=CE, mu=mu)
    return out


def load_or_build(model, vocab_rows, rank, path, device="cuda"):
    """Cached B: built once per backbone (and rank) and stored at `path`."""
    if path and os.path.exists(path):
        c = torch.load(path, map_location="cpu")
        assert c["vocab_rows"] == int(vocab_rows) and c["rank"] == int(rank), (c["vocab_rows"], c["rank"])
        c["B"] = c["B"].to(device)
        c["norm_w"] = c["norm_w"].to(device)
        c["loaded"] = True
        return c
    c = build_metric(model, vocab_rows, rank=rank, device=device)
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({k: (v.cpu() if torch.is_tensor(v) else v) for k, v in c.items()}, path)
    c["loaded"] = False
    return c


@torch.no_grad()
def decoder_features(x, met):
    """f_i = B RMSNorm_0(x_i) for projected visual tokens x (n, d). Returns (n, rank) fp32."""
    u = rmsnorm(x.to(met["B"].device), met["norm_w"], met["eps"])
    return u @ met["B"].T


def joint_embedding(f, xyz, lam=1.0):
    """z = [(p - p_bar)/sigma_p, sqrt(lam) (f - f_bar)/sigma_D], both blocks at unit total variance
    (sigma^2 = mean squared distance to the block mean), the same scaling as EMQ's joint embedding."""
    fc = f.float() - f.float().mean(0, keepdim=True)
    sD = fc.pow(2).sum(1).mean().clamp_min(1e-12).sqrt()
    p = xyz.float() - xyz.float().mean(0, keepdim=True)
    p = p / p.pow(2).sum(1).mean().clamp_min(1e-12).sqrt()
    return torch.cat([p, math.sqrt(lam) * fc / sD], dim=1), float(sD)


# ----------------------------------------------------------------------------------------------------------------
# [DIEM-Q] question-conditioned layer-0 relevance, from parameters only (docs/diem_math.md §11)
#
#   e~_t     = RMSNorm_0(e_t)                       t: token ids of the question text the LLM reads
#   q_t,h    = W_Q,h e~_t + b_Q,h
#   l_i,h(t) = q_t,h . (W_K,g(h) u_i) / sqrt(d_h)    content-only (no RoPE); key bias dropped (Prop. 7b)
#   p_t,h(i) = softmax over the valid visual tokens i of l_i,h(t)
#   r_i      = n / (H |T_q|) sum_{t,h} p_t,h(i)      (mean 1)
#
# No decoder layer runs: an embedding-table lookup, RMSNorm_0 and the layer-0 q/k projections are applied as
# standalone matrix products.
# ----------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def layer0_params(model, device="cuda"):
    """fp32 copies of the layer-0 query/key projections (cached by the caller)."""
    lm, layer, at, norm, eps, H, G, d, dh = _layer0(model)
    dev = torch.device(device)
    bq = at.q_proj.bias if at.q_proj.bias is not None else torch.zeros(H * dh, device=dev)
    return dict(Wq=at.q_proj.weight.detach().to(dev, torch.float32), bq=bq.detach().to(dev, torch.float32),
                Wk=at.k_proj.weight.detach().to(dev, torch.float32), E=lm.embed_tokens.weight,
                H=H, G=G, d=d, dh=dh)


@torch.no_grad()
def layer0_keys(u, P):
    """Content-only layer-0 keys of normalized visual tokens u (n, d) -> (G, n, d_h), key bias omitted."""
    return (u.float() @ P["Wk"].T).view(-1, P["G"], P["dh"]).transpose(0, 1).contiguous()


@torch.no_grad()
def layer0_relevance(ids, keys, P, norm_w, eps):
    """r (n,) for question token ids `ids` against cached visual keys (G, n, d_h)."""
    H, G, dh = P["H"], P["G"], P["dh"]
    dev = keys.device
    e = rmsnorm(P["E"][ids.to(P["E"].device)].to(dev), norm_w, eps)
    q = (e @ P["Wq"].T + P["bq"]).view(-1, H, dh).transpose(0, 1)          # (H, T_q, d_h)
    n = keys.shape[1]
    acc = torch.zeros(n, device=dev)
    for h in range(H):
        acc += (q[h] @ keys[kv_group(h, H, G)].T / math.sqrt(dh)).softmax(-1).sum(0)
    return acc * (n / (H * q.shape[1]))
