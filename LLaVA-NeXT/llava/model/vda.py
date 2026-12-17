"""
Visibility-Depth Allocation (VDA). Proposal: papers/proposal.md; math: docs/vda_math.md.

Each visual-block row of the prompt [t0 (system); visual block (tokens + per-view newlines); t1 (question)] has a state:
  dropped  not in the sequence (decided before the LLM, or at layer e)
  frozen   from layer e on, the row keeps its layer-e input h^e. At every layer l in [e, d) it still supplies keys and
           values, W_K^l RMSNorm_l(h^e) + b, W_V^l RMSNorm_l(h^e) + b, with RoPE at its own position, so later rows (and
           the decoded answer) can attend to it. It has no query, no attention output, no o_proj and no FFN.
           (The same per-row semantics as a ShortV layer, arXiv 2504.00502, applied per token.)
  active   the full decoder layer
At layer d the frozen rows are withdrawn (removed from the sequence and from later layers' KV cache); with
after_d = "drop" the active visual tokens are withdrawn too (newlines and text stay).

Layers with no frozen rows run the model's own decoder layer (flash attention, causal), so a plan that freezes nothing
is bit-identical to the two-level loop in scripts/eval_two_level.py. Layers with frozen rows run vda_layer(): the same
projections, RoPE and MLP, attention by torch SDPA with an explicit causal mask over original positions (frozen and
active rows are interleaved in position).
"""
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

# multiply-accumulates per row and layer, Qwen2-7B (scripts/vda_flops.py)
D_MODEL, D_KV, D_FF, N_HEADS, HEAD_DIM = 3584, 512, 18944, 28, 128
MAC_ACTIVE = D_MODEL * D_MODEL + 2 * D_MODEL * D_KV + D_MODEL * D_MODEL + 3 * D_MODEL * D_FF
MAC_FROZEN = 2 * D_MODEL * D_KV
MAC_PAIR = 2 * N_HEADS * HEAD_DIM

DROPPED, FROZEN, ACTIVE = 0, 1, 2


def layer_macs(posA, posF=None):
    """exact MACs of one layer: active rows (full), frozen rows (k, v projections), causal (query, key) pairs"""
    pa = posA.reshape(-1)
    pk = pa if posF is None or posF.numel() == 0 else torch.cat([posF.reshape(-1), pa])
    pk = torch.sort(pk).values
    pairs = int(torch.searchsorted(pk, pa, right=True).sum())
    nF = 0 if posF is None else int(posF.numel())
    return pa.numel() * MAC_ACTIVE + nF * MAC_FROZEN + pairs * MAC_PAIR


@torch.no_grad()
def frozen_kv(layer, hF, posF, cos, sin):
    att = layer.self_attn
    nF = hF.shape[1]
    hn = layer.input_layernorm(hF)
    k = att.k_proj(hn).view(1, nF, att.num_key_value_heads, att.head_dim).transpose(1, 2)
    v = att.v_proj(hn).view(1, nF, att.num_key_value_heads, att.head_dim).transpose(1, 2)
    k = apply_rotary_pos_emb(k, k, cos, sin, posF)[0]
    return k, v


@torch.no_grad()
def vda_layer(layer, h, pos, hF, posF, cache, li, vperm=None):
    """one decoder layer with active rows h (1, nA, D) at positions pos (1, nA) and frozen rows hF (1, nF, D) at posF.
    Writes [frozen; active] keys and values (post-RoPE) into cache[li]. vperm (optional, negative control): permutation
    applied to the frozen rows' values (keys unchanged)."""
    att = layer.self_attn
    H, KVH, HD = att.num_heads, att.num_key_value_heads, att.head_dim
    nA = h.shape[1]
    residual = h
    hn = layer.input_layernorm(h)
    q = att.q_proj(hn).view(1, nA, H, HD).transpose(1, 2)
    k = att.k_proj(hn).view(1, nA, KVH, HD).transpose(1, 2)
    v = att.v_proj(hn).view(1, nA, KVH, HD).transpose(1, 2)
    cos, sin = att.rotary_emb(v, seq_len=int(max(pos.max(), posF.max())) + 1)
    q, k = apply_rotary_pos_emb(q, k, cos, sin, pos)
    kF, vF = frozen_kv(layer, hF, posF, cos, sin)
    if vperm is not None:
        vF = vF[:, :, vperm]
    K = torch.cat([kF, k], 2)
    V = torch.cat([vF, v], 2)
    cache.update(K, V, li)
    posK = torch.cat([posF[0], pos[0]])
    mask = (posK[None, :] <= pos[0][:, None])[None, None]                 # (1, 1, nA, nK), True = attend
    o = F.scaled_dot_product_attention(q, repeat_kv(K, H // KVH), repeat_kv(V, H // KVH), attn_mask=mask)
    h = residual + att.o_proj(o.transpose(1, 2).reshape(1, nA, H * HD))
    return h + layer.mlp(layer.post_attention_layernorm(h))


def snapshot_cache(cache):
    """take this right after prefill, before any decode: decoding replaces the cache's tensors by longer ones
    (DynamicCache.update concatenates, never writes in place), so the snapshot keeps the prefill-only tensors"""
    return list(cache.key_cache), list(cache.value_cache), cache._seen_tokens


def resume_cache(snapshot, li0):
    """a new DynamicCache holding the first li0 layers of a snapshot_cache() (shared tensors, never modified)"""
    k, v, seen = snapshot
    c = DynamicCache()
    c.key_cache = list(k[:li0])
    c.value_cache = list(v[:li0])
    c._seen_tokens = seen
    return c


@torch.no_grad()
def prefill(mdl, emb, n0, nv, is_tok, plan=None, snap=(), start=None, info=None):
    """manual pass over the decoder layers.
    emb (N, D) = [t0 (n0 rows); visual block (nv rows); t1]; is_tok (nv,) bool, False for per-view newline rows.
    plan (None = plain forward): dict
        e        layer at whose input the state of each visual-block row is decided
        d        layer at whose input the frozen rows are withdrawn (d >= e; 28 = never)
        choose   fn(layer_e, h, pos) -> state (nv,) long in {DROPPED, FROZEN, ACTIVE} for the visual-block rows
                 (newline rows are forced ACTIVE)
        after_d  "keep" (active visual tokens continue) or "drop" (all visual tokens withdrawn at d)
        vperm    bool, negative control: permute the frozen rows' values (seeded by plan["seed"])
    snap: layer indices whose input hidden state is returned (plain-forward prefixes, for resume).
    start: (li0, h, cache_prefix) resumes a plain prefix at layer li0 (li0 <= e).
    info (dict, optional): receives macs (exact, all layers), n_active / n_frozen per layer.
    Returns cache, final-norm hidden state of the last row, its position, {li: h} snapshots."""
    N = emb.shape[0]
    dev = emb.device
    pos = torch.arange(N, device=dev)[None]
    vis_tok = torch.zeros(N, dtype=torch.bool, device=dev)
    vis_tok[n0:n0 + nv] = is_tok
    if start is None:
        li0, h, cache = 0, emb[None], DynamicCache()
    else:
        li0, h, cache = start
    hF = posF = vperm = None
    snaps, macs, na, nf = {}, 0, [], []
    if info is not None and li0 > 0:                                # plain prefix that was not recomputed
        macs += li0 * layer_macs(pos)
        na += [N] * li0
        nf += [0] * li0
    for li in range(li0, len(mdl.layers)):
        layer = mdl.layers[li]
        if li in snap:
            snaps[li] = h
        if plan is not None and li == plan["e"]:
            st = plan["choose"](layer, h, pos).clone()
            st[~is_tok] = ACTIVE
            full = torch.full((h.shape[1],), ACTIVE, dtype=torch.long, device=dev)
            full[n0:n0 + nv] = st
            fz, ac = full == FROZEN, full == ACTIVE
            hF, posF = h[:, fz], pos[:, fz]
            h, pos, vis_tok = h[:, ac], pos[:, ac], vis_tok[ac]
            if plan.get("vperm") and hF.shape[1] > 1:
                g = torch.Generator(device=dev).manual_seed(int(plan.get("seed", 0)))
                vperm = torch.randperm(hF.shape[1], generator=g, device=dev)
        if plan is not None and li == plan["d"]:
            hF = posF = None
            if plan.get("after_d", "keep") == "drop":
                keep = ~vis_tok
                h, pos, vis_tok = h[:, keep], pos[:, keep], vis_tok[keep]
        if hF is not None and hF.shape[1] > 0:
            if info is not None:
                macs += layer_macs(pos, posF)
                na.append(int(pos.shape[1]))
                nf.append(int(posF.shape[1]))
            h = vda_layer(layer, h, pos, hF, posF, cache, li, vperm)
        else:
            if info is not None:
                macs += layer_macs(pos)
                na.append(int(pos.shape[1]))
                nf.append(0)
            h = layer(h, attention_mask=None, position_ids=pos, past_key_value=cache, use_cache=True)[0]
    if info is not None:
        info.update(macs=macs, n_active=na, n_frozen=nf)
    return cache, mdl.norm(h)[:, -1], int(pos[0, -1]), snaps


def plan_macs(n_text, stages):
    """analytic MACs (causal ~ n(n+1)/2 pairs) for planning: stages = [(n_layers, active_visual, frozen_visual)],
    n_text = rows that are always active (system + newlines + question)"""
    tot = 0
    for n, a, f in stages:
        q = a + n_text
        k = a + f + n_text
        tot += n * (q * MAC_ACTIVE + f * MAC_FROZEN + MAC_PAIR * q * (k + 1) / 2)
    return tot


def matched_W(K, n_text, e, d, rho, after_d, n_layers=28, ell=16, r=0.5):
    """largest visible pool W whose analytic MACs are <= the CORA-matched two-level config (M = 28K/22 for ell layers,
    B = M/2 after), with R = round(rho W) active from layer e and W - R frozen until d"""
    M = int(round(n_layers * K / (ell + (n_layers - ell) * r)))
    B = int(round(r * M))
    target = plan_macs(n_text, [(ell, M, 0), (n_layers - ell, B, 0)])

    def cost(W):
        R = int(round(rho * W))
        st = [(e, W, 0), (d - e, R, W - R), (n_layers - d, R if after_d == "keep" else 0, 0)]
        return plan_macs(n_text, st)

    lo, hi = 1, 8748
    while lo < hi:
        W = (lo + hi + 1) // 2
        lo, hi = (W, hi) if cost(W) <= target else (lo, W - 1)
    return lo, int(round(rho * lo)), M, B
