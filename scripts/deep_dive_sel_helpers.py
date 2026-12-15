"""Shared helpers for the deep-dive scripts (analysis only)."""
import math

import torch
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

XD = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
RN = "wem:pool=full:fill=1:rel=none:diem=128:rv=ns"
LAYERS = (8, 12, 16, 20)


def oracle_attention(lab, emb, s, m, layers=LAYERS):
    """Full-context diagnostic: attention of the m question rows on the s prefix positions, heads- and
    query-averaged, mean over `layers`; one forward pass stopped after the deepest layer's attention input."""
    T = emb.shape[0]
    H, KVH, HD = lab.H, lab.KVH, lab.HD
    dev = emb.device
    acc = torch.zeros(s, device=dev)
    deepest = max(layers)

    class Done(Exception):
        pass

    def make(li):
        def hook(module, args, kwargs):
            h = kwargs["hidden_states"]
            q = module.q_proj(h[:, s:]).view(1, m, H, HD).transpose(1, 2)
            k = module.k_proj(h).view(1, T, KVH, HD).transpose(1, 2)
            cos, sin = module.rotary_emb(k, seq_len=T)
            q, _ = apply_rotary_pos_emb(q, q, cos, sin, torch.arange(s, T, device=dev)[None])
            k, _ = apply_rotary_pos_emb(k, k, cos, sin, torch.arange(T, device=dev)[None])
            kall = repeat_kv(k, H // KVH)
            att = torch.matmul(q.float(), kall.float().transpose(-1, -2)) / math.sqrt(HD)
            qpos = torch.arange(m, device=dev)[:, None] + s
            kpos = torch.arange(T, device=dev)[None, :]
            att = att.masked_fill((kpos > qpos)[None, None], float("-inf")).softmax(-1)
            acc.add_(att[0].mean(0).mean(0)[:s])
            if li == deepest:
                raise Done()
        return hook

    hs = [lab.layers[li].self_attn.register_forward_pre_hook(make(li), with_kwargs=True) for li in layers]
    try:
        lab.model.model(inputs_embeds=emb[None], position_ids=torch.arange(T, device=dev)[None], use_cache=False)
    except Done:
        pass
    finally:
        for hd in hs:
            hd.remove()
    return acc / len(layers)
