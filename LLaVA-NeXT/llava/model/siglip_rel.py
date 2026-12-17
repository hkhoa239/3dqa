"""
[EMQ] LLM-free question relevance from SigLIP, the contrastive image-text model whose vision tower LLaVA-OneVision
uses. No language-model layer runs before token selection.

Dense patch embeddings in SigLIP's joint image-text space come from the value path of SigLIP's attention-pooling
head (the image embedding is MAP(post_ln(patches)); applying the head's value and output projections and its MLP
to each patch separately gives one joint-space vector per patch, as MaskCLIP does for CLIP's attention pooling).
The question is embedded by SigLIP's text tower. Relevance of patch i is the cosine of the two, z-scored over the
scene and exponentiated, so it plugs into EMQ's weight w_i = w_cov_i * (rho + r_i)^gamma in place of the
LLM-attention probe.

Two ways to get the patch features:
  dense_from_llava(vt)      reuse LLaVA-OV's tower output (layer 26 of 27, fine-tuned weights) + SigLIP's last
                            layer, post-norm and head (a few ms)
  dense_from_pixels(pixel)  run the original SigLIP vision tower on the same preprocessed images (one extra pass)
"""
import glob
import os
import re

import torch
import torch.nn.functional as F

SIGLIP = "~/.cache/huggingface/hub/models--google--siglip-so400m-patch14-384/snapshots/*"
STOP = set("what is are was were the a an of in on at to by for with from which who whom whose where when why how "
           "do does did can could would should there this that these those it its it's i my me you your we our "
           "color colour kind type shape many much be been being has have had placed located sitting standing "
           "next near behind front left right side top bottom".split())


class SiglipRelevance:
    def __init__(self, device="cuda", dtype=torch.float16, path=None):
        from transformers import AutoTokenizer, SiglipModel
        path = path or sorted(glob.glob(os.path.expanduser(SIGLIP)))[0]
        self.model = SiglipModel.from_pretrained(path, torch_dtype=dtype).to(device).eval()
        self.tok = AutoTokenizer.from_pretrained(path)
        self.device, self.dtype = device, dtype
        head = self.model.vision_model.head
        d = head.attention.embed_dim
        self.Wv, self.bv = head.attention.in_proj_weight[2 * d:], head.attention.in_proj_bias[2 * d:]
        self.Wo, self.bo = head.attention.out_proj.weight, head.attention.out_proj.bias
        self.head = head

    @staticmethod
    def content_words(question):
        words = re.findall(r"[a-z]+", question.lower())
        kept = [w for w in words if w not in STOP]
        return " ".join(kept) if kept else question.lower()

    @torch.no_grad()
    def text(self, question, mode="full"):
        q = self.content_words(question) if mode == "content" else question.lower()
        ids = self.tok([q], padding="max_length", max_length=64, truncation=True, return_tensors="pt").input_ids
        t = self.model.get_text_features(input_ids=ids.to(self.device))
        return F.normalize(t.float(), dim=-1)[0]

    def _dense_head(self, x):
        o = F.linear(F.linear(x, self.Wv, self.bv), self.Wo, self.bo)
        return o + self.head.mlp(self.head.layernorm(o))

    @torch.no_grad()
    def dense_from_pixels(self, pixel_values):
        x = self.model.vision_model(pixel_values=pixel_values.to(self.device, self.dtype)).last_hidden_state
        return F.normalize(self._dense_head(x).float(), dim=-1)          # (V, 729, 1152)

    @torch.no_grad()
    def dense_from_llava(self, vt):
        x = self.model.vision_model.encoder.layers[-1](vt.to(self.device, self.dtype), attention_mask=None)[0]
        x = self.model.vision_model.post_layernorm(x)
        return F.normalize(self._dense_head(x).float(), dim=-1)          # (V, 729, 1152)

    @torch.no_grad()
    def dense_from_llava_clear(self, vt):
        """ClearCLIP-style last layer (Lan et al., ECCV 2024), training-free: query-query self-attention, no residual
        connection and no feed-forward block, then SigLIP's post-norm and the head's value path. Cleaner local maps
        than the full last layer, whose residual stream carries global image content into every patch."""
        layer = self.model.vision_model.encoder.layers[-1]
        at = layer.self_attn
        h = layer.layer_norm1(vt.to(self.device, self.dtype))
        B, N, D = h.shape
        q = at.q_proj(h).view(B, N, at.num_heads, at.head_dim).transpose(1, 2)
        v = at.v_proj(h).view(B, N, at.num_heads, at.head_dim).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, q, v)
        o = at.out_proj(o.transpose(1, 2).reshape(B, N, D))
        x = self.model.vision_model.post_layernorm(o)
        return F.normalize(self._dense_head(x).float(), dim=-1)          # (V, 729, 1152)

    @torch.no_grad()
    def views_from_llava(self, vt):
        """One SigLIP image embedding per view (the head's attention pooling, as SigLIP is trained), (V, 1152)."""
        x = self.model.vision_model.encoder.layers[-1](vt.to(self.device, self.dtype), attention_mask=None)[0]
        x = self.model.vision_model.post_layernorm(x)
        return F.normalize(self.head(x).float(), dim=-1)

    @torch.no_grad()
    def saliency_from_llava(self, vt):
        """Question-independent saliency: attention of SigLIP's pooling probe over the patches of each view
        (heads averaged), (V, 729), each row summing to 1."""
        x = self.model.vision_model.encoder.layers[-1](vt.to(self.device, self.dtype), attention_mask=None)[0]
        x = self.model.vision_model.post_layernorm(x)
        probe = self.head.probe.repeat(x.shape[0], 1, 1)
        _, a = self.head.attention(probe, x, x, need_weights=True, average_attn_weights=True)
        return a[:, 0].float()

    @staticmethod
    def relevance_multi(dense_valid, ts, tau=1.0, invert=False, agg="mean"):
        """Several text vectors: average (agg="mean") or maximum (agg="max") of the per-text scene-standardized
        cosines, re-standardized, then exp(tau z). With one text this equals relevance()."""
        zs = []
        for t in ts:
            c = dense_valid @ t
            zs.append((c - c.mean()) / c.std().clamp_min(1e-6))
        z = torch.stack(zs).amax(0) if agg == "max" else torch.stack(zs).mean(0)
        if len(ts) > 1:
            z = (z - z.mean()) / z.std().clamp_min(1e-6)
        return torch.exp(tau * (-z if invert else z))

    @staticmethod
    def relevance(dense_valid, t, tau=1.0, invert=False):
        """dense_valid (n, d) unit vectors of the scene's valid tokens, t (d,) unit text vector -> (n,) positive
        relevance: exp(tau * z), z the scene-standardized cosine (negated if invert)."""
        c = dense_valid @ t
        z = (c - c.mean()) / c.std().clamp_min(1e-6)
        return torch.exp(tau * (-z if invert else z))
