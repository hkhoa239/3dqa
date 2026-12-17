"""
[MAP-3D] LLM-attention predictor: predicts the frozen LLM's question-specific attention over visual tokens from the
LLM's *input* embeddings only (no LLM layer runs), after "Learning to Predict Middle-Layer Attention in MLLMs for
Visual Token Pruning" (arXiv 2608.06411).

  visual token i (projected, LLM input space, 3584-d) -> RMSNorm -> MLP_v -> + view / patch-row / patch-col embeddings
  suffix token t (LLM input embedding of the question + chat suffix)  -> RMSNorm -> MLP_t -> + suffix-position embedding
  per head h: logit_{h,t,i} = <W_Q h_t, W_K g_i> / sqrt(d_h);  p = mean_{h,t} softmax_i(logit)

The mean over heads and suffix rows of per-row softmaxes mirrors how the teacher attention is aggregated
(Lab.probe: heads- and query-averaged). Trained with cross-entropy to the teacher's question-specific attention
distribution (scripts/map_train.py).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        x = x.float()
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class AttnPredictor(nn.Module):
    def __init__(self, d_in=3584, d=512, heads=8, hd=64, views=12, grid=27, max_suffix=192, ctx_text=0, conv_vis=False,
                 logit_scale=False):
        """v1: ctx_text=0, conv_vis=False, logit_scale=False. v2 adds context: ctx_text transformer layers over the
        suffix tokens, a depthwise 3x3 convolution over each view's patch grid, a learnable logit temperature."""
        super().__init__()
        self.nv, self.nt = RMSNorm(d_in), RMSNorm(d_in)
        self.fv = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, d))
        self.ft = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, d))
        self.pv, self.pr, self.pc = nn.Embedding(views, d), nn.Embedding(grid, d), nn.Embedding(grid, d)
        self.pt = nn.Embedding(max_suffix, d)
        self.wq, self.wk = nn.Linear(d, heads * hd, bias=False), nn.Linear(d, heads * hd, bias=False)
        self.heads, self.hd, self.grid, self.max_suffix = heads, hd, grid, max_suffix
        self.ctx = (nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 4 * d, dropout=0.0, batch_first=True,
                                                                     norm_first=True), ctx_text) if ctx_text else None)
        self.conv = nn.Conv2d(d, d, 3, padding=1, groups=d) if conv_vis else None
        self.scale = nn.Parameter(torch.zeros(())) if logit_scale else None

    def visual(self, x):
        """x (V, 729, d_in) -> keys (V*729, heads, hd)"""
        V, N, _ = x.shape
        dev = x.device
        g = self.fv(self.nv(x.reshape(V * N, -1)))
        v = torch.arange(V, device=dev).repeat_interleave(N)
        r = torch.arange(N, device=dev).repeat(V) // self.grid
        c = torch.arange(N, device=dev).repeat(V) % self.grid
        g = g + self.pv(v) + self.pr(r) + self.pc(c)
        if self.conv is not None:            # local context within each view (27x27 patch grid), residual
            G = self.grid
            gg = g.view(V, G, G, -1).permute(0, 3, 1, 2)
            g = g + self.conv(gg.to(self.conv.weight.dtype)).permute(0, 2, 3, 1).reshape(V * N, -1).to(g.dtype)
        return self.wk(g).view(V * N, self.heads, self.hd)

    def queries(self, e):
        """e (m, d_in) suffix embeddings -> queries (m, heads, hd)"""
        m = min(e.shape[0], self.max_suffix)
        h = self.ft(self.nt(e[:m])) + self.pt(torch.arange(m, device=e.device))
        if self.ctx is not None:             # contextualize the question tokens with each other
            h = self.ctx(h[None])[0]
        return self.wq(h).view(m, self.heads, self.hd)

    def predict(self, k, q):
        """keys (N, H, hd), queries (m, H, hd) -> attention distribution over the N visual tokens (N,)"""
        logits = torch.einsum("mhd,nhd->hmn", q, k) / math.sqrt(self.hd)
        if self.scale is not None:
            logits = logits * self.scale.exp()
        return logits.float().softmax(-1).mean((0, 1))

    def forward(self, x, e):
        return self.predict(self.visual(x), self.queries(e))
