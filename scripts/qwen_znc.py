"""
ZnC on Qwen3-VL-4B-Instruct (port of scripts/eval_znc.py; notes in docs/znc_qwen.md). Runs in .venv-qwen3
(transformers 4.57); the selection code (llava/model/emeans.py, diem.py, two_level.py) is imported by path and
depends only on torch.

Protocol (CORA Table 2, Qwen3-VL-4B rows): 12 views, 3,600 visual tokens (each 320x240 frame resized to 640x480 ->
15x20 merged tokens of 32 px), budgets K = 4.5 / 9 % (ScanQA, K = 162 / 324) and 4 / 8 % (SQA3D, K = 144 / 288),
cut layer L = floor(16 * 36 / 28) = 20, M = 36 K / (20 + 16 / 2), B = M / 2 (tl.compute_M). The ZnC configuration is
the one fixed on LLaVA (rho 0.65, gamma 2), not re-tuned here. Kept tokens keep their original (t, h, w) M-RoPE
positions; the zoom tokens are appended after the prefix with their original positions (no wrapper tokens, so no
newline overhead: P = round(rho (M - nq_med)), Q = M - nq - P). DeepStack features (added after LLM layers 0-2 to the
visual rows) follow their tokens.

Modes:
  unit   staged == one-shot, peek equality, no-zoom == cut, compute ratio, manual forward == HF forward / generate
  full   all 3,600 tokens (protocol check against CORA's all-token numbers)
  test   ZnC and our pool + CORA's cut (cut20) at the given budgets
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "LLaVA-NeXT", "llava", "model"))
import emeans as em  # noqa: E402
import diem as dm  # noqa: E402
import two_level as tl  # noqa: E402
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb, repeat_kv  # noqa: E402

MODEL = os.path.join(ROOT, "model", "Qwen3-VL-4B-Instruct")
GH, GW = 15, 20                 # merged-token grid per view at 640x480
NT = GH * GW                    # 300 tokens per view
DPX = 16                        # depth pixels per token side at 320x240
ELL = 20                        # CORA's L for a 36-layer decoder
RHO, GAMMA = 0.65, 2.0          # fixed on LLaVA-OV (results/znc/grid_select.json)
SEL = dict(T=10, valid_frac=0.5, sigma=0.5, eta=0.5, gamma=1.0, floor=0.1, voxel=0.10, avox=0.4)
SCANNET_K640 = [[577.591, 0, 318.905], [0, 578.73, 242.684], [0, 0, 1]]
INSTR = "\nAnswer the question using a single word or phrase."
MAC_ROW = 2560 * (4096 + 2 * 1024) + 4096 * 2560 + 3 * 2560 * 9728   # per row per layer (Qwen3-4B text decoder)
MAC_PAIR = 2 * 32 * 128                                               # QK^T and AV per (query, key) pair per layer


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def em_ok(ans, gts):
    a = ans.lower()
    return any(a == g.lower() for g in gts)


def chatty(s):
    return len(s.split()) >= 4 and (s.strip().endswith(".") or s.lower().startswith(("the ", "it ", "there ", "yes,", "no,", "based")))


def question_of(x):
    """eval_znc.question_of: SQA3D situation + question with no separator (sit_join "")"""
    sit, bare = (x.get("situation") or "").strip(), x["question"].strip()
    return (sit + bare) if sit else bare


def frames(d):
    return sorted(os.listdir(d), key=lambda p: int(os.path.splitext(p)[0]))


def fill_holes(xyz, valid, iters=max(GH, GW)):
    """emq_lab.fill_holes on a GH x GW grid (no padding: every token is content)"""
    V = xyz.shape[0]
    X = xyz.view(V, GH, GW, 3).permute(0, 3, 1, 2).clone()
    ok = valid.view(V, 1, GH, GW).float()
    tgt = (~valid).view(V, 1, GH, GW)
    kern = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=X.dtype, device=X.device)[None, None]
    for _ in range(iters):
        need = tgt & (ok == 0)
        if not bool(need.any()):
            break
        s = F.conv2d(X * ok, kern.expand(3, 1, 3, 3), padding=1, groups=3)
        c = F.conv2d(ok, kern, padding=1)
        newv = need & (c > 0)
        X = torch.where(newv.expand(-1, 3, -1, -1), s / c.clamp_min(1), X)
        ok = torch.where(newv, torch.ones_like(ok), ok)
    return X.permute(0, 2, 3, 1).reshape(V, NT, 3), (ok[:, 0] > 0).view(V, NT) | valid


class QLab:
    def __init__(self, dev="cuda", instr=INSTR):
        self.dev = dev
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                                                     attn_implementation="sdpa").to(dev).eval()
        self.proc = AutoProcessor.from_pretrained(MODEL)
        self.tok = self.proc.tokenizer
        self.tm = self.model.model.language_model
        self.layers = self.tm.layers
        self.NL = len(self.layers)
        tc = self.model.config.text_config
        self.H, self.G, self.HD = tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim
        self.IMG = self.model.config.image_token_id
        self.VS, self.VE = self.model.config.vision_start_token_id, self.model.config.vision_end_token_id
        self.IM_END = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.STOP = {self.IM_END, self.tok.convert_tokens_to_ids("<|endoftext|>")}
        self.instr = instr
        self.met = None

    # ------------------------------------------------------------------ scene
    @torch.no_grad()
    def load_scene(self, scene_dir):
        cd, dd, pd = (os.path.join(scene_dir, s) for s in ("color", "depth", "pose"))
        cps, dps, pps = frames(cd), frames(dd), frames(pd)
        V = len(cps)
        imgs = [Image.open(os.path.join(cd, p)).convert("RGB").resize((640, 480), Image.BICUBIC) for p in cps]
        ip = self.proc.image_processor(images=imgs, return_tensors="pt")
        pv, grid = ip["pixel_values"].to(self.dev), ip["image_grid_thw"].to(self.dev)
        assert grid.tolist() == [[1, 2 * GH, 2 * GW]] * V, grid.tolist()
        vis = self.model.model.visual
        emb, ds = vis(pv.type(vis.dtype), grid_thw=grid)
        D = emb.shape[-1]
        # geometry: per token, the mean back-projected point of its 16x16 depth block (320x240 depth)
        kf = None
        for c in (os.path.join(scene_dir, "intrinsic_depth.txt"),
                  os.path.join(os.path.dirname(os.path.dirname(scene_dir)), "frames_square", os.path.basename(scene_dir),
                               "intrinsic_depth.txt")):
            if os.path.exists(c):
                kf = np.loadtxt(c, dtype=np.float64)[:3, :3]
                break
        Kd = np.array(SCANNET_K640 if kf is None else kf, dtype=np.float64)
        xyz = torch.zeros(V, NT, 3, device=self.dev)
        frac = torch.zeros(V, NT, device=self.dev)
        for b in range(V):
            dep = torch.from_numpy(np.array(Image.open(os.path.join(dd, dps[b]))).astype(np.float32) / 1000.0).to(self.dev)
            Hd, Wd = dep.shape
            assert (Hd, Wd) == (GH * DPX, GW * DPX), (Hd, Wd)
            s = Wd / 640.0
            fx, fy, cx, cy = Kd[0, 0] * s, Kd[1, 1] * s, Kd[0, 2] * s, Kd[1, 2] * s
            pose = torch.from_numpy(np.loadtxt(os.path.join(pd, pps[b])).astype(np.float32)).to(self.dev)
            vv, uu = torch.meshgrid(torch.arange(Hd, device=self.dev), torch.arange(Wd, device=self.dev), indexing="ij")
            cam = torch.stack([(uu - cx) / fx * dep, (vv - cy) / fy * dep, dep, torch.ones_like(dep)], -1)
            world = (cam.view(-1, 4) @ pose.T)[:, :3].view(Hd, Wd, 3)
            ok = (dep > 0).float()
            cnt = ok.view(GH, DPX, GW, DPX).sum((1, 3))
            sm = (world * ok[..., None]).view(GH, DPX, GW, DPX, 3).sum((1, 3))
            xyz[b] = (sm / cnt.clamp_min(1)[..., None]).view(NT, 3)
            frac[b] = (cnt / (DPX * DPX)).view(NT)
        valid = (frac >= SEL["valid_frac"]) & torch.isfinite(xyz).all(-1)
        xyz_f, valid_f = fill_holes(xyz, valid)
        return dict(V=V, proj=emb.view(V, NT, D), ds=[d.view(V * NT, D) for d in ds], grid=grid,
                    geo=(xyz_f, valid_f), spaces={}, scene=os.path.basename(scene_dir))

    # ------------------------------------------------------------------ prompt / sequence
    def sequence(self, sc, question):
        """ids, M-RoPE positions (3,1,N), input embeddings (N,D) with the visual tokens filled in, visual global index
        per row (-1 for text), index of the last vision_end and of the first <|im_end|> after it"""
        V = sc["V"]
        msgs = [{"role": "user", "content": [{"type": "image"}] * V + [{"type": "text", "text": question + self.instr}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        text = text.replace("<|image_pad|>", "<|image_pad|>" * NT)
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(self.dev)
        pos, _ = self.model.model.get_rope_index(ids[None], image_grid_thw=sc["grid"], video_grid_thw=None,
                                                 attention_mask=torch.ones_like(ids[None]))
        isv = ids == self.IMG
        assert int(isv.sum()) == V * NT
        emb = self.tm.embed_tokens(ids).clone()
        emb[isv] = sc["proj"].reshape(-1, emb.shape[-1]).to(emb.dtype)
        gidx = torch.full_like(ids, -1)
        gidx[isv] = torch.arange(V * NT, device=self.dev)
        e_last = int(torch.where(ids == self.VE)[0][-1])
        q_end = e_last + 1 + int(torch.where(ids[e_last + 1:] == self.IM_END)[0][0])
        return dict(ids=ids, pos=pos, emb=emb, gidx=gidx, e_last=e_last, nq=q_end - e_last - 1)

    # ------------------------------------------------------------------ decoder machinery
    def run(self, h, pos, cache, layers, mask=None, ds_rows=None, ds_feats=None):
        """rows h (1,n,D) at M-RoPE positions pos (3,1,n) through `layers`, appending to `cache`. mask: None (causal
        within the chunk; only when these layers hold no earlier rows) or a bool (1,1,n,k) mask. DeepStack: after layer
        l < 3, ds_feats[l] (n_vis, D) is added to the rows ds_rows (n,) bool, as Qwen3VLTextModel._deepstack_process."""
        pe = self.tm.rotary_emb(h, pos)
        for li in layers:
            h = self.layers[li](h, position_embeddings=pe, attention_mask=mask, past_key_values=cache, use_cache=True)
            if ds_feats is not None and li < len(ds_feats) and ds_rows is not None and bool(ds_rows.any()):
                h[0, ds_rows] = h[0, ds_rows].clone() + ds_feats[li].to(h.dtype)
        return h

    @staticmethod
    def chunk_mask(n, c, dev):
        m = torch.ones(n, c + n, dtype=torch.bool, device=dev)
        m[:, c:] = torch.tril(torch.ones(n, n, dtype=torch.bool, device=dev))
        return m[None, None]

    @torch.no_grad()
    def decode(self, cache, h_last, last_pos, max_new=64):
        gen, nxt = [], last_pos
        for _ in range(max_new):
            tok = int(self.model.lm_head(self.tm.norm(h_last)).float()[0, -1].argmax())
            if tok in self.STOP:
                break
            gen.append(tok)
            nxt += 1
            e = self.tm.embed_tokens(torch.tensor([[tok]], device=self.dev))
            p = torch.full((3, 1, 1), nxt, dtype=torch.long, device=self.dev)
            h_last = self.run(e, p, cache, range(self.NL))[:, -1:]
        return self.tok.decode(gen, skip_special_tokens=True)

    def first_logprobs(self, h_last):
        return F.log_softmax(self.model.lm_head(self.tm.norm(h_last)).float()[0, -1], -1)

    def q_attention(self, layer, h, pos, qrows, cand):
        """softmax attention (H, nq, |cand|) of rows qrows on rows cand at `layer`, from its input h (1,N,D): input
        RMSNorm, q/k projections with Qwen3's per-head q_norm / k_norm, M-RoPE, causal softmax over every earlier row"""
        at = layer.self_attn
        hn = layer.input_layernorm(h)
        N, nq = h.shape[1], qrows.numel()
        q = at.q_norm(at.q_proj(hn[:, qrows]).view(1, nq, self.H, self.HD)).transpose(1, 2)
        k = at.k_norm(at.k_proj(hn).view(1, N, self.G, self.HD)).transpose(1, 2)
        cos, sin = self.tm.rotary_emb(h, pos)
        q, _ = apply_rotary_pos_emb(q, q, cos[:, qrows], sin[:, qrows])
        k, _ = apply_rotary_pos_emb(k, k, cos, sin)
        logit = torch.matmul(q.float(), repeat_kv(k, self.H // self.G).float().transpose(-1, -2))[0] / math.sqrt(self.HD)
        causal = torch.arange(N, device=h.device)[None, :] > qrows[:, None]
        return torch.softmax(logit.masked_fill(causal[None], -float("inf")), -1)[:, :, cand]

    def cora_score(self, layer, h, pos, qrows, cand):
        return tl.cora_score(self.q_attention(layer, h, pos, qrows, cand))[0]

    @torch.no_grad()
    def two_level(self, emb, pos, vis, ds_feats, qrows, B, ell=ELL, keep=None):
        """one pass over rows (emb (n,D), pos (3,1,n)) in sequence order: layers 0..ell-1 on every row, CORA's top-B of
        the visual rows `vis` at layer ell (or the given absolute `keep`), layers ell..NL-1 on the text rows + kept"""
        cache = DynamicCache()
        h = self.run(emb[None], pos, cache, range(ell), None, vis, ds_feats)
        cand = torch.where(vis)[0]
        if keep is None:
            keep = cand[torch.topk(self.cora_score(self.layers[ell], h, pos, qrows, cand), min(B, cand.numel())).indices]
        sel = ~vis
        sel[keep] = True
        h2 = self.run(h[:, sel], pos[:, :, sel], cache, range(ell, self.NL))
        return cache, h2[:, -1:], int(pos[0, 0, -1]), keep, int(sel.sum())

    # ------------------------------------------------------------------ DIEM selection (eval_znc.diem / cells)
    def metric(self):
        if self.met is None:
            from types import SimpleNamespace as NS
            L0 = self.layers[0]
            at = L0.self_attn
            H, G, dh = self.H, self.G, self.HD
            # Qwen3 normalizes each head's query and key (RMSNorm over head_dim). The DIEM metric is linear in the
            # projections, so the norms' weights are folded in and their 1/rms scale is ignored (docs/znc_qwen.md).
            Wq = (at.q_proj.weight.view(H, dh, -1) * at.q_norm.weight.view(1, dh, 1)).reshape(H * dh, -1)
            Wk = (at.k_proj.weight.view(G, dh, -1) * at.k_norm.weight.view(1, dh, 1)).reshape(G * dh, -1)
            lin = lambda W: NS(weight=W, bias=None)
            shim = NS(model=NS(layers=[NS(self_attn=NS(q_proj=lin(Wq), k_proj=lin(Wk), v_proj=lin(at.v_proj.weight), head_dim=dh),
                                          input_layernorm=L0.input_layernorm)], embed_tokens=self.tm.embed_tokens),
                      config=NS(num_attention_heads=H, num_key_value_heads=G, hidden_size=self.model.config.text_config.hidden_size))
            path = os.path.join(ROOT, "results", "emq", "diem", "qwen3vl4b_metric_r1024.pt")
            self.met = dm.load_or_build(shim, len(self.tok), 1024, path, device=self.dev)
        return self.met

    def space(self, sc, K):
        key = ("a", K)
        if key in sc["spaces"]:
            return sc["spaces"][key]
        xyz, valid = sc["geo"]
        vidx = torch.where(valid.reshape(-1))[0]
        p = xyz.reshape(-1, 3)[vidx]
        if em._voxel_key_ok(p, 0.02):
            voxel, _ = em.adaptive_voxel_size_fast(p, SEL["avox"] * K, check=False)
            wcov = em.voxel_density_weights_fast(p, voxel, check=False)
        else:
            voxel, _ = em.adaptive_voxel_size(p, SEL["avox"] * K)
            wcov = em.voxel_density_weights(p, voxel)
        f = dm.decoder_features(sc["proj"].reshape(-1, sc["proj"].shape[-1])[vidx], self.metric())
        Z, _ = dm.joint_embedding(f, p, lam=1.0)
        r = em.diffuse_3d(torch.ones(vidx.numel(), device=self.dev), p, SEL["sigma"], SEL["eta"])
        w = wcov * (SEL["floor"] + r / r.mean().clamp_min(1e-12)).pow(SEL["gamma"])
        sp = dict(vidx=vidx, p=p, Z=Z, w=w)
        sc["spaces"][key] = sp
        return sp

    def diem(self, sc, K, seed=0):
        sp = self.space(sc, K)
        Z, w = sp["Z"], sp["w"]
        C, labels, _, _ = em.e_means(Z, K, w=w, T=SEL["T"], batches=None, seed=seed, revive_by="E", final_lloyd=1,
                                     revive_impl="nosync")
        reps, _, d = em.cluster_representatives(Z, C, labels, C.shape[0])
        reps = em.exact_budget(reps, K, w * d)
        m = torch.zeros(sc["V"] * NT, dtype=torch.bool, device=self.dev)
        m[sp["vidx"][reps]] = True
        return m, sp

    def cells(self, sc, P, seed=0):
        mask, sp = self.diem(sc, P, seed)
        vidx, Z = sp["vidx"], sp["Z"].float()
        loc = torch.full((sc["V"] * NT,), -1, dtype=torch.long, device=self.dev)
        loc[vidx] = torch.arange(vidx.numel(), device=self.dev)
        kept = torch.where(mask)[0]
        med = loc[kept]
        cell = torch.cat([torch.cdist(Z[i:i + 4096], Z[med]).argmin(1) for i in range(0, Z.shape[0], 4096)])
        n = torch.bincount(cell, minlength=kept.numel())
        s2 = torch.zeros(kept.numel(), device=self.dev).index_add_(0, cell, (Z - Z[med][cell]).pow(2).sum(1)) / n.clamp_min(1)
        return dict(mask=mask, Z=Z, vidx=vidx, kept=kept, med=med, cell=cell, n=n, s2=s2)


# ---------------------------------------------------------------------- zoom (peek_zoom.waterfill / zoom_tokens)
def waterfill(r, n, s2, Q, gamma):
    cap = (n - 1).clamp_min(0).double()
    Q = int(min(Q, int(cap.sum())))
    if Q <= 0:
        return torch.zeros_like(n)
    w = (r.double().clamp_min(1e-30) / r.double().max().clamp_min(1e-30)).pow(gamma) * n.double() * s2.double().clamp_min(1e-12)
    a = w.sqrt()
    lo, hi = 0.0, float((cap + 1).max() / a.clamp_min(1e-300).min())
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        tot = float((mid * a - 1).clamp(min=0).minimum(cap).sum())
        lo, hi = (mid, hi) if tot < Q else (lo, mid)
    x = (hi * a - 1).clamp(min=0).minimum(cap)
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
def zoom_tokens(Z, cell, medoid_local, q):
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


def macs_chunk(n_rows, cache_len, n_layers):
    return n_layers * (n_rows * MAC_ROW + (n_rows * cache_len + n_rows * (n_rows + 1) // 2) * MAC_PAIR)


# ---------------------------------------------------------------------- ZnC
class Prefix:
    """question-free, per (scene, K, seed, rho): cells at P, prefix rows [t0; per view VS, P tokens, VE] cached to
    layer ell, and its layer-ell input"""

    @torch.no_grad()
    def __init__(self, lab, sc, seq, K, seed, nq_med, rho=RHO, ell=ELL, P=None):
        self.M, self.B = tl.compute_M(K, lab.NL, ell, 0.5)
        self.ell = ell
        self.P = int(round(rho * (self.M - nq_med))) if P is None else P
        self.C = lab.cells(sc, self.P, seed)
        g = seq["gidx"][: seq["e_last"] + 1]
        keepv = torch.zeros(sc["V"] * NT, dtype=torch.bool, device=lab.dev)
        keepv[self.C["kept"]] = True
        rows = torch.where((g < 0) | keepv[g.clamp_min(0)])[0]
        self.rows = rows
        self.vis = g[rows] >= 0                          # P token rows within the prefix
        self.tok_rows = torch.where(self.vis)[0]
        assert torch.equal(torch.sort(g[rows][self.vis]).values, torch.sort(self.C["kept"]).values)
        assert torch.equal(g[rows][self.vis], self.C["kept"])   # raster order within views == sorted global index
        self.pos = seq["pos"][:, :, rows]
        cache = DynamicCache()
        ds = [d[g[rows][self.vis]] for d in sc["ds"]]
        self.h = lab.run(seq["emb"][rows][None], self.pos, cache, range(ell), None, self.vis, ds)
        self.kv = [(cache.layers[li].keys, cache.layers[li].values) for li in range(ell)]
        self.plen = rows.numel()

    def resume(self):
        """a fresh cache holding the prefix in layers 0..ell-1 (later layers are appended on first use; updates
        concatenate into new tensors, so the stored prefix is never modified)"""
        c = DynamicCache()
        for li, (k, v) in enumerate(self.kv):
            c.update(k, v, li)
        return c


@torch.no_grad()
def peek(lab, pre, seq):
    """question rows (user text after the images, up to <|im_end|>) through layers 0..ell-1 against the cached prefix;
    r = mean over heads and question rows of their layer-ell attention on the P token rows"""
    ell = pre.ell
    qr = seq["e_last"] + 1 + torch.arange(seq["nq"], device=lab.dev)
    cache = pre.resume()
    hq = lab.run(seq["emb"][qr][None], seq["pos"][:, :, qr], cache, range(ell), lab.chunk_mask(qr.numel(), pre.plen, lab.dev))
    h = torch.cat([pre.h, hq], 1)
    pos = torch.cat([pre.pos, seq["pos"][:, :, qr]], 2)
    A = lab.q_attention(lab.layers[ell], h, pos, pre.plen + torch.arange(qr.numel(), device=lab.dev), pre.tok_rows)
    return A.mean((0, 1))


@torch.no_grad()
def znc(lab, sc, pre, seq, gamma=GAMMA, info=None, keep=None, no_zoom=False):
    """returns (cache, last hidden, last position, kept rows of [prefix; Q; tail], n rows after the cut, Q rows)"""
    ell, C, plen = pre.ell, pre.C, pre.plen
    nq = seq["nq"]
    Qn = pre.M - nq - pre.P
    if no_zoom:
        gz = torch.zeros(0, dtype=torch.long, device=lab.dev)
        qc = torch.zeros(1, dtype=torch.long)
    else:
        r = peek(lab, pre, seq)
        qc = waterfill(r, C["n"], C["s2"], Qn, gamma)
        gz = C["vidx"][zoom_tokens(C["Z"], C["cell"], C["med"], qc)]
    # Q rows: the zoom tokens' rows of the full sequence, in sequence order (view, then raster)
    row_of = torch.full((sc["V"] * NT,), -1, dtype=torch.long, device=lab.dev)
    vr = torch.where(seq["gidx"] >= 0)[0]
    row_of[seq["gidx"][vr]] = vr
    qrows_seq = torch.sort(row_of[gz]).values
    tail = torch.arange(seq["e_last"] + 1, seq["ids"].numel(), device=lab.dev)
    rows = torch.cat([qrows_seq, tail])
    nQ = qrows_seq.numel()
    vis_rows = torch.zeros(rows.numel(), dtype=torch.bool, device=lab.dev)
    vis_rows[:nQ] = True
    ds = [d[seq["gidx"][qrows_seq]] for d in sc["ds"]]
    cache = pre.resume()
    hr = lab.run(seq["emb"][rows][None], seq["pos"][:, :, rows], cache, range(ell),
                 lab.chunk_mask(rows.numel(), plen, lab.dev), vis_rows, ds)
    h = torch.cat([pre.h, hr], 1)
    pos = torch.cat([pre.pos, seq["pos"][:, :, rows]], 2)
    vis = torch.cat([pre.vis, vis_rows])
    qrows = plen + nQ + torch.arange(nq, device=lab.dev)
    cand = torch.where(vis)[0]
    if keep is None:
        keep = cand[torch.topk(lab.cora_score(lab.layers[ell], h, pos, qrows, cand), min(pre.B, cand.numel())).indices]
    sel = ~vis
    sel[keep] = True
    h2 = lab.run(h[:, sel], pos[:, :, sel], cache, range(ell, lab.NL))
    if info is not None:
        nt = rows.numel()
        macs = (macs_chunk(plen, 0, ell) + macs_chunk(nq, plen, ell) + macs_chunk(nt, plen, ell)
                + macs_chunk(int(sel.sum()), 0, lab.NL - ell))
        info.update(P=pre.P, Q=nQ, cells=int((qc > 0).sum()), B=pre.B, M=pre.M,
                    kept_from_zoom=int(((keep >= plen) & (keep < plen + nQ)).sum()), macs=macs)
    return cache, h2[:, -1:], int(pos[0, 0, -1]), keep, int(sel.sum()), qrows_seq


def cora_macs(seq, M, B, ell, NL):
    n_text = int((seq["gidx"] < 0).sum())
    return macs_chunk(n_text + M, 0, ell) + macs_chunk(n_text + B, 0, NL - ell)


@torch.no_grad()
def cut(lab, sc, seq, K, seed, mcache, ell=ELL):
    """our pool + CORA's cut: DIEM at M, one pass, CORA's top-B at layer ell"""
    M, B = tl.compute_M(K, lab.NL, ell, 0.5)
    if (M, seed) not in mcache:
        mcache[(M, seed)] = lab.diem(sc, M, seed)[0]
    keepv = mcache[(M, seed)]
    g = seq["gidx"]
    rows = torch.where((g < 0) | keepv[g.clamp_min(0)])[0]
    vis = g[rows] >= 0
    ds = [d[g[rows][vis]] for d in sc["ds"]]
    qpos = torch.searchsorted(rows, seq["e_last"] + 1 + torch.arange(seq["nq"], device=lab.dev))
    return lab.two_level(seq["emb"][rows], seq["pos"][:, :, rows], vis, ds, qpos, B, ell)


@torch.no_grad()
def full(lab, sc, seq):
    vis = seq["gidx"] >= 0
    cache = DynamicCache()
    h = lab.run(seq["emb"][None], seq["pos"], cache, range(lab.NL), None, vis, sc["ds"])
    return cache, h[:, -1:], int(seq["pos"][0, 0, -1])


def kl(p, q):
    return float((p.exp() * (p - q)).sum())


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["unit", "full", "test"])
    ap.add_argument("--dataset", default="scanqa", choices=["scanqa", "sqa"])
    ap.add_argument("--json_path", default="")
    ap.add_argument("--frames_root", default="")
    ap.add_argument("--budgets", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no_cut", action="store_true")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    ds = a.dataset
    json_path = a.json_path or ("data/ScanQA/ScanQA_v1.0_val.json" if ds == "scanqa" else "data/SQA/SQA_test.json")
    frames_root = a.frames_root or ("data/scannetv2/ScanQA_uniform12" if ds == "scanqa" else "data/scannetv2/SQA_uniform12")
    os.chdir(ROOT)
    lab = QLab()
    print("model", MODEL, "layers", lab.NL, "heads", lab.H, lab.G, lab.HD, flush=True)

    if a.mode == "unit":
        run_unit(lab)
        return

    anns = json.load(open(json_path))
    first = {}
    for i, x in enumerate(anns):
        first.setdefault(x["scene_id"], i)
    anns = sorted(anns, key=lambda x: first[x["scene_id"]])
    if a.limit:
        anns = anns[: a.limit]
    nq_med = nq_medians(lab)[ds]
    budgets = [int(x) for x in a.budgets.split(",") if x]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done = {json.loads(l)["question_id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    fo = open(a.out, "a")
    print(f"{a.mode} {ds}: {len(anns)} questions ({len(done)} done), budgets {budgets}, nq_med {nq_med}, out {a.out}", flush=True)
    cur, t0, nd = None, time.time(), 0
    for x in anns:
        if x["question_id"] in done:
            continue
        if x["scene_id"] != cur:
            sc = lab.load_scene(os.path.join(frames_root, x["scene_id"]))
            cur, PRE, MC = x["scene_id"], {}, {}
        seq = lab.sequence(sc, question_of(x))
        gts = x["answers"] if isinstance(x["answers"], list) else [x["answers"]]
        rec = {"question_id": x["question_id"], "scene_id": x["scene_id"], "gts": gts, "nq": seq["nq"], "res": {}}
        if a.mode == "full":
            c, h, lp = full(lab, sc, seq)
            ans = lab.decode(c, h, lp)
            rec["res"]["full"] = dict(answer=ans, ok=em_ok(ans, gts), chatty=chatty(ans))
        else:
            for K in budgets:
                if K not in PRE:
                    PRE[K] = Prefix(lab, sc, seq, K, a.seed, nq_med)
                info = {}
                s0 = sync()
                c, h, lp, _, _, _ = znc(lab, sc, PRE[K], seq, info=info)
                ans = lab.decode(c, h, lp)
                info["t_ms"] = round(1e3 * (sync() - s0), 1)
                info["macs_ratio"] = round(info.pop("macs") / cora_macs(seq, PRE[K].M, PRE[K].B, ELL, lab.NL), 4)
                sfx = (f":seed={a.seed}" if a.seed else "") + f"@{K}"
                rec["res"][f"znc{sfx}"] = dict(answer=ans, ok=em_ok(ans, gts), chatty=chatty(ans), **info)
                if not a.no_cut:
                    c, h, lp, _, _ = cut(lab, sc, seq, K, a.seed, MC)
                    ans = lab.decode(c, h, lp)
                    rec["res"][f"cut20{sfx}"] = dict(answer=ans, ok=em_ok(ans, gts), chatty=chatty(ans))
        fo.write(json.dumps(rec) + "\n")
        fo.flush()
        nd += 1
        if nd % 100 == 0:
            print(f"{nd + len(done)}/{len(anns)} questions, {(time.time() - t0) / nd:.2f} s/question, {time.strftime('%H:%M')}", flush=True)
    print("EVAL DONE", flush=True)



def nq_medians(lab):
    """median question-row count (user text after the images, Qwen tokenizer, with the instruction) on the dev splits"""
    out = {}
    for ds, path in (("scanqa", "data/ScanQA/ScanQA_dev.json"), ("sqa", "data/SQA/SQA_val.json")):
        a = json.load(open(path))
        n = []
        for x in a:
            ids = lab.tok(question_of(x) + lab.instr, add_special_tokens=False)["input_ids"]
            n.append(len(ids))
        out[ds] = int(np.median(n))
    return out


def run_unit(lab):
    """U0-U4 on the first dev scene (ScanQA dev, not a test split)"""
    out = {}
    anns = json.load(open("data/ScanQA/ScanQA_dev.json"))
    fr = "data/scannetv2/ScanQA_dev12"
    sid = sorted({x["scene_id"] for x in anns if os.path.exists(os.path.join(fr, x["scene_id"]))})[0]
    sc = lab.load_scene(os.path.join(fr, sid))
    qs = [y for y in anns if y["scene_id"] == sid][:3]
    # U0: manual forward == HF forward (first-token log-probs) and the greedy answers == HF generate
    u0 = []
    for x in qs:
        seq = lab.sequence(sc, question_of(x))
        c, h, lp = full(lab, sc, seq)
        lpA = lab.first_logprobs(h)
        ansA = lab.decode(c, h, lp)
        imgs = [Image.open(os.path.join(fr, sid, "color", p)).convert("RGB").resize((640, 480), Image.BICUBIC)
                for p in frames(os.path.join(fr, sid, "color"))]
        msgs = [{"role": "user", "content": [{"type": "image"}] * sc["V"] + [{"type": "text", "text": question_of(x) + lab.instr}]}]
        text = lab.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = lab.proc(text=[text], images=imgs, return_tensors="pt").to(lab.dev)
        assert torch.equal(inp["input_ids"][0], seq["ids"]), "processor ids differ from the manual expansion"
        o = lab.model(**inp)
        lpB = F.log_softmax(o.logits.float()[0, -1], -1)
        g = lab.model.generate(**inp, max_new_tokens=64, do_sample=False, temperature=None, top_p=None, top_k=None)
        ansB = lab.tok.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        u0.append(dict(kl=kl(lpB, lpA), answers=[ansA, ansB]))
    out["U0"] = u0
    out["U0_pass"] = all(e["kl"] < 1e-2 and e["answers"][0] == e["answers"][1] for e in u0)
    x = qs[0]
    seq = lab.sequence(sc, question_of(x))
    K = 162
    pre = Prefix(lab, sc, seq, K, 0, 10)
    info = {}
    cA, hA, lpA, keep, _, qrs = znc(lab, sc, pre, seq, info=info)
    lA = lab.first_logprobs(hA)
    # U1: one pass over [prefix; Q; tail] with the same kept set
    tail = torch.arange(seq["e_last"] + 1, seq["ids"].numel(), device=lab.dev)
    rows = torch.cat([pre.rows, qrs, tail])
    vis = seq["gidx"][rows] >= 0
    ds = [d[seq["gidx"][rows][vis]] for d in sc["ds"]]
    cB, hB, lpB, keepB, _ = lab.two_level(seq["emb"][rows], seq["pos"][:, :, rows], vis, ds, None, pre.B, ELL, keep=keep)
    out.update(P=pre.P, Q=info["Q"], B=pre.B, M=pre.M, kept_from_zoom=info["kept_from_zoom"],
               U1_kl=kl(lab.first_logprobs(hB), lA), U1_answers=[lab.decode(cA, hA, lpA), lab.decode(cB, hB, lpB)])
    out["U1_pass"] = out["U1_kl"] < 1e-2 and out["U1_answers"][0] == out["U1_answers"][1]
    # U2: peek against the layer-ell prefix == peek from one pass over [prefix; question]
    rP = peek(lab, pre, seq)
    qr = seq["e_last"] + 1 + torch.arange(seq["nq"], device=lab.dev)
    rows2 = torch.cat([pre.rows, qr])
    vis2 = seq["gidx"][rows2] >= 0
    c2 = DynamicCache()
    h2 = lab.run(seq["emb"][rows2][None], seq["pos"][:, :, rows2], c2, range(ELL), None, vis2,
                 [d[seq["gidx"][rows2][vis2]] for d in sc["ds"]])
    A = lab.q_attention(lab.layers[ELL], h2, seq["pos"][:, :, rows2], pre.plen + torch.arange(qr.numel(), device=lab.dev), pre.tok_rows)
    rF = A.mean((0, 1))
    out["U2_rel_maxdiff"] = float((rF - rP).abs().max() / rF.abs().max())
    out["U2_top10_overlap"] = len(set(torch.topk(rF, 10).indices.tolist()) & set(torch.topk(rP, 10).indices.tolist()))
    out["U2_pass"] = out["U2_rel_maxdiff"] < 5e-2
    # U3: no zoom with P = M equals our pool + CORA's cut (same kept set, same answer)
    preM = Prefix(lab, sc, seq, K, 0, 10, P=tl.compute_M(K, lab.NL, ELL, 0.5)[0])
    c3, h3, lp3, keep3, _, _ = znc(lab, sc, preM, seq, no_zoom=True)
    c4, h4, lp4, keep4, _ = cut(lab, sc, seq, K, 0, {})
    g3 = seq["gidx"][preM.rows[keep3]]
    rows4 = torch.where((seq["gidx"] < 0) | preM.C["mask"][seq["gidx"].clamp_min(0)])[0]
    g4 = seq["gidx"][rows4[keep4]]
    out["U3_same_kept"] = bool(torch.equal(torch.sort(g3).values, torch.sort(g4).values))
    # staged (masked SDPA) and one-pass (causal SDPA) differ in bf16 rounding; CORA's min-max score turns that into
    # flips at the top-B boundary (score gaps there ~1e-4): 0-3 of 104-208 tokens on 12 dev cases (docs/znc_qwen.md)
    out["U3_kept_overlap"] = len(set(g3.tolist()) & set(g4.tolist())) / max(1, g4.numel())
    out["U3_kl"] = kl(lab.first_logprobs(h4), lab.first_logprobs(h3))
    out["U3_answers"] = [lab.decode(c3, h3, lp3), lab.decode(c4, h4, lp4)]
    out["U3_pass"] = out["U3_kept_overlap"] >= 0.97 and out["U3_kl"] < 1e-2 and out["U3_answers"][0] == out["U3_answers"][1]
    # U4: compute ratio to CORA's two-level schedule
    out["U4_macs_ratio"] = info["macs"] / cora_macs(seq, pre.M, pre.B, ELL, lab.NL)
    out["U4_pass"] = out["U4_macs_ratio"] <= 1.005
    out["nq_medians_dev"] = nq_medians(lab)
    out["all_pass"] = all(v for k, v in out.items() if k.endswith("_pass"))
    os.makedirs("results/znc_qwen", exist_ok=True)
    json.dump(out, open("results/znc_qwen/unit.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
    print("UNIT DONE")


if __name__ == "__main__":
    main()
