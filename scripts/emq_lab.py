"""
[EMQ] research harness: e-means token quantization for multi-view 3D QA.

One model load. Per scene (cached): vision tower, projector, 3D back-projection,
question-agnostic e-means scene codebook ("pool"), and the LLM KV cache of the
pool prefix. Per question: a probe that runs only the question tokens on top
of the cached pool prefix up to layer L and reads question->token attention,
then every requested variant builds its K-token set and answers with the same
HF greedy `generate` call the official eval uses. CoVeR is one of the variants,
so every comparison is paired on identical inputs.

Usage (ScanQA val, two budgets, every 5th question):
  python scripts/emq_lab.py --budgets 787,1225 --stride 5 --variants cover,emq0,top,topd,wem
"""
import argparse
import copy
import json
import math
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)

from llava.mm_utils import get_model_name_from_path, tokenizer_image_token  # noqa: E402
from llava.conversation import conv_templates  # noqa: E402
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN  # noqa: E402
from llava.model.builder import load_pretrained_model  # noqa: E402
from llava.model import emeans as em  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

PATCH = 14
GRID = 27
NTOK = GRID * GRID


# ----------------------------------------------------------------------------
# args
# ----------------------------------------------------------------------------
def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="scanqa", choices=["scanqa", "sqa", "openeqa"])
    p.add_argument("--json_path", default=None)
    p.add_argument("--frames_root", default=None)
    p.add_argument("--attn", default="flash_attention_2", help="attention backend; sdpa is needed for key-bias hooks")
    p.add_argument("--budgets", default="1225")
    p.add_argument("--variants", default="cover,emq0,top,topd,wem")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--out", default=None)
    p.add_argument("--tag", default="lab")
    # scene codebook
    p.add_argument("--pool_mult", type=float, default=2.0)
    p.add_argument("--pool_min", type=int, default=2048)
    p.add_argument("--pool_emit", default="medoid", choices=["medoid", "mean"])
    p.add_argument("--lam", type=float, default=1.0, help="weight of appearance vs geometry in the joint metric")
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--voxel", type=float, default=0.10, help="coverage-prior voxel (m)")
    p.add_argument("--T", type=int, default=10)
    p.add_argument("--stream", action="store_true", help="one view per e-means batch (streaming)")
    p.add_argument("--valid_frac", type=float, default=0.5)
    p.add_argument("--fill_depth", type=int, default=0, help="1: depth-hole content patches get the nearest valid 3D position")
    p.add_argument("--n_frames", type=int, default=0, help=">0: sample this many frames from frames_square instead of the 12-view folder")
    # probe
    p.add_argument("--layer", default="20")
    p.add_argument("--query", default="all", choices=["all", "last"])
    # selection
    p.add_argument("--sigma", type=float, default=0.5)
    p.add_argument("--eta", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--floor", type=float, default=0.1)
    p.add_argument("--emit", default="medoid", choices=["medoid", "mean", "maxrel"])
    p.add_argument("--save_sets", action="store_true")
    p.add_argument("--diag", action="store_true",
                   help="[DIEM report] per-variant peak GPU memory and a hash of the selected token set in each record")
    p.add_argument("--hf_generate", action="store_true", help="decode with HF generate (needs memory for full-prompt logits)")
    p.add_argument("--sit_join", default="", help="separator between SQA3D situation and question (eval_sqa.py uses none)")
    p.add_argument("--skip_from", default="", help="comma-separated result jsonl files: variant@budget entries already "
                   "there are not recomputed (a question with all of them is skipped)")
    p.add_argument("--pca_seed", type=int, default=-1,
                   help=">=0: seed the randomized PCA of the joint embedding (deterministic selections)")
    p.add_argument("--cover_nosync", action="store_true",
                   help="CoVeR with a sync-free FPS loop: same token set (verified), no host-device sync per step")
    p.add_argument("--settle_s", type=float, default=120.0,
                   help="a scene is ready when its color/depth/pose counts match and no file changed for this many seconds")
    return p.parse_args()


# ----------------------------------------------------------------------------
# model + data
# ----------------------------------------------------------------------------
class Lab:
    def __init__(self, args):
        import eval_scanqa as ev
        self.args = args
        model_path = os.path.join(ROOT, "model/llava-onevision-qwen2-7b-ov")
        tok, model, proc, _ = load_pretrained_model(
            model_path, None, model_name=get_model_name_from_path(model_path), device_map="auto",
            attn_implementation=getattr(args, "attn", "flash_attention_2"), visual_token_num=3499, voxel_ratio=0.4,
            token_method="cover", multimodal=True, overwrite_config={"image_aspect_ratio": None})
        model.eval()
        model.visual_token_num = 3499
        model.voxel_ratio = 0.4
        model.token_method = "cover"
        model.cover_mod = None
        model._cover_key_bias = None
        model._keep_orig_pos = False
        self.model, self.tok, self.proc = model, tok, proc
        self.dev = "cuda"
        ev.image_processor = proc
        ev.device = self.dev
        self.ev = ev
        self.layers = model.model.layers
        a0 = self.layers[0].self_attn
        self.H, self.KVH, self.HD = a0.num_heads, a0.num_key_value_heads, a0.head_dim
        self.newline = model.model.image_newline.detach()
        self.embed = model.get_model().embed_tokens
        self._sg = None

    def map_predictor(self, path="results/map/predictor.pt"):
        """[MAP-3D] the distilled LLM-attention predictor (loaded once per path)"""
        if getattr(self, "_map", None) is None:
            self._map = {}
        if path not in self._map:
            from llava.model.map_predictor import AttnPredictor
            ck = torch.load(os.path.join(ROOT, path) if not os.path.isabs(path) else path, map_location=self.dev)
            m = AttnPredictor(**{k: v for k, v in ck.get("config", {}).items()}).to(self.dev).eval()
            m.load_state_dict(ck["state"])
            self._map[path] = m
        return self._map[path]

    def siglip(self):
        if self._sg is None:
            from llava.model.siglip_rel import SiglipRelevance
            self._sg = SiglipRelevance(device=self.dev)
        return self._sg

    # -------------------------------------------------------------- scene
    @torch.inference_mode()
    def load_scene(self, scene_dir):
        ev = self.ev
        cps = ev.list_first_n_frames(os.path.join(scene_dir, "color"))
        dps = ev.list_first_n_frames(os.path.join(scene_dir, "depth"))
        pps = ev.list_first_n_frames(os.path.join(scene_dir, "pose"))
        nf = int(getattr(self.args, "n_frames", 0) or 0)
        if nf > 0:
            # same rule as scripts/image_sampling.py, applied to the full frame set
            full = os.path.join(ROOT, "data/scannetv2/frames_square", os.path.basename(scene_dir))
            allc = ev.list_first_n_frames(os.path.join(full, "color"))
            n = len(allc)
            sel = allc if n <= nf else [allc[round(i * (n - 1) / nf)] for i in range(nf)]
            stems = [os.path.splitext(os.path.basename(p))[0] for p in sel]
            cps = sel
            dps = [os.path.join(full, "depth", s + ".png") for s in stems]
            pps = [os.path.join(full, "pose", s + ".txt") for s in stems]
            scene_dir = full
        imgs = [ev.load_image(p).to(dtype=torch.float16, device=self.dev) for p in cps]
        size0 = Image.open(cps[0]).size
        depths = [ev.load_depth(d) for d in dps]
        poses = [ev.load_pose(p) for p in pps]
        intrinsic = ev.build_intrinsic(scene_dir, size0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        images = torch.stack(imgs, 0)
        vt = self.model.get_model().get_vision_tower()(images)        # (V,729,1152)
        proj = self.model.get_model().mm_projector(vt)                 # (V,729,3584)
        torch.cuda.synchronize()
        t_vis = time.perf_counter() - t0
        V = vt.shape[0]
        xyz_cover = self.model.patch_xyz(intrinsic, PATCH, depths, poses).to(self.dev)  # CoVeR's own points
        # valid-pixel 3D mean and depth coverage per patch (our points)
        xyz = torch.zeros(V, NTOK, 3, device=self.dev)
        frac = torch.zeros(V, NTOK, device=self.dev)
        Hc = GRID * PATCH
        for b in range(V):
            world = self.model.compute_projection(intrinsic, depths[b], poses[b])[:Hc, :Hc]  # (H,W,3)
            ok = (depths[b][:Hc, :Hc] > 0).float()
            okp = ok.reshape(GRID, PATCH, GRID, PATCH)
            cnt = okp.sum((1, 3))
            s = (world * ok[..., None]).reshape(GRID, PATCH, GRID, PATCH, 3).sum((1, 3))
            xyz[b] = (s / cnt.clamp_min(1)[..., None]).reshape(NTOK, 3)
            frac[b] = (cnt / (PATCH * PATCH)).reshape(NTOK)
        pix = images[:, :, :Hc, :Hc].float().reshape(V, 3, GRID, PATCH, GRID, PATCH)
        is_pad = (pix.amax(dim=(1, 3, 5)) - pix.amin(dim=(1, 3, 5)) < 1e-6).reshape(V, NTOK)
        valid = (frac >= self.args.valid_frac) & ~is_pad & torch.isfinite(xyz).all(-1)
        # depth holes (glass, screens, registration borders) are real content:
        # fill=1 gives them the 3D position of the nearest valid patch on the image grid
        xyz_f, valid_f = fill_holes(xyz, valid, ~is_pad)
        sc = dict(V=V, vt=vt, proj=proj, images=images, xyz_cover=xyz_cover, depths=depths, geo={0: (xyz, valid), 1: (xyz_f, valid_f)},
                  is_pad=is_pad, t_vis=t_vis, frames=cps, spaces={})
        a = self.args
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        sp = self.space(sc, a.fill_depth, a.lam, a.voxel)
        torch.cuda.synchronize()
        sc["t_space"] = time.perf_counter() - t0
        sc.update(sp)              # default space: vidx, Z, wcov, p, batches, xyz, valid
        return sc

    def space(self, sc, fill, lam, voxel, geo=1, avox=0.0, K=0, fast=False):
        """Joint geometry-semantic embedding + coverage prior over valid tokens (cached per scene).
        avox=c > 0: adaptive coverage voxel, edge chosen per scene so that about c*K voxels are occupied.
        fast=True: the voxel bisection and coverage prior from packed 1-D voxel keys (em.adaptive_voxel_size_fast,
        em.voxel_density_weights_fast): identical edge and weights, lower latency."""
        key = (int(fill), float(lam), float(voxel) if avox <= 0 else ("a", float(avox), int(K)), int(geo))
        if key in sc["spaces"]:
            return sc["spaces"][key]
        a = self.args
        xyz, valid = sc["geo"][int(fill)]
        vidx = torch.where(valid.reshape(-1))[0]
        f = sc["vt"].reshape(-1, sc["vt"].shape[-1])[vidx]
        p = xyz.reshape(-1, 3)[vidx]
        zkey = (int(fill), float(lam), int(geo))
        zc = sc.setdefault("zcache", {})          # the embedding does not depend on the voxel
        if zkey in zc:
            Z = zc[zkey]
        elif lam > 0:
            if getattr(a, "pca_seed", -1) >= 0:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.manual_seed(a.pca_seed)
                    Z, _ = em.joint_embedding(f, p, lam=lam, rank=a.rank)
            else:
                Z, _ = em.joint_embedding(f, p, lam=lam, rank=a.rank)
            if not geo:
                Z = Z[:, 3:].contiguous()   # ablation: appearance block only (no 3D position in the clustering space)
        else:
            pc = p - p.mean(0, keepdim=True)
            Z = pc / pc.pow(2).sum(1).mean().clamp_min(1e-12).sqrt()
        zc[zkey] = Z
        if fast and voxel > 0 and em._voxel_key_ok(p, min(0.02, float(voxel))):
            # one bound check covers the bisection's smallest edge (0.02 m) and the fixed edge
            if avox > 0:
                voxel, _ = em.adaptive_voxel_size_fast(p, avox * K, check=False)
            wcov = em.voxel_density_weights_fast(p, voxel, check=False)
        else:
            if avox > 0:
                voxel, _ = em.adaptive_voxel_size(p, avox * K)
            wcov = em.voxel_density_weights(p, voxel) if voxel > 0 else torch.ones(p.shape[0], device=p.device)
        view = vidx // NTOK
        batches = [torch.where(view == v)[0] for v in range(sc["V"])] if a.stream else None
        A = None if lam <= 0 else (Z if not geo else Z[:, 3:])      # appearance block (for the appearance prior)
        sp = dict(vidx=vidx, Z=Z, wcov=wcov, p=p, batches=batches, xyz=xyz, valid=valid, A=A, voxel=float(voxel))
        sc["spaces"][key] = sp
        return sp

    def diem_metric(self, rank):
        """[DIEM] decoder-induced metric factor B (rank x d) from the frozen layer-0 RMSNorm, q/k/v projections and
        the vocabulary embedding table (llava/model/diem.py). Built once per backbone and rank, cached on disk;
        no decoder layer runs."""
        if getattr(self, "_diem", None) is None:
            self._diem = {}
        if rank not in self._diem:
            from llava.model import diem as dm
            path = os.path.join(ROOT, "results", "emq", "diem", f"metric_r{int(rank)}.pt")
            self._diem[rank] = dm.load_or_build(self.model, len(self.tok), int(rank), path, device=self.dev)
        return self._diem[rank]

    def diem_space(self, sc, sp, rank, lam):
        """[DIEM] `sp` with its appearance block replaced by the decoder-induced feature B RMSNorm_0(x_i) of the
        projected tokens x_i the LLM receives (sc["proj"]). Valid tokens, geometry block, coverage prior and batches
        are those of `sp`; `sp` itself is not modified. Cached per scene."""
        from llava.model import diem as dm
        dc = sc.setdefault("diem_spaces", {})
        key = (id(sp), int(rank), float(lam))
        if key not in dc:
            met = self.diem_metric(rank)
            x = sc["proj"].reshape(-1, sc["proj"].shape[-1])[sp["vidx"]]
            f = dm.decoder_features(x, met)
            Z, sD = dm.joint_embedding(f, sp["p"], lam=lam)
            dc[key] = dict(vidx=sp["vidx"], Z=Z, wcov=sp["wcov"], p=sp["p"], batches=sp["batches"], xyz=sp["xyz"],
                           valid=sp["valid"], A=Z[:, 3:], voxel=sp["voxel"], diem_sD=sD)
        return dc[key]

    def l0_relevance(self, sc, sp, question, rank=128):
        """[DIEM-Q] question relevance from the decoder's layer-0 content attention, computed from parameters only:
        r_i = n/(H|T_q|) sum_{t,h} softmax_i(q_{t,h} . k_{i,g(h)} / sqrt(d_h)) over the valid tokens of `sp`
        (llava/model/diem.py, docs/diem_math.md §11). Visual keys are cached per scene; no decoder layer runs."""
        from llava.model import diem as dm
        met = self.diem_metric(rank)
        if getattr(self, "_l0p", None) is None:
            self._l0p = dm.layer0_params(self.model, self.dev)
        kc = sc.setdefault("l0_keys", {})
        kk = id(sp["vidx"])
        if kk not in kc:
            x = sc["proj"].reshape(-1, sc["proj"].shape[-1])[sp["vidx"]]
            kc[kk] = dm.layer0_keys(dm.rmsnorm(x, met["norm_w"], met["eps"]), self._l0p)
        ids = self.tok(question, add_special_tokens=False, return_tensors="pt").input_ids[0]
        return dm.layer0_relevance(ids, kc[kk], self._l0p, met["norm_w"], met["eps"])

    def log_quality(self, sc, sp, fill):
        """Best-view quality over the space's valid tokens: lq = log(patches per m^2) from em.patch_log_quality on
        the MEASURED geometry (fill level 0). Hole-filled patches copy a neighbour's position, so their footprint is
        an artefact (collapsed centres, A ~ 0); they and patches whose footprint is undefined get the lowest quality.
        Measured values are clipped to their [5%, 95%] quantiles [lo, hi]. Returns (lq (n,), Delta = hi - lo).
        Cached per scene and token set."""
        key = ("lq", int(fill), int(sp["vidx"].numel()))
        if key not in sc:
            xyz0, valid0 = sc["geo"][0]
            lq_all = em.patch_log_quality(xyz0, valid0, GRID).reshape(-1)
            lq = lq_all[sp["vidx"]]
            meas = valid0.reshape(-1)[sp["vidx"]] & torch.isfinite(lq)
            if bool(meas.any()):
                lo, hi = float(torch.quantile(lq[meas], 0.05)), float(torch.quantile(lq[meas], 0.95))
            else:
                lo, hi = 0.0, 1e-6
            lq = torch.where(meas, lq.clamp(lo, hi), torch.full_like(lq, lo))
            sc[key] = (lq, max(hi - lo, 1e-6))
        return sc[key]

    # ------------------------------------------------------------- prompt
    def prompt_parts(self, question, V):
        q = DEFAULT_IMAGE_TOKEN * V + f"{question} \n\n"
        conv = copy.deepcopy(conv_templates["qwen_1_5"])
        conv.append_message(conv.roles[0], q)
        conv.append_message(conv.roles[1], None)
        ids = tokenizer_image_token(conv.get_prompt(), self.tok, IMAGE_TOKEN_INDEX, return_tensors="pt")
        pos = torch.where(ids == IMAGE_TOKEN_INDEX)[0]
        assert pos.numel() == V and int(pos[-1] - pos[0]) == V - 1, "images must be consecutive"
        t0 = self.embed(ids[: int(pos[0])].to(self.dev))
        t1 = self.embed(ids[int(pos[-1]) + 1:].to(self.dev))
        return t0, t1

    def visual_blocks(self, sc, mask, feat=None):
        """Per view: kept tokens in raster order, then image_newline (the OV layout)."""
        src = sc["proj"] if feat is None else feat
        out, gidx = [], []
        nl = self.newline[None].to(src.dtype)
        for v in range(sc["V"]):
            idx = torch.where(mask[v])[0]
            out.append(src[v, idx])
            out.append(nl)
            gidx.append(idx + v * NTOK)
            gidx.append(torch.full((1,), -1, device=self.dev, dtype=torch.long))
        return torch.cat(out, 0), torch.cat(gidx, 0)

    # ----------------------------------------------------------- generate
    @torch.inference_mode()
    def answer(self, t0, vis, t1):
        emb = torch.cat([t0, vis, t1], 0)[None]
        self.model._cover_key_bias = None
        self.model._keep_orig_pos = False
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = super(type(self.model), self.model).generate(
            position_ids=None, attention_mask=None, inputs_embeds=emb,
            do_sample=False, temperature=0, max_new_tokens=128)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        return self.tok.batch_decode(out, skip_special_tokens=True)[0], dt, int(out.shape[1])

    # -------------------------------------------------------------- probe
    @torch.inference_mode()
    def answer_kv(self, cache, s, keep_pos, suffix, max_new=128, penalty=1.05):
        """Answer from the scene's full-context KV cache restricted to `keep_pos` prefix slots.

        The kept entries keep their original RoPE positions; the question continues at
        position s (as in the probe). Greedy decoding with the model's repetition penalty
        on generated tokens, stopping at <|im_end|>/<|endoftext|> (same as HF generate here)."""
        sl = DynamicCache()
        for li in range(len(cache.key_cache)):
            sl.key_cache.append(cache.key_cache[li][:, :, keep_pos])
            sl.value_cache.append(cache.value_cache[li][:, :, keep_pos])
        sl._seen_tokens = int(keep_pos.numel())
        return self._greedy(sl, suffix, s, max_new, penalty)

    def orig_slots(self, sc, mask):
        """Position of every visual-block entry (kept tokens + per-view newline) in the all-token layout."""
        out = []
        for v in range(sc["V"]):
            out.append(torch.where(mask[v])[0] + v * (NTOK + 1))
            out.append(torch.full((1,), v * (NTOK + 1) + NTOK, device=self.dev, dtype=torch.long))
        return torch.cat(out, 0)

    @torch.inference_mode()
    def answer_fresh(self, t0, vis, t1, max_new=128, penalty=1.05, slots=None, V=None):
        """Fresh prefill + greedy decode without materializing full-sequence logits
        (HF's forward builds (L x vocab) fp32 logits, ~5 GB for the 8.8k-token sequence).
        slots (optional): original positions of the visual entries (orig_slots); the kept tokens then keep the
        RoPE positions they have in the all-token sequence and the question starts where it would with all tokens."""
        emb = torch.cat([t0, vis, t1], 0)
        pos = None
        if slots is not None:
            n0, n1 = t0.shape[0], t1.shape[0]
            pos = torch.cat([torch.arange(n0, device=self.dev), n0 + slots,
                             n0 + V * (NTOK + 1) + torch.arange(n1, device=self.dev)])
        return self._greedy(DynamicCache(), emb, 0, max_new, penalty, pos=pos)

    def _greedy(self, sl, suffix, s, max_new, penalty, pos=None):
        m = suffix.shape[0]
        torch.cuda.synchronize()
        t = time.perf_counter()
        pos = torch.arange(s, s + m, device=self.dev)[None] if pos is None else pos[None]
        out = self.model.model(inputs_embeds=suffix[None], past_key_values=sl, position_ids=pos, use_cache=True)
        h = out[0][:, -1]
        gen, nxt = [], int(pos[0, -1]) + 1
        for _ in range(max_new):
            logits = self.model.lm_head(h).float()[0]
            if gen:
                ids = torch.tensor(sorted(set(gen)), device=self.dev)
                sc_ = logits[ids]
                logits[ids] = torch.where(sc_ < 0, sc_ * penalty, sc_ / penalty)
            tok = int(logits.argmax())
            if tok in (151645, 151643):
                break
            gen.append(tok)
            e = self.embed(torch.tensor([[tok]], device=self.dev))
            out = self.model.model(inputs_embeds=e, past_key_values=sl,
                                   position_ids=torch.tensor([[nxt]], device=self.dev), use_cache=True)
            nxt += 1
            h = out[0][:, -1]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        return self.tok.decode(gen, skip_special_tokens=True), dt, len(gen)

    @torch.inference_mode()
    def prefill(self, emb):
        cache = DynamicCache()
        self.model.model(inputs_embeds=emb[None], past_key_values=cache, use_cache=True)
        return cache

    @torch.inference_mode()
    def probe(self, cache, s, suffix, layers, query="all"):
        """Question tokens over the cached prefix up to max(layers); returns the
        attention (heads- and query-averaged) on each of the s prefix positions."""
        m = suffix.shape[0]
        acc = torch.zeros(s, device=self.dev, dtype=torch.float32)
        deepest = max(layers)
        rows = torch.arange(m, device=self.dev) if query == "all" else torch.tensor([m - 1], device=self.dev)
        H, KVH, HD = self.H, self.KVH, self.HD

        class Done(Exception):
            pass

        def make(li):
            def hook(module, args, kwargs):
                h = kwargs["hidden_states"]
                pos = kwargs["position_ids"]
                pkv = kwargs["past_key_value"]
                q = module.q_proj(h).view(1, m, H, HD).transpose(1, 2)
                k = module.k_proj(h).view(1, m, KVH, HD).transpose(1, 2)
                cos, sin = module.rotary_emb(k, seq_len=s + m)
                q, k = apply_rotary_pos_emb(q, k, cos, sin, pos)
                kp = pkv.key_cache[li][:, :, :s]
                kall = repeat_kv(torch.cat([kp, k], 2), H // KVH)
                att = torch.matmul(q[:, :, rows].float(), kall.float().transpose(-1, -2)) / math.sqrt(HD)
                qpos = rows[:, None] + s
                kpos = torch.arange(s + m, device=h.device)[None, :]
                att = att.masked_fill((kpos > qpos)[None, None], float("-inf")).softmax(-1)
                acc.add_(att[0].mean(0).mean(0)[:s])
                if li == deepest:
                    raise Done()
            return hook

        hs = [self.layers[li].self_attn.register_forward_pre_hook(make(li), with_kwargs=True) for li in layers]
        try:
            pos = torch.arange(s, s + m, device=self.dev)[None]
            self.model.model(inputs_embeds=suffix[None], past_key_values=cache, position_ids=pos, use_cache=True)
        except Done:
            pass
        finally:
            for hd in hs:
                hd.remove()
            for li in range(len(cache.key_cache)):
                cache.key_cache[li] = cache.key_cache[li][:, :, :s]
                cache.value_cache[li] = cache.value_cache[li][:, :, :s]
            cache._seen_tokens = s
        return acc / len(layers)

    @torch.inference_mode()
    def probe_direct(self, emb, s, m, layer, query="all"):
        """Relevance without a scene prefill or cache: one forward pass over [header; visual; question] that stops
        at the input of `layer` and reads the question rows' attention on the s prefix positions (heads- and
        query-averaged, as in probe()). layer=0 runs no transformer layer at all: layer-0 keys come straight from
        the token embeddings. For the same layer this equals probe() exactly (prefix KV invariance)."""
        T = emb.shape[0]
        H, KVH, HD = self.H, self.KVH, self.HD
        rows = torch.arange(m, device=self.dev) if query == "all" else torch.tensor([m - 1], device=self.dev)
        out = {}

        class Done(Exception):
            pass

        def hook(module, args, kwargs):
            h = kwargs["hidden_states"]                                   # (1, T, d), after the input norm
            q = module.q_proj(h[:, s:]).view(1, m, H, HD).transpose(1, 2)
            k = module.k_proj(h).view(1, T, KVH, HD).transpose(1, 2)
            cos, sin = module.rotary_emb(k, seq_len=T)
            q, _ = apply_rotary_pos_emb(q, q, cos, sin, torch.arange(s, T, device=h.device)[None])
            k, _ = apply_rotary_pos_emb(k, k, cos, sin, torch.arange(T, device=h.device)[None])
            kall = repeat_kv(k, H // KVH)
            att = torch.matmul(q[:, :, rows].float(), kall.float().transpose(-1, -2)) / math.sqrt(HD)
            qpos = rows[:, None] + s
            kpos = torch.arange(T, device=h.device)[None, :]
            att = att.masked_fill((kpos > qpos)[None, None], float("-inf")).softmax(-1)
            out["acc"] = att[0].mean(0).mean(0)[:s]
            raise Done()

        hd = self.layers[layer].self_attn.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            self.model.model(inputs_embeds=emb[None], position_ids=torch.arange(T, device=self.dev)[None],
                             use_cache=False)
        except Done:
            pass
        finally:
            hd.remove()
        return out["acc"]


def knn_mean_dist(A, k=16, chunk=2048):
    """Mean Euclidean distance of each row of A to its k nearest other rows."""
    out = torch.empty(A.shape[0], device=A.device)
    A = A.float()
    for s0 in range(0, A.shape[0], chunk):
        d2 = torch.cdist(A[s0:s0 + chunk], A).pow(2)
        v, _ = d2.topk(min(k + 1, A.shape[0]), largest=False, dim=1)
        out[s0:s0 + chunk] = v[:, 1:].clamp_min(0).sqrt().mean(1)
    return out


def fill_holes(xyz, valid, content, iters=GRID):
    """Propagate 3D positions from valid patches into invalid content patches
    (4-neighbour mean, repeated). xyz (V,729,3), valid/content (V,729) bool."""
    V = xyz.shape[0]
    X = xyz.view(V, GRID, GRID, 3).permute(0, 3, 1, 2).clone()          # (V,3,G,G)
    ok = valid.view(V, 1, GRID, GRID).float()
    tgt = (content & ~valid).view(V, 1, GRID, GRID)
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
    out_valid = (ok[:, 0] > 0).view(V, NTOK) & content.view(V, NTOK) | valid
    return X.permute(0, 2, 3, 1).reshape(V, NTOK, 3), out_valid


# ----------------------------------------------------------------------------
# token sets
# ----------------------------------------------------------------------------
def fps_nosync(model, xyz, K, voxel_ratio=0.4):
    """llava_arch.voxel_fps_select (CoVeR) with the same arithmetic and tie-breaking, but the FPS loop
    indexes with index_select / index_fill_ instead of a 0-d CUDA tensor, which forces a host-device
    sync on every step in the released code. Same output (checked in scripts/bench_time.py)."""
    M = xyz.shape[0]
    if M <= K:
        return torch.arange(M, device=xyz.device)
    n_voxel = max(1, int(K * voxel_ratio))
    lo, hi = 0.02, 5.0
    for _ in range(16):
        mid = (lo + hi) / 2
        G = torch.unique(torch.floor(xyz / mid).long(), dim=0).shape[0]
        if G > n_voxel * 1.05:
            lo = mid
        elif G < n_voxel * 0.95:
            hi = mid
        else:
            break
    skel_idx, _, vox_cnt = model.voxel_skeletons(xyz, mid)
    G = skel_idx.shape[0]
    n_fps = K - G
    if n_fps <= 0:
        return skel_idx if G == K else skel_idx[vox_cnt.argsort(descending=True)[:K]]
    min_dist = torch.cdist(xyz[skel_idx], xyz, p=2).pow(2).min(dim=0).values
    min_dist[skel_idx] = -1.0
    out = torch.empty(n_fps, dtype=torch.long, device=xyz.device)
    for i in range(n_fps):
        far = min_dist.argmax().view(1)
        out[i:i + 1] = far
        d = ((xyz - xyz.index_select(0, far)) ** 2).sum(-1)
        torch.minimum(min_dist, d, out=min_dist)
        min_dist.index_fill_(0, far, -1.0)
    return torch.cat([skel_idx, out])


def cover_mask(lab, sc, K):
    """CoVeR exactly as llava_arch.cover (voxel skeletons + FPS on its own 3D points)."""
    allx = sc["xyz_cover"].reshape(-1, 3)
    ok = torch.isfinite(allx).all(-1) & (allx.abs().sum(-1) > 1e-6)
    vi = torch.where(ok)[0]
    if vi.numel() <= K:
        sel = vi
    elif getattr(lab.args, "cover_nosync", False):
        sel = vi[fps_nosync(lab.model, allx[vi], K, 0.4)]
    else:
        sel = vi[lab.model.voxel_fps_select(allx[vi], K, voxel_ratio=0.4)]
    m = torch.zeros(sc["V"] * NTOK, dtype=torch.bool, device=lab.dev)
    m[sel] = True
    return m.view(sc["V"], NTOK)


def qf_perspectives(sp, w, pv):
    """Question-free perspectives 5-7 of the 8-idea study (docs/emq_math.md §9.14); returns (w, space).
      obj=1  segment-equalized prior: unsupervised 3D-appearance segments, segment mass = sqrt(area)
      ego=1  direction-equalized prior: 16 azimuth sectors around the area centroid, sector mass = sqrt(area)
      gsp=1  e-means on the embedding whose appearance block is graph-Tikhonov low-passed on the 3D kNN graph"""
    if "obj" in pv:
        if "obj_seg" not in sp:
            sp["obj_seg"] = em.appearance_segments(sp["p"].float(), sp["A"], sp["voxel"])
        w = em.group_sqrt_mass_weights(w, sp["obj_seg"])
    if "ego" in pv:
        if "ego_sec" not in sp:
            sp["ego_sec"] = em.azimuth_sectors(sp["p"].float(), sp["wcov"])
        w = em.group_sqrt_mass_weights(w, sp["ego_sec"])
    if "gsp" in pv:
        if "gsp_space" not in sp:
            Ap, res, _, _, _ = em.graph_lowpass(sp["p"].float(), sp["A"])
            Ap = Ap - Ap.mean(0, keepdim=True)
            Ap = Ap / Ap.pow(2).sum(1).mean().clamp_min(1e-12).sqrt()        # unit total variance, as joint_embedding
            sp2 = {k_: v_ for k_, v_ in sp.items() if not str(k_).startswith(("gsp", "obj", "ego", "tilt_groups", "lq"))}
            sp2["Z"] = torch.cat([sp["Z"][:, :3].float(), Ap], 1)
            sp2["A"] = Ap
            sp2["gsp_res"] = res
            sp["gsp_space"] = sp2
        sp = sp["gsp_space"]
    return w, sp


def rp_schedule(K, K0=2012, K1=4724, s_max=4.0):
    """Seeding / objective exponent s(K) for rp=auto: 0 up to 23% (EMQ unchanged), then linear in K to s_max at 54%."""
    return max(0.0, s_max * (K - K0) / (K1 - K0))


def quantize(lab, sc, K, w, emit="medoid", prefer=None, seed=0, T=None, space=None, algo="emeans",
             revive_by="E", final_lloyd=1, anchor=0.0, seedpow=0.0, lq=None, bv_eta=0.0, ot=False,
             anchor_kind="vox", tilt=0.0, tilt_c=0.4, tilt_geo=False, bal=False, revive_impl="sync",
             anchor_idx=None, det=False):
    """Weighted e-means over the scene's valid tokens -> exactly K token positions.
    anchor=alpha > 0: anchored e-means. A coverage skeleton (one token per occupied voxel at the edge giving
    ~alpha*K occupied voxels; each the voxel's weighted 1-medoid in z) is kept and frozen as centroids, and e-means
    places the remaining K - |skeleton| centroids.
    seedpow=s > 0: D^s seeding (em.dpow_seed) and the r-power objective with r = max(2, s) (docs/emq_math.md §9.9);
    s = 0 is plain EMQ.
    lq (n,), bv_eta > 0: best-view emission, the penalized medoid argmin ||z_i - c||^2 - eta * s_k * lq_i with
    s_k the cluster's weighted mean squared radius (docs/emq_math.md §10.6).
    ot=True: OT e-means (balanced semi-discrete OT inside the e-means loop, docs/emq_math.md §9.10); not combined with
    seedpow or anchor.
    anchor_kind="idx" (with anchor > 0): the frozen anchors are the given local token indices anchor_idx (the
    SigLIP focus set, foc=beta); e-means places the remaining K - |anchor_idx| centroids.
    anchor_kind="fps" (with anchor=alpha): the frozen anchors are CoVeR's geometric selection (voxel skeleton + 3D
    farthest-point sampling, fps_nosync) of round(alpha*K) tokens over the same valid-token positions; e-means places
    the remaining K - alpha*K (docs/emq_math.md §9.11).
    tilt=tau > 0: region-tilted e-means; regions are the 3D voxels at the adaptive edge with ~tilt_c*K occupied voxels
    (docs/emq_math.md §9.12). tilt_geo=True: region distortion measured in 3D only.
    bal=True: auto-balanced two-view e-means (geometry / appearance blocks, objective sqrt(J_geo) + sqrt(J_app));
    medoids are taken in the learned scaled metric (docs/emq_math.md §9.13).

    det=True: deterministic e-means (weighted 3D farthest-point init, interleaved mini-batches, deterministic revival);
    the seed is then irrelevant.

    Returns (mask (V,729), feat (V,729,D) or None, labels, rep_local)."""
    DK = dict(init="fps", batch_order="interleave") if det else {}
    if det:
        revive_impl = "det"
    a = lab.args
    sp = sc if space is None else space
    Z = sp["Z"]
    if anchor > 0:
        assert algo == "emeans" and emit in ("medoid", "maxrel") and prefer is None
        if anchor_kind == "idx":
            skel = anchor_idx
            sp[f"anc_idx_{K}"] = (0.0, int(skel.numel()))
        elif anchor_kind == "fps":
            skel = fps_nosync(lab.model, sp["p"].float(), int(round(anchor * K)), voxel_ratio=0.4)
            sp[f"anc_{anchor}_{K}"] = (0.0, int(skel.numel()))
        else:
            edge, _ = em.adaptive_voxel_size(sp["p"], anchor * K)
            skel = em.voxel_skeleton(sp["p"], Z, w, edge)
            sp[f"anc_{anchor}_{K}"] = (float(edge), int(skel.numel()))
        if skel.numel() >= K:
            reps = skel[:K]
            labels = None
        else:
            C, labels, dist, _ = em.e_means(Z, K - skel.numel(), w=w, T=a.T if T is None else T,
                                            batches=sp["batches"], seed=seed, revive_by=revive_by,
                                            final_lloyd=final_lloyd, fixed=Z[skel], revive_impl=revive_impl, **DK)
            reps, _, d = em.cluster_representatives(Z, C, labels, C.shape[0])
            reps = em.exact_budget(reps, K, w * d)
        m = torch.zeros(sc["V"] * NTOK, dtype=torch.bool, device=lab.dev)
        m[sp["vidx"][reps]] = True
        return m.view(sc["V"], NTOK), None, labels, reps
    if algo == "lloyd":      # ablation: weighted Lloyd k-means, k-means++ seeding, 20 iterations
        C, labels, dist = em.lloyd(Z, int(min(K, int((w > 0).sum()))), w=w, iters=20, init="kmeans++", seed=seed)
    elif tilt > 0:
        gk = ("tilt_groups", float(tilt_c), int(K))
        if gk not in sp:
            edge, _ = em.adaptive_voxel_size(sp["p"], tilt_c * K)
            _, grp = torch.unique(torch.floor(sp["p"] / edge).long(), dim=0, return_inverse=True)
            sp[gk] = grp
        C, labels, dist, _ = em.e_means(Z, K, w=w, T=a.T if T is None else T, batches=sp["batches"], seed=seed,
                                        revive_by=revive_by, final_lloyd=final_lloyd, groups=sp[gk], tilt=float(tilt),
                                        tilt_geo=bool(tilt_geo), revive_impl=revive_impl)
    elif bal:
        C, labels, dist, st_ = em.e_means(Z, K, w=w, T=a.T if T is None else T, batches=sp["batches"], seed=seed,
                                          revive_by=revive_by, final_lloyd=final_lloyd, bal=True)
        rep_scale = st_.scale
    elif ot:
        assert seedpow <= 0
        C, labels, dist, _ = em.e_means(Z, K, w=w, T=a.T if T is None else T, batches=sp["batches"], seed=seed,
                                        revive_by=revive_by, final_lloyd=final_lloyd, ot=True)
    elif seedpow > 0:
        gen = torch.Generator(device=Z.device).manual_seed(int(seed))
        init_idx = em.dpow_seed(Z, K, w, float(seedpow), gen, rounds=16)
        C, labels, dist, _ = em.e_means(Z, K, w=w, T=a.T if T is None else T, batches=sp["batches"], seed=seed,
                                        revive_by=revive_by, final_lloyd=final_lloyd, init_idx=init_idx,
                                        rpow=max(2.0, float(seedpow)))
    elif revive_impl in ("graph", "graph_lazy", "fast_eager"):
        # bit-identical low-latency e-means (em.e_means_fast): same as revive_impl="nosync" on this path
        assert sp["batches"] is None, "e_means_fast implements the random mini-batch path"
        C, labels, dist, _ = em.e_means_fast(Z, K, w=w, T=a.T if T is None else T, seed=seed, revive_by=revive_by,
                                             final_lloyd=final_lloyd, graph=revive_impl != "fast_eager",
                                             lazy=revive_impl == "graph_lazy")
    else:
        C, labels, dist, _ = em.e_means(Z, K, w=w, T=a.T if T is None else T, batches=sp["batches"], seed=seed,
                                        revive_by=revive_by, final_lloyd=final_lloyd, revive_impl=revive_impl, **DK)
    k = C.shape[0]
    if bal:                                   # medoids in the learned metric sum_b lambda_b ||.||_b^2
        Z, C = Z * rep_scale, C * rep_scale
    bonus = None
    if lq is not None and bv_eta > 0:
        d_ = ((Z - C[labels]) ** 2).sum(1)
        W_ = torch.zeros(k, device=Z.device).index_add_(0, labels, w.float())
        s_ = torch.zeros(k, device=Z.device).index_add_(0, labels, w.float() * d_) / W_.clamp_min(1e-20)
        bonus = bv_eta * s_[labels] * lq
    reps, nonempty, d = em.cluster_representatives(Z, C, labels, k, prefer=prefer, bonus=bonus)
    reps = em.exact_budget(reps, K, w * d)
    gl = sp["vidx"][reps]
    m = torch.zeros(sc["V"] * NTOK, dtype=torch.bool, device=lab.dev)
    m[gl] = True
    feat = None
    if emit == "mean":
        # each rep carries the mean projector feature of its cluster (extras stay themselves)
        P = sc["proj"].reshape(-1, sc["proj"].shape[-1])
        Pv = P[sp["vidx"]].float()
        n = torch.zeros(k, device=lab.dev).index_add_(0, labels, torch.ones_like(labels, dtype=torch.float))
        s = torch.zeros(k, Pv.shape[1], device=lab.dev).index_add_(0, labels, Pv)
        mean = s / n.clamp_min(1)[:, None]
        is_center = torch.zeros(reps.numel(), dtype=torch.bool, device=lab.dev)
        lab_of_rep = labels[reps]
        # a cluster's own representative (first occurrence) takes the mean
        first = torch.full((k,), -1, dtype=torch.long, device=lab.dev)
        order = torch.arange(reps.numel(), device=lab.dev)
        first.scatter_reduce_(0, lab_of_rep, order, reduce="amin", include_self=False)
        is_center[first[first >= 0]] = True
        newP = P.clone()
        newP[gl[is_center]] = mean[lab_of_rep[is_center]].to(P.dtype)
        feat = newP.view_as(sc["proj"])
    return m.view(sc["V"], NTOK), feat, labels, reps


def build_pool(lab, sc, P, kind="em", fill=None, pe=None, lam=None):
    """Question-agnostic scene codebook of P tokens.

    kind="em": coverage-prior e-means (medoid or mean emission).
    kind="p5x": the repo's p5x components (within-view boundary-aware merge +
    3D voxel dedup, mean projector features), i.e. the p5s pool."""
    a = lab.args
    if kind == "full":
        # every original token (qsel's probe context): the probe sees the whole scene
        V = sc["V"]
        mask = torch.ones(V, NTOK, dtype=torch.bool, device=lab.dev)
        gl = torch.arange(V * NTOK, device=lab.dev)
        return dict(mask=mask, feat=None, labels=None, reps=None, gl=gl, P=int(gl.numel()), kind="full")
    if kind == "p5x":
        from llava.model.content_prune import compress_views, patch_median_depth
        B = sc["V"]
        D = torch.stack([d.float() for d in sc["depths"]], 0)
        crop = D[:, : GRID * PATCH, : GRID * PATCH]
        valid = (crop > 0).reshape(B, GRID, PATCH, GRID, PATCH).any(2).any(3).reshape(B, NTOK)
        xyz = torch.nan_to_num(sc["xyz_cover"].reshape(B, NTOK, 3), nan=0.0)
        mask, proj_out, info = compress_views(
            sc["vt"], sc["proj"], valid, "p5x", P, depth=patch_median_depth(crop, PATCH),
            boundary_lambda=1.0, quota_weights=None, xyz=xyz, dedup_alpha=2.0,
            tau_f=0.05, tau_d=0.0, eps_xyz=0.10, tau_overlap=0.70, tau_sem=0.80)
        gl = torch.where(mask.reshape(-1))[0]
        return dict(mask=mask, feat=proj_out, labels=None, reps=None, gl=gl, P=P)
    sp = lab.space(sc, a.fill_depth if fill is None else fill, a.lam if lam is None else lam, a.voxel)
    mask, feat, labels, reps = quantize(lab, sc, P, sp["wcov"], emit=pe or a.pool_emit, space=sp)
    gl = sp["vidx"][reps]
    return dict(mask=mask, feat=feat, labels=labels, reps=reps, gl=gl, P=P, space=sp)


def interp_3d(src_xyz, src_val, dst_xyz, sigma=0.25, knn=8, chunk=4096):
    """Nadaraya-Watson: value at each dst point from its knn nearest src points (Gaussian in 3D)."""
    out = torch.empty(dst_xyz.shape[0], device=dst_xyz.device)
    kk = min(knn, src_xyz.shape[0])
    for s in range(0, dst_xyz.shape[0], chunk):
        d2 = torch.cdist(dst_xyz[s:s + chunk].float(), src_xyz.float()).pow(2)
        v, i = d2.topk(kk, largest=False, dim=1)
        g = torch.exp(-v / (2 * sigma * sigma)) + 1e-12
        out[s:s + chunk] = (g * src_val[i]).sum(1) / g.sum(1)
    return out


def rel_from_pool(sc, pool, score_pool):
    """score_pool: (P,) attention on pool tokens in pool['gl'] order -> per valid token relevance."""
    k = int(pool["labels"].max()) + 1
    clus = torch.zeros(k, device=score_pool.device)
    lab_of_rep = pool["labels"][pool["reps"]]
    clus.scatter_reduce_(0, lab_of_rep, score_pool, reduce="amax", include_self=False)
    return clus[pool["labels"]]


# ----------------------------------------------------------------------------
# main loop
# ----------------------------------------------------------------------------
def vparse(v):
    """'wem:g=2:f=0.05' -> ('wem', {'g': '2', 'f': '0.05'})"""
    name, *kv = v.split(":")
    return name, dict(x.split("=", 1) for x in kv)


def em_ok(ans, gts):
    a = ans.lower()
    return any(a == g.lower() for g in gts)


def main():
    a = parse()
    if a.dataset == "scanqa":
        json_path = a.json_path or "data/ScanQA/ScanQA_v1.0_val.json"
        frames_root = a.frames_root or "data/scannetv2/ScanQA_uniform12"
    elif a.dataset == "openeqa":
        json_path = a.json_path or "third_party/open-eqa/data/open-eqa-v0.json"
        frames_root = a.frames_root or "data/openeqa/uniform12"      # scripts/openeqa_prepare.py
    else:
        json_path = a.json_path or "data/SQA/SQA_val.json"
        frames_root = a.frames_root or "data/scannetv2/SQA_uniform12"
    anns = json.load(open(json_path))
    if a.dataset == "openeqa":
        # OpenEQA EM-EQA: one free-form reference (plus optional extras), scored later by LLM-Match;
        # the scene is the episode folder (e.g. 002-scannet-scene0709_00)
        for x in anns:
            x["scene_id"] = x["episode_history"].split("/")[-1]
            x["answers"] = [x["answer"]] + list(x.get("extra_answers") or [])
    # group by scene in order of first appearance (identity for ScanQA, which is grouped)
    first = {}
    for i, x in enumerate(anns):
        first.setdefault(x["scene_id"], i)
    anns = sorted(anns, key=lambda x: first[x["scene_id"]])
    anns = anns[a.start:]
    anns = anns[:: a.stride]
    if a.limit:
        anns = anns[: a.limit]
    budgets = [int(x) for x in a.budgets.split(",")]
    variants = [v for v in a.variants.split(",") if v]
    layers = [int(x) for x in a.layer.split(",")]

    # scenes whose frames are not (fully) on disk yet are skipped; a later run picks them up
    def scene_ready(sid):
        d = os.path.join(frames_root, sid) if not a.n_frames else \
            os.path.join(ROOT, "data/scannetv2/frames_square", sid)
        try:
            files = {k: os.listdir(os.path.join(d, k)) for k in ("color", "depth", "pose")}
        except FileNotFoundError:
            return False
        n = [len(v) for v in files.values()]
        if not (n[0] > 0 and n[0] == n[1] == n[2]):
            return False
        newest = max(os.path.getmtime(os.path.join(d, k, f)) for k, v in files.items() for f in v)
        return time.time() - newest > a.settle_s

    ready = {}
    for x in anns:
        if x["scene_id"] not in ready:
            ready[x["scene_id"]] = scene_ready(x["scene_id"])
    pending = sum(1 for x in anns if not ready[x["scene_id"]])
    anns = [x for x in anns if ready[x["scene_id"]]]
    if pending:
        print(f"frames not ready: skipping {pending} questions in "
              f"{sum(not v for v in ready.values())} scenes", flush=True)

    # entries already computed in earlier result files
    prior = {}
    for pth in [x for x in a.skip_from.split(",") if x]:
        for line in open(pth):
            r = json.loads(line)
            prior.setdefault(r["question_id"], set()).update(r["res"])
    want = {f"{v}@{K}" for v in variants for K in budgets}

    out = a.out or f"results/emq/{a.tag}_{a.dataset}.jsonl"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set()
    if os.path.exists(out):
        for line in open(out):
            r = json.loads(line)
            done.add(r["question_id"])
    n_prior = sum(1 for x in anns if x["question_id"] not in done and want <= prior.get(x["question_id"], set()))
    print(f"already in --skip_from: {n_prior} questions; already in {out}: "
          f"{sum(1 for x in anns if x['question_id'] in done)} questions", flush=True)
    fo = open(out, "a")
    print(f"{len(anns)} questions, budgets {budgets}, variants {variants}, out {out}", flush=True)
    print(f"args {vars(a)}", flush=True)

    lab = Lab(a)
    for v in variants:
        # [DIEM] build (or load) the decoder-induced metric before the loop, outside every timed region
        if "diem" in vparse(v)[1]:
            met = lab.diem_metric(int(vparse(v)[1]["diem"]))
            print(f"[DIEM] rank {met['rank']}: {'loaded' if met.get('loaded') else 'built'} "
                  f"(build {met['t_build']:.2f} s, peak {met['peak_gb']:.2f} GB, energy {met['energy']:.4f}, "
                  f"lambda_r+1 {met['lam_r1']:.3e}, vocab rows {met['vocab_rows']})", flush=True)
    stats = {}
    cur_scene, sc, pools, caches = None, None, {}, {}
    t_start = time.time()
    for qi, ann in enumerate(anns):
        qid = ann["question_id"]
        if qid in done:
            continue
        have = prior.get(qid, set())
        if want <= have:
            continue
        sid = ann["scene_id"]
        bare = ann["question"].strip()
        sit = (ann.get("situation") or "").strip()
        # eval_sqa.py (the official SQA3D path) concatenates without a space
        question = (sit + a.sit_join + bare) if sit else bare
        gts = ann["answers"] if isinstance(ann["answers"], list) else [ann["answers"]]
        rec = {"question_id": qid, "scene_id": sid, "question": question, "gts": gts, "res": {}}
        if sid != cur_scene:
            sc = lab.load_scene(os.path.join(frames_root, sid))
            cur_scene, pools, caches = sid, {}, {}
            rec["scene_t_vis"] = sc["t_vis"]
        t0, t1 = lab.prompt_parts(question, sc["V"])
        for K in budgets:
            P = max(a.pool_min, int(round(a.pool_mult * K)))
            probe_memo = {}

            def get_score(Ls, q, pk):
                """Attention on the pool tokens (in pool['gl'] order) for one probe setting.
                pk = (kind, fill, pool_emit, lam, P) selects the scene codebook."""
                kind, fill_, pe_, lam_, P_ = pk
                if pk not in pools:
                    torch.cuda.synchronize()
                    tt = time.perf_counter()
                    pools[pk] = build_pool(lab, sc, P_, kind=kind, fill=fill_, pe=pe_, lam=lam_)
                    vis_, gidx_ = lab.visual_blocks(sc, pools[pk]["mask"], pools[pk]["feat"])
                    pre = torch.cat([t0, vis_], 0)
                    caches[pk] = (lab.prefill(pre), pre.shape[0], gidx_, t0.shape[0])
                    torch.cuda.synchronize()
                    rec[f"scene_t_pool_{kind}_{P_}"] = time.perf_counter() - tt
                if (Ls, q, pk) not in probe_memo:
                    cache, s, gidx_, off = caches[pk]
                    torch.cuda.synchronize()
                    tt = time.perf_counter()
                    att = lab.probe(cache, s, t1, list(Ls), q)
                    vis_att = att[off:]
                    keep = gidx_ >= 0
                    sc_g = torch.zeros(sc["V"] * NTOK, device=lab.dev)
                    sc_g[gidx_[keep]] = vis_att[keep]
                    torch.cuda.synchronize()
                    probe_memo[(Ls, q, pk)] = (sc_g[pools[pk]["gl"]], time.perf_counter() - tt)
                return probe_memo[(Ls, q, pk)]

            for v in variants:
                if f"{v}@{K}" in have:
                    continue
                name, pv = vparse(v)
                if a.diag:
                    torch.cuda.reset_peak_memory_stats()
                t_diem = None
                t_focus = None
                Ls = tuple(int(x) for x in pv.get("L", "-".join(map(str, layers))).split("-"))
                qq = pv.get("q", a.query)
                gamma = float(pv.get("g", a.gamma))
                floor = float(pv.get("f", a.floor))
                eta = float(pv.get("e", a.eta))
                sigma = float(pv.get("s", a.sigma))
                emit = pv.get("emit", a.emit)
                t_probe = 0.0
                score_pool = None
                pmult = float(pv.get("pm", a.pool_mult))
                pk = (pv.get("pool", "em"), int(pv.get("fill", a.fill_depth)), pv.get("pe", a.pool_emit),
                      float(pv.get("lam", a.lam)), max(a.pool_min, int(round(pmult * K))))
                if pk[0] == "full":
                    pk = ("full", 0, "medoid", 0.0, 0)
                if name not in ("cover", "emq0", "pool", "rand", "cover_np", "all") and "pd" not in pv \
                        and pv.get("rel", "llm") == "llm":
                    score_pool, t_probe = get_score(Ls, qq, pk)
                torch.cuda.synchronize()
                tt = time.perf_counter()
                feat = None
                if name == "all":
                    mask = torch.ones(sc["V"], NTOK, dtype=torch.bool, device=lab.dev)
                elif name == "cover":
                    # CoVeR's selection depends only on the scene and K: compute it once per scene
                    cc = sc.setdefault("cover_cache", {})
                    if K not in cc:
                        cc[K] = cover_mask(lab, sc, K)
                    mask = cc[K]
                elif name == "emq0":
                    sp = lab.space(sc, int(pv.get("fill", a.fill_depth)), float(pv.get("lam", a.lam)),
                                   float(pv.get("vox", a.voxel)))
                    mask, feat, _, _ = quantize(lab, sc, K, sp["wcov"], emit=emit, space=sp,
                                                seed=int(pv.get("seed", 0)))
                elif name == "rand":
                    # control: K uniformly random valid (non-padding) tokens
                    sp = lab.space(sc, int(pv.get("fill", a.fill_depth)), a.lam, a.voxel)
                    gen = torch.Generator(device=lab.dev).manual_seed(int(pv.get("seed", 0)))
                    pick = torch.randperm(sp["vidx"].numel(), generator=gen, device=lab.dev)[:K]
                    m = torch.zeros(sc["V"] * NTOK, dtype=torch.bool, device=lab.dev)
                    m[sp["vidx"][pick]] = True
                    mask = m.view(sc["V"], NTOK)
                elif name == "cover_np":
                    # control: CoVeR's voxel+FPS on our cleaned points (no padding, valid-pixel depth)
                    sp = lab.space(sc, int(pv.get("fill", a.fill_depth)), a.lam, a.voxel)
                    vi = sp["vidx"]
                    px = sp["xyz"].reshape(-1, 3)[vi]
                    sel = vi if vi.numel() <= K else vi[lab.model.voxel_fps_select(px, K, voxel_ratio=0.4)]
                    m = torch.zeros(sc["V"] * NTOK, dtype=torch.bool, device=lab.dev)
                    m[sel] = True
                    mask = m.view(sc["V"], NTOK)
                elif name == "pool":
                    pl = build_pool(lab, sc, K)
                    mask, feat = pl["mask"], pl["feat"]
                elif name == "top":
                    pl = pools[pk]
                    s_ = score_pool
                    if eta > 0:
                        s_ = em.diffuse_3d(s_, sc["xyz"].reshape(-1, 3)[pl["gl"]], sigma, eta)
                    if pl.get("kind") == "full":
                        s_ = s_.masked_fill(sc["is_pad"].reshape(-1), -float("inf"))  # as qsel
                    pick = s_.topk(min(K, s_.numel())).indices
                    m = torch.zeros(sc["V"] * NTOK, dtype=torch.bool, device=lab.dev)
                    m[pl["gl"][pick]] = True
                    mask, feat = m.view(sc["V"], NTOK), pl["feat"]
                elif name == "wem":
                    pl = pools.get(pk, {})
                    if pv.get("rel", "llm") in ("none", "sgL", "sgO", "sgC", "l0"):
                        # relevance without running the language model: none, or SigLIP text-patch similarity
                        # foc=beta: round(beta*K) tokens are reserved for the SigLIP focus set (below); the dynamic
                        # voxel of the coverage prior then targets the K - n_focus tokens that e-means places
                        n_focus = int(round(float(pv["foc"]) * K)) if "foc" in pv else 0
                        sp = lab.space(sc, int(pv.get("fill", a.fill_depth)), float(pv.get("lam", a.lam)),
                                       float(pv.get("vox", a.voxel)), geo=int(pv.get("geo", 1)),
                                       avox=float(pv.get("avox", 0)), K=K - n_focus)
                        if "diem" in pv:
                            # [DIEM] replace the appearance block by the decoder-induced feature (rel=none: DIEM,
                            # question-free; rel=l0: DIEM-Q, layer-0 question relevance from parameters only)
                            assert pv["rel"] in ("none", "l0") and int(pv.get("geo", 1)) == 1, "DIEM: rel none|l0, geo=1"
                            torch.cuda.synchronize()
                            td = time.perf_counter()
                            sp = lab.diem_space(sc, sp, int(pv["diem"]), float(pv.get("lam", a.lam)))
                            torch.cuda.synchronize()
                            t_diem = time.perf_counter() - td
                        torch.cuda.synchronize()
                        tq = time.perf_counter()
                        if pv["rel"] == "none":
                            r = torch.ones(sp["vidx"].numel(), device=lab.dev)
                        elif pv["rel"] == "l0":
                            # [DIEM-Q] layer-0 content attention of the question tokens, from parameters only
                            r = lab.l0_relevance(sc, sp, question, int(pv.get("diem", 128)))
                        else:
                            sg = lab.siglip()
                            dkey = "sg_dense_" + pv["rel"]
                            if dkey not in sc:      # question-independent patch embeddings of this scene
                                d_ = (sg.dense_from_llava(sc["vt"]) if pv["rel"] == "sgL" else
                                      sg.dense_from_llava_clear(sc["vt"]) if pv["rel"] == "sgC" else
                                      sg.dense_from_pixels(sc["images"]))
                                sc[dkey] = d_.reshape(-1, d_.shape[-1])
                            sgq = pv.get("sgq", "full")
                            sg_tv = None
                            if sgq == "q":            # question sentence only (SQA3D: drop the situation)
                                tv = [sg.text(bare)]
                            elif sgq == "split" and sit:   # situation and question embedded separately
                                tv = [sg.text(sit), sg.text(bare)]
                            else:
                                tv = [sg.text(question, sgq)]
                            r = sg.relevance_multi(sc[dkey][sp["vidx"]], tv, tau=float(pv.get("tau", 1.0)),
                                                   invert=pv.get("inv", "0") == "1")
                            sg_tv = tv
                        torch.cuda.synchronize()
                        t_probe = time.perf_counter() - tq
                    elif "pd" in pv:
                        # relevance without the scene prefill: one pass over [header; visual; question] up to
                        # layer pd only (pd=0: no transformer layer at all; layer-0 keys from the embeddings)
                        sp = lab.space(sc, int(pv.get("fill", a.fill_depth)), float(pv.get("lam", a.lam)),
                                       float(pv.get("vox", a.voxel)), geo=int(pv.get("geo", 1)))
                        torch.cuda.synchronize()
                        tq = time.perf_counter()
                        vis_f, gidx_f = lab.visual_blocks(sc, torch.ones(sc["V"], NTOK, dtype=torch.bool, device=lab.dev))
                        att = lab.probe_direct(torch.cat([t0, vis_f, t1], 0), t0.shape[0] + vis_f.shape[0],
                                               t1.shape[0], int(pv["pd"]), qq)
                        keep = gidx_f >= 0
                        sc_g = torch.zeros(sc["V"] * NTOK, device=lab.dev)
                        sc_g[gidx_f[keep]] = att[t0.shape[0]:][keep]
                        r = sc_g[sp["vidx"]]
                        torch.cuda.synchronize()
                        t_probe = time.perf_counter() - tq
                    elif pl.get("kind") == "full":
                        # per-token relevance straight from the full-scene probe
                        sp = lab.space(sc, int(pv.get("fill", a.fill_depth)), float(pv.get("lam", a.lam)),
                                       float(pv.get("vox", a.voxel)), geo=int(pv.get("geo", 1)))
                        r = score_pool.float()[sp["vidx"]]
                    elif pl["labels"] is None:
                        # p5x pool (no cluster labels): relevance field interpolated in 3D from the
                        # pool anchors (filled geometry, so every anchor has a position)
                        sp = lab.space(sc, int(pv.get("fill", a.fill_depth)), float(pv.get("lam", a.lam)), a.voxel)
                        anchors = sc["geo"][1][0].reshape(-1, 3)[pl["gl"]]
                        r = interp_3d(anchors, score_pool.float(), sp["p"], sigma=float(pv.get("is", 0.25)), knn=8)
                    else:
                        sp = pl["space"]
                        r = rel_from_pool(sc, pl, score_pool)
                    if eta > 0:
                        r = em.diffuse_3d(r, sp["p"], sigma, eta)
                    r = r / r.mean().clamp_min(1e-12)
                    w = sp["wcov"] * (floor + r).pow(gamma)
                    if "app" in pv and sp.get("A") is not None:
                        # appearance mass equalization: weight by the token's mean distance to its k nearest
                        # neighbours in the appearance block (rare appearances up, repeated textures down)
                        akey = "app_dk_" + str(pv.get("appk", 16))
                        if akey not in sp:
                            sp[akey] = knn_mean_dist(sp["A"], int(pv.get("appk", 16)))
                        w = w * (sp[akey] / sp[akey].mean().clamp_min(1e-12)).pow(float(pv["app"]))
                    if "cov" in pv:
                        # strength of the 3D coverage prior: w_cov^alpha instead of w_cov (alpha=1 is Lemma 1)
                        w = w * sp["wcov"].clamp_min(1e-12).pow(float(pv["cov"]) - 1.0)
                    if "sal" in pv:
                        # question-independent SigLIP saliency (pooling-probe attention), w_i *= (s_i / mean s)^beta
                        if "sg_sal" not in sc:
                            sc["sg_sal"] = lab.siglip().saliency_from_llava(sc["vt"]).reshape(-1)
                        s_ = sc["sg_sal"][sp["vidx"]]
                        w = w * (s_ / s_.mean().clamp_min(1e-12)).clamp_min(1e-6).pow(float(pv["sal"]))
                    if "vrel" in pv:
                        # view-level SigLIP relevance: each view's pooled SigLIP embedding vs the question text,
                        # standardized over the V views; w_i *= exp(beta * z_view(i))
                        sg = lab.siglip()
                        if "sg_views" not in sc:
                            sc["sg_views"] = sg.views_from_llava(sc["vt"])
                        tv_ = sg_tv if pv.get("rel") in ("sgL", "sgO", "sgC") and sg_tv else [sg.text(question)]
                        zv = torch.stack([(c - c.mean()) / c.std().clamp_min(1e-6)
                                          for c in [sc["sg_views"] @ t for t in tv_]]).mean(0)
                        w = w * torch.exp(float(pv["vrel"]) * zv[sp["vidx"] // NTOK])
                    w, sp = qf_perspectives(sp, w, pv)
                    if pv.get("w") == "none":          # ablation: unweighted clustering (no prior, no relevance)
                        w = torch.ones_like(w)
                    prefer = r if emit == "maxrel" else None
                    # rp: D^s seeding + r-power objective (rp=auto: s = rp_schedule(K), 0 up to 23%)
                    seedpow = 0.0 if "rp" not in pv else (rp_schedule(K) if pv["rp"] == "auto" else float(pv["rp"]))
                    lq_, bv_eta = None, 0.0
                    if "bv" in pv:                      # best-view emission, eta = bv / Delta
                        lq_, Dq_ = lab.log_quality(sc, sp, int(pv.get("fill", a.fill_depth)))
                        bv_eta = float(pv["bv"]) / Dq_
                    # [DIEM] question-free DIEM depends only on the scene and K (deterministic, seed fixed): select once
                    # per scene and reuse, exactly as CoVeR's selection is cached (cover_cache). Other variants unchanged.
                    qf_key = (v, K) if ("diem" in pv and pv.get("rel") == "none" and "foc" not in pv) else None
                    focus_idx = None
                    if "foc" in pv and n_focus > 0:
                        # [FOCUS] SigLIP focus set (LLM-free): the n_focus valid tokens whose SigLIP patch embedding
                        # is most similar to the question text; frozen as e-means centroids (anchor_kind="idx"),
                        # so the coverage e-means places the other K - n_focus tokens away from them.
                        # fsrc: llava (LLaVA tower output + SigLIP last layer/head, no extra vision pass) | clear |
                        # pixels; ftxt: full (situation + question) | question | content (content words)
                        torch.cuda.synchronize()
                        tf_ = time.perf_counter()
                        fsrc = pv.get("fsrc", "llava")
                        if fsrc == "map":
                            # [MAP-3D] distilled LLM-attention predictor (llava/model/map_predictor.py): scores from the
                            # LLM's input embeddings only (projected visual tokens; the prompt suffix the LLM reads),
                            # no LLM layer runs. Visual keys are question-independent (cached per scene here; the
                            # timing benchmark recomputes them).
                            mp = lab.map_predictor(pv.get("fmodel", "results/map/predictor.pt"))
                            if "map_keys" not in sc:
                                with torch.autocast("cuda", dtype=torch.bfloat16):
                                    sc["map_keys"] = mp.visual(sc["proj"])
                            _, t1m = lab.prompt_parts(question, sc["V"])
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                frel = mp.predict(sc["map_keys"], mp.queries(t1m)).float()[sp["vidx"]]
                        else:
                            sg = lab.siglip()
                            dkey = "sg_focus_" + fsrc
                            if dkey not in sc:      # question-independent scene features (the timing benchmark recomputes)
                                d_ = (sg.dense_from_llava(sc["vt"]) if fsrc == "llava" else
                                      sg.dense_from_llava_clear(sc["vt"]) if fsrc == "clear" else sg.dense_from_pixels(sc["images"]))
                                sc[dkey] = d_.reshape(-1, d_.shape[-1])
                            ftxt = pv.get("ftxt", "full")
                            tvec = (sg.text(question) if ftxt == "full" else sg.text(bare) if ftxt == "question"
                                    else sg.text(bare, "content"))
                            frel = sc[dkey][sp["vidx"]] @ tvec
                        if "fdd" in pv:
                            # cross-view de-duplication: at most one focus candidate per 3D cell of edge fdd (m), the
                            # most relevant token of the cell (ties: lowest index); then the top n_focus candidates
                            _, cinv = torch.unique(em._voxel_key(sp["p"], float(pv["fdd"])), return_inverse=True)
                            best = torch.full((int(cinv.max()) + 1,), -float("inf"), device=frel.device)
                            best.scatter_reduce_(0, cinv, frel, reduce="amax", include_self=True)
                            ids = torch.arange(frel.numel(), device=frel.device)
                            first = torch.full_like(best, frel.numel(), dtype=torch.long)
                            first.scatter_reduce_(0, cinv, torch.where(frel == best[cinv], ids, torch.full_like(ids, frel.numel())),
                                                  reduce="amin", include_self=True)
                            cand = first[first < frel.numel()]
                            focus_idx = cand[frel[cand].topk(min(n_focus, cand.numel())).indices]
                        else:
                            focus_idx = frel.topk(min(n_focus, frel.numel())).indices
                        torch.cuda.synchronize()
                        t_focus = time.perf_counter() - tf_
                    if qf_key is not None and qf_key in sc.setdefault("qf_sel_cache", {}):
                        mask, feat = sc["qf_sel_cache"][qf_key]
                    elif "hier" in pv:
                        # [HIER] hierarchical e-means with budget water-filling (llava/model/emeans_hier.py,
                        # docs/hier_math.md): R = round(hier*K) compact 3D regions (hreg=em) or the prior's voxels
                        # (hreg=vox), exact allocation k_g >= 1 by the high-resolution distortion model (exponent hd),
                        # batched within-region weighted k-medoids (ht2 Lloyd steps); exactly K tokens; seeded
                        # (seed=s, the main method's convention) unless hdet=1
                        from llava.model import emeans_hier as eh
                        reps_h = eh.hier_select(sp["Z"], w, K, rho=float(pv["hier"]), d=float(pv.get("hd", 2)),
                                                hreg=pv.get("hreg", "em"), P=sp["p"], edge=sp["voxel"],
                                                T2=int(pv.get("ht2", 5)),
                                                seed=None if pv.get("hdet") == "1" else int(pv.get("seed", 0)))
                        m_h = torch.zeros(sc["V"] * NTOK, dtype=torch.bool, device=lab.dev)
                        m_h[sp["vidx"][reps_h]] = True
                        mask, feat = m_h.view(sc["V"], NTOK), None
                        if qf_key is not None:
                            sc["qf_sel_cache"][qf_key] = (mask, feat)
                    else:
                        mask, feat, _, _ = quantize(lab, sc, K, w, emit="mean" if emit == "mean" else "medoid",
                                                    prefer=prefer, space=sp, algo=pv.get("algo", "emeans"),
                                                    revive_by=pv.get("rev", "E"), final_lloyd=int(pv.get("fl", 1)),
                                                    seed=int(pv.get("seed", 0)),
                                                    anchor=(1.0 if focus_idx is not None else
                                                            float(pv["afps"]) if "afps" in pv else float(pv.get("anc", 0))),
                                                    anchor_kind=("idx" if focus_idx is not None else
                                                                 "fps" if "afps" in pv else "vox"),
                                                    anchor_idx=focus_idx, det=pv.get("det", "0") == "1",
                                                    seedpow=seedpow, lq=lq_, bv_eta=bv_eta, ot=pv.get("ot", "0") == "1",
                                                    tilt=float(pv.get("tilt", 0)), tilt_geo=pv.get("tg", "0") == "1",
                                                    bal=pv.get("bal", "0") == "1",
                                                    revive_impl="nosync" if pv.get("rv") == "ns" else "sync")
                        if qf_key is not None:
                            sc["qf_sel_cache"][qf_key] = (mask, feat)
                elif name == "mix":
                    # alpha*K by question relevance (full-scene probe), the rest by coverage e-means
                    # over the tokens not yet chosen (weights: coverage prior x (floor + r)^gamma)
                    pl = pools[pk]
                    assert pl.get("kind") == "full", "mix needs pool=full"
                    sp = lab.space(sc, int(pv.get("fill", a.fill_depth)), float(pv.get("lam", a.lam)), a.voxel)
                    alpha = float(pv.get("a", 0.5))
                    r = score_pool.float()[sp["vidx"]]
                    r = r / r.mean().clamp_min(1e-12)
                    k1 = int(round(alpha * K))
                    first = r.topk(k1).indices
                    rest = torch.ones(r.numel(), dtype=torch.bool, device=lab.dev)
                    rest[first] = False
                    ridx = torch.where(rest)[0]
                    sub = dict(Z=sp["Z"][ridx], vidx=sp["vidx"][ridx], batches=None)
                    w2 = sp["wcov"][ridx] * (floor + r[ridx]).pow(gamma)
                    m2, _, _, _ = quantize(lab, sc, K - k1, w2, emit="medoid", space=sub)
                    m = m2.reshape(-1).clone()
                    m[sp["vidx"][first]] = True
                    mask = m.view(sc["V"], NTOK)
                else:
                    raise ValueError(v)
                torch.cuda.synchronize()
                t_sel = time.perf_counter() - tt
                if pv.get("kv", "0") == "1":
                    # scene-amortized regime: the question attends only to the kept tokens' KV,
                    # computed once per scene with the whole scene in context
                    fk = ("full", 0, "medoid", 0.0, 0)
                    if fk not in caches:
                        get_score(Ls, qq, fk)
                    cache_f, s_f, gidx_f, off_f = caches[fk]
                    flat = mask.reshape(-1)
                    keep_vis = (gidx_f < 0) | flat[gidx_f.clamp(min=0)]
                    keep_pos = torch.cat([torch.arange(off_f, device=lab.dev),
                                          off_f + torch.where(keep_vis)[0]])
                    ans, t_gen, n_out = lab.answer_kv(cache_f, s_f, keep_pos, t1)
                elif name == "all" or pv.get("fresh", "0") == "1":
                    vis, _ = lab.visual_blocks(sc, mask, feat)
                    ans, t_gen, n_out = lab.answer_fresh(t0, vis, t1)
                elif a.hf_generate:
                    vis, _ = lab.visual_blocks(sc, mask, feat)
                    ans, t_gen, n_out = lab.answer(t0, vis, t1)
                else:
                    # same greedy decoding as HF generate (verified identical answers), without
                    # materializing (L x vocab) fp32 logits for the whole prompt
                    vis, _ = lab.visual_blocks(sc, mask, feat)
                    if pv.get("pos") == "orig":     # kept tokens keep their all-token RoPE positions
                        ans, t_gen, n_out = lab.answer_fresh(t0, vis, t1, slots=lab.orig_slots(sc, mask), V=sc["V"])
                    else:
                        ans, t_gen, n_out = lab.answer_fresh(t0, vis, t1)
                ok = em_ok(ans, gts)
                key = f"{v}@{K}"
                rec["res"][key] = {"answer": ans, "ok": ok, "kept": int(mask.sum()),
                                   "t_sel": round(t_sel * 1000, 2), "t_gen": round(t_gen * 1000, 1),
                                   "t_probe": round(t_probe * 1000, 2)}
                if name == "wem" and "avox" in pv:
                    rec["res"][key]["vox"] = round(sp["voxel"], 4)
                if name == "wem" and "rp" in pv:
                    rec["res"][key]["rp_s"] = round(rp_schedule(K) if pv["rp"] == "auto" else float(pv["rp"]), 3)
                if name == "wem" and ("anc" in pv or "afps" in pv):
                    e_, m_ = sp[f"anc_{float(pv.get('afps', pv.get('anc')))}_{K}"]
                    rec["res"][key]["anc_edge"], rec["res"][key]["anc_m"] = round(e_, 4), m_
                if a.save_sets:
                    rec["res"][key]["set"] = torch.where(mask.reshape(-1))[0].tolist()
                if t_focus is not None:
                    rec["res"][key]["t_focus"] = round(t_focus * 1000, 2)
                if t_diem is not None:
                    rec["res"][key]["t_diem"] = round(t_diem * 1000, 2)
                if a.diag:
                    import hashlib
                    rec["res"][key]["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
                    rec["res"][key]["sel_hash"] = hashlib.sha1(
                        torch.where(mask.reshape(-1))[0].cpu().numpy().astype("int64").tobytes()).hexdigest()[:16]
                st = stats.setdefault(key, [0, 0])
                st[0] += int(ok)
                st[1] += 1
        fo.write(json.dumps(rec) + "\n")
        fo.flush()
        if (qi + 1) % 25 == 0 or qi == len(anns) - 1:
            el = time.time() - t_start
            msg = " ".join(f"{k}={s[0]/max(s[1],1):.4f}" for k, s in stats.items())
            print(f"[{qi+1}/{len(anns)} {el/60:.1f}m] {msg}", flush=True)
    fo.close()
    print(f"PENDING_MISSING={pending}", flush=True)


if __name__ == "__main__":
    main()
