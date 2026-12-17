"""
[EMQ] e-means quantization of the multi-view 3D token field.

Model-facing pieces shared by the official eval path (llava_arch / llava_qwen,
token_method="emq") and the research harness (scripts/emq_lab.py).

Pipeline for one scene (cached across the questions of that scene):
  1. back-project every patch with depth + pose (mean of valid-depth pixels);
     depth-hole content patches inherit the nearest valid 3D position; constant
     padding patches are dropped.
  2. joint geometry-appearance embedding z = [p/sigma_p, sqrt(lam)*PCA(f)/sigma_f].
  3. coverage prior w_cov = 1/(#tokens in the token's voxel).
  4. weighted e-means to K clusters; each cluster sends its medoid patch
     (an original projector feature) at its original (view, raster) slot.
Question-aware variant (wem): a scene codebook of P >= K tokens is prefilled
once per scene; the question tokens alone are run over that cached prefix to
layer L to read question->token attention; relevance (spread in 3D) multiplies
the coverage prior and step 4 is re-run with those weights.
"""
import math
from typing import Optional

import torch
import torch.nn.functional as F

from llava.model import emeans as em

GRID = 27
PATCH = 14
NTOK = GRID * GRID


def fill_holes(xyz, valid, content, iters=GRID):
    """Propagate 3D positions from valid patches into invalid content patches
    (4-neighbour mean, repeated). xyz (V,729,3), valid/content (V,729) bool."""
    V = xyz.shape[0]
    X = xyz.view(V, GRID, GRID, 3).permute(0, 3, 1, 2).clone()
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
    out_valid = ((ok[:, 0] > 0).view(V, NTOK) & content.view(V, NTOK)) | valid
    return X.permute(0, 2, 3, 1).reshape(V, NTOK, 3), out_valid


@torch.no_grad()
def patch_geometry(compute_projection, images, depths, poses, intrinsic, valid_frac=0.5, fill=True):
    """Per-patch 3D point (mean over valid-depth pixels), validity, padding mask.

    compute_projection(intrinsic, depth, cam2world) -> (H,W,3) world points
    (LlavaMetaForCausalLM.compute_projection)."""
    V = images.shape[0]
    dev = images.device
    Hc = GRID * PATCH
    xyz = torch.zeros(V, NTOK, 3, device=dev)
    frac = torch.zeros(V, NTOK, device=dev)
    for b in range(V):
        d = depths[b].to(dev).float()
        world = compute_projection(intrinsic, d, poses[b].to(dev))[:Hc, :Hc]
        ok = (d[:Hc, :Hc] > 0).float()
        cnt = ok.reshape(GRID, PATCH, GRID, PATCH).sum((1, 3))
        s = (world * ok[..., None]).reshape(GRID, PATCH, GRID, PATCH, 3).sum((1, 3))
        xyz[b] = (s / cnt.clamp_min(1)[..., None]).reshape(NTOK, 3)
        frac[b] = (cnt / (PATCH * PATCH)).reshape(NTOK)
    pix = images[:, :, :Hc, :Hc].float().reshape(V, images.shape[1], GRID, PATCH, GRID, PATCH)
    is_pad = (pix.amax(dim=(1, 3, 5)) - pix.amin(dim=(1, 3, 5)) < 1e-6).reshape(V, NTOK)
    valid = (frac >= valid_frac) & ~is_pad & torch.isfinite(xyz).all(-1)
    if fill:
        xyz, valid = fill_holes(xyz, valid, ~is_pad)
    return xyz, valid, is_pad


@torch.no_grad()
def scene_space(vt, xyz, valid, lam=1.0, rank=64, voxel=0.10):
    """Joint embedding and coverage prior over the valid tokens of one scene."""
    vidx = torch.where(valid.reshape(-1))[0]
    f = vt.reshape(-1, vt.shape[-1])[vidx]
    p = xyz.reshape(-1, 3)[vidx]
    Z, basis = em.joint_embedding(f, p, lam=lam, rank=rank)
    wcov = em.voxel_density_weights(p, voxel)
    return dict(vidx=vidx, Z=Z, wcov=wcov, p=p, basis=basis)


@torch.no_grad()
def quantize(space, K, w, T=10, seed=0, prefer=None, batches=None):
    """Weighted e-means -> exactly K global token indices (medoid per cluster).

    Returns (global_idx (K,), labels (n,), reps_local (K,))."""
    Z = space["Z"]
    C, labels, dist, _ = em.e_means(Z, K, w=w, T=T, batches=batches, seed=seed)
    k = C.shape[0]
    reps, _, d = em.cluster_representatives(Z, C, labels, k, prefer=prefer)
    reps = em.exact_budget(reps, K, w * d)
    return space["vidx"][reps], labels, reps


def mask_from(global_idx, V, device):
    m = torch.zeros(V * NTOK, dtype=torch.bool, device=device)
    m[global_idx] = True
    return m.view(V, NTOK)


@torch.no_grad()
def relevance_weights(space, pool_labels, pool_reps, pool_score, sigma=0.5, eta=0.5, floor=0.1, gamma=1.0):
    """Question attention on pool tokens -> per-token weight w_cov * (floor + r~)^gamma.

    Each valid token inherits its pool cluster's attention (max over the
    cluster's emitted tokens), the field is spread in 3D (Gaussian, sigma m,
    mixing eta), normalized to mean 1."""
    k = int(pool_labels.max()) + 1
    clus = torch.zeros(k, device=pool_score.device)
    clus.scatter_reduce_(0, pool_labels[pool_reps], pool_score.float(), reduce="amax", include_self=False)
    r = clus[pool_labels]
    if eta > 0:
        r = em.diffuse_3d(r, space["p"], sigma, eta)
    r = r / r.mean().clamp_min(1e-12)
    return space["wcov"] * (floor + r).pow(gamma), r
