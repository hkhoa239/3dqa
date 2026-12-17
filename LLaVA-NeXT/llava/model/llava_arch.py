#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
import os
from abc import ABC, abstractmethod
from datetime import datetime

import math
import re
import time

import numpy as np
import torch
import torch.nn as nn
from transformers.utils.fx import torch_nn_conv1d

from .multimodal_encoder.builder import build_vision_tower
from .multimodal_resampler.builder import build_vision_resampler
from .multimodal_projector.builder import build_vision_projector

from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN

from llava.mm_utils import get_anyres_image_grid_shape
from llava.utils import rank0_print, rank_print
import random

import math
import numpy as np
import torch.nn.functional as F

class LlavaMetaModel:

    def __init__(self, config):
        super(LlavaMetaModel, self).__init__(config)

        if hasattr(config, "mm_vision_tower"):
            delay_load = getattr(config, "delay_load", False)
            self.vision_tower = build_vision_tower(config, delay_load=delay_load)
            self.vision_resampler = build_vision_resampler(config, vision_tower=self.vision_tower)
            self.mm_projector = build_vision_projector(config, vision_cfg=self.vision_tower.config)

            if "unpad" in getattr(config, "mm_patch_merge_type", ""):
                self.image_newline = nn.Parameter(torch.empty(config.hidden_size, dtype=self.dtype))

    def get_vision_tower(self):
        vision_tower = getattr(self, "vision_tower", None)
        if type(vision_tower) is list:
            vision_tower = vision_tower[0]
        return vision_tower

    def initialize_vision_modules(self, model_args, fsdp=None):
        vision_tower = model_args.vision_tower
        mm_vision_select_layer = model_args.mm_vision_select_layer
        mm_vision_select_feature = model_args.mm_vision_select_feature
        pretrain_mm_mlp_adapter = model_args.pretrain_mm_mlp_adapter
        mm_patch_merge_type = model_args.mm_patch_merge_type

        self.config.mm_vision_tower = vision_tower
        self.config.vision_tower_pretrained = getattr(model_args, "vision_tower_pretrained", "")

        if self.get_vision_tower() is None:
            vision_tower = build_vision_tower(model_args)
            vision_resampler = build_vision_resampler(model_args, vision_tower=vision_tower)
            for k, v in vision_resampler.config.items():
                setattr(self.config, k, v)

            if fsdp is not None and len(fsdp) > 0:
                self.vision_tower = [vision_tower]
                self.vision_resampler = [vision_resampler]
            else:
                self.vision_tower = vision_tower
                self.vision_resampler = vision_resampler
        else:
            if fsdp is not None and len(fsdp) > 0:
                vision_resampler = self.vision_resampler[0]
                vision_tower = self.vision_tower[0]
            else:
                vision_resampler = self.vision_resampler
                vision_tower = self.vision_tower
            vision_tower.load_model()

            # In case it is frozen by LoRA
            for p in self.vision_resampler.parameters():
                p.requires_grad = True

        self.config.use_mm_proj = True
        self.config.mm_projector_type = getattr(model_args, "mm_projector_type", "linear")
        self.config.mm_hidden_size = getattr(vision_resampler, "hidden_size", vision_tower.hidden_size)
        self.config.mm_vision_select_layer = mm_vision_select_layer
        self.config.mm_vision_select_feature = mm_vision_select_feature
        self.config.mm_patch_merge_type = mm_patch_merge_type


        if not hasattr(self.config, 'add_faster_video'):
            if model_args.add_faster_video:
                embed_std = 1 / torch.sqrt(torch.tensor(self.config.hidden_size, dtype=self.dtype))
                self.faster_token = nn.Parameter(
                    torch.randn(self.config.hidden_size, dtype=self.dtype) * embed_std
                )

        if getattr(self, "mm_projector", None) is None:
            self.mm_projector = build_vision_projector(self.config, vision_cfg=vision_tower.config)

            if "unpad" in mm_patch_merge_type:
                embed_std = 1 / torch.sqrt(torch.tensor(self.config.hidden_size, dtype=self.dtype))
                self.image_newline = nn.Parameter(torch.randn(self.config.hidden_size, dtype=self.dtype) * embed_std)
        else:
            # In case it is frozen by LoRA
            for p in self.mm_projector.parameters():
                p.requires_grad = True

        if pretrain_mm_mlp_adapter is not None:
            mm_projector_weights = torch.load(pretrain_mm_mlp_adapter, map_location="cpu")

            def get_w(weights, keyword):
                return {k.split(keyword + ".")[1]: v for k, v in weights.items() if keyword in k}

            incompatible_keys = self.mm_projector.load_state_dict(get_w(mm_projector_weights, "mm_projector"))
            rank0_print(f"Loaded mm projector weights from {pretrain_mm_mlp_adapter}. Incompatible keys: {incompatible_keys}")
            incompatible_keys = self.vision_resampler.load_state_dict(get_w(mm_projector_weights, "vision_resampler"), strict=False)
            rank0_print(f"Loaded vision resampler weights from {pretrain_mm_mlp_adapter}. Incompatible keys: {incompatible_keys}")


def unpad_image(tensor, original_size):
    """
    Unpads a PyTorch tensor of a padded and resized image.

    Args:
    tensor (torch.Tensor): The image tensor, assumed to be in CxHxW format.
    original_size (tuple): The original size of the image (height, width).

    Returns:
    torch.Tensor: The unpadded image tensor.
    """
    original_width, original_height = original_size
    current_height, current_width = tensor.shape[1:]

    # Compute aspect ratios
    original_aspect_ratio = original_width / original_height
    current_aspect_ratio = current_width / current_height

    # Determine padding size and direction
    if original_aspect_ratio > current_aspect_ratio:
        # Padding was added to the height
        scale_factor = current_width / original_width
        new_height = int(original_height * scale_factor)
        padding = (current_height - new_height) // 2
        unpadded_tensor = tensor[:, padding : current_height - padding, :]
    else:
        # Padding was added to the width
        scale_factor = current_height / original_height
        new_width = int(original_width * scale_factor)
        padding = (current_width - new_width) // 2
        unpadded_tensor = tensor[:, :, padding : current_width - padding]

    return unpadded_tensor


class LlavaMetaForCausalLM(ABC):

    @abstractmethod
    def get_model(self):
        pass

    def get_vision_tower(self):
        return self.get_model().get_vision_tower()

    def get_2dPool(self, image_feature, stride=2):
        height = width = self.get_vision_tower().num_patches_per_side
        num_frames, num_tokens, num_dim = image_feature.shape
        image_feature = image_feature.view(num_frames, height, width, -1)
        image_feature = image_feature.permute(0, 3, 1, 2).contiguous()
        # image_feature = nn.functional.max_pool2d(image_feature, self.config.mm_spatial_pool_stride)
        if self.config.mm_spatial_pool_mode == "average":
            image_feature = nn.functional.avg_pool2d(image_feature, stride)
        elif self.config.mm_spatial_pool_mode == "max":
            image_feature = nn.functional.max_pool2d(image_feature, stride)
        elif self.config.mm_spatial_pool_mode == "bilinear":
            height, width = image_feature.shape[2:]
            scaled_shape = [math.ceil(height / stride), math.ceil(width / stride)]
            image_feature = nn.functional.interpolate(image_feature, size=scaled_shape, mode='bilinear')

        else:
            raise ValueError(f"Unexpected mm_spatial_pool_mode: {self.config.mm_spatial_pool_mode}")
        image_feature = image_feature.permute(0, 2, 3, 1)
        image_feature = image_feature.view(num_frames, -1, num_dim)
        return image_feature


    def encode_multimodals(self, videos_or_images, video_idx_in_batch, split_sizes=None):
        videos_or_images_features = self.get_model().get_vision_tower()(videos_or_images)
        per_videos_or_images_features = torch.split(videos_or_images_features, split_sizes, dim=0)  # tuple, (dim_1, 576, 4096)
        all_videos_or_images_features = []
        all_faster_video_features = []
        cur_mm_spatial_pool_stride = self.config.mm_spatial_pool_stride

        for idx, feat in enumerate(per_videos_or_images_features):

            feat = self.get_model().mm_projector(feat)
            faster_video_feature = 0
            slower_img_feat = 0
            if idx in video_idx_in_batch and cur_mm_spatial_pool_stride > 1:
                slower_img_feat = self.get_2dPool(feat,cur_mm_spatial_pool_stride)
                if self.config.add_faster_video:
                    cur_mm_spatial_pool_stride = cur_mm_spatial_pool_stride * 2
                    faster_video_feature = self.get_2dPool(feat,cur_mm_spatial_pool_stride)
            if slower_img_feat is not 0:
                all_videos_or_images_features.append(slower_img_feat)
            else:
                all_videos_or_images_features.append(feat)
            all_faster_video_features.append(faster_video_feature)
        return all_videos_or_images_features,all_faster_video_features

    def add_token_per_grid(self, image_feature):
        resize_h = int(math.sqrt(image_feature.shape[1]))
        num_frames = image_feature.shape[0]
        feature_dim = image_feature.shape[-1]

        image_feature = image_feature.view(num_frames, 1, resize_h, resize_h, -1)
        image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
        image_feature = image_feature.flatten(1, 2).flatten(2, 3)
        image_feature = torch.cat((image_feature, self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device)), dim=-1)
        if getattr(self.config, "add_faster_video", False):
            # import pdb; pdb.set_trace()
            # (3584, 832, 14) -> (3584, 64, 13, 14)
            image_feature = image_feature.view(feature_dim, num_frames,resize_h, -1)
            #  (3584, 64, 13, 14) -> (64, 13, 14, 3584)
            image_feature = image_feature.permute(1, 2, 3, 0).contiguous()
            # (64, 13, 14, 3584) -> (64, 13*14, 3584)
            image_feature = image_feature.flatten(1, 2)
            # import pdb; pdb.set_trace()
            return image_feature
        # import pdb; pdb.set_trace()
        image_feature = image_feature.flatten(1, 2).transpose(0, 1)
        return image_feature

    def add_token_per_frame(self, image_feature):
        image_feature = image_feature.permute(2, 0, 1).contiguous()
        image_feature =  torch.cat((image_feature, self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device)), dim=-1)
        image_feature = image_feature.permute(1, 2, 0).contiguous()
        return image_feature

    def compute_projection(self, intrinsic, depth, camera_to_world):

        device = depth.device
        H, W = depth.shape
        fx, fy = intrinsic[0][0], intrinsic[1][1]
        cx, cy = intrinsic[0][2], intrinsic[1][2]

        # pixel grid (u,v)
        u = torch.arange(W, device=device)
        v = torch.arange(H, device=device)
        uu, vv = torch.meshgrid(u, v, indexing='xy')

        z = depth

        # camera coordinates back projection
        X = (uu - cx) / fx * z
        Y = (vv - cy) / fy * z
        Z = z

        cam_xyz = torch.stack([X, Y, Z, torch.ones_like(Z)], dim=-1)  # (H,W,4)
        cam_xyz = cam_xyz.view(-1, 4).T  # (4, H*W)

        world = camera_to_world @ cam_xyz  # (4, H*W)
        world = world[:3].T.view(H, W, 3)  # (H,W,3)

        return world

    def patch_word(self, intrinsic,patchsize, depth, camera2world):
        world = self.compute_projection(intrinsic, depth, camera2world)
        H, W = depth.shape
        Hc = (H // patchsize) * patchsize
        Wc = (W // patchsize) * patchsize
        world = world[:Hc, :Wc]
        hp = Hc // patchsize
        wp = Wc // patchsize
        world = world.view(hp, patchsize, wp, patchsize, 3)
        num = patchsize * patchsize
        patch_mean = world.sum(dim=(1, 3)) / num
        patch_mean = patch_mean.view(-1,3)
        return patch_mean

    def patch_xyz(self, intrinsic, patchsize, depths, camera2world):
        B = len(depths)
        patchs = []
        for b in range(B):
            xyz = self.patch_word(intrinsic,patchsize, depths[b], camera2world[b])
            patchs.append(xyz)
        return torch.stack(patchs, dim=0).to(depths[0].device)

    # [CoVeR]
    @staticmethod
    def voxel_skeletons(valid_xyz, voxel_size, prefer=None):
        """
        Pick one skeleton token per occupied voxel: the token nearest
        to the voxel's leave-one-out centroid (an approximate medoid).

        prefer (M,), higher is better: when given, the representative maximises
        prefer and breaks ties by centroid distance, then by lowest index.
        prefer=None reproduces the medoid.

        Returns:
            skeleton_idx : (G,) token indices, one per occupied voxel
            voxel_labels : (M,) which voxel each valid token belongs to
            voxel_cnt    : (G,) tokens per voxel
        """
        device = valid_xyz.device
        M = valid_xyz.shape[0]

        # 1. Voxelize
        voxel_ids = torch.floor(valid_xyz / voxel_size).long()
        unique_vox, voxel_labels = torch.unique(voxel_ids, dim=0, return_inverse=True)
        G = unique_vox.shape[0]

        # 2. Per-voxel count
        voxel_cnt = torch.bincount(voxel_labels, minlength=G).float()

        # 3. Per-token score: distance to voxel's leave-one-out centroid
        xyz_sum = torch.zeros(G, 3, device=device)
        xyz_sum.scatter_add_(0, voxel_labels[:, None].expand(-1, 3), valid_xyz)

        sum_per_tok = xyz_sum[voxel_labels]
        cnt_per_tok = voxel_cnt[voxel_labels].clamp(min=2)
        mean_others = (sum_per_tok - valid_xyz) / (cnt_per_tok - 1).unsqueeze(-1)
        scores = (valid_xyz - mean_others).norm(dim=-1)

        # 4. Representative per voxel. Medoid (min centroid distance) unless
        #    `prefer` is set, in which case higher prefer wins and the centroid
        #    distance only breaks ties.
        if prefer is None:
            key = -scores
        else:
            key = prefer * 1e6 - scores
        voxel_ext = torch.full((G,), float("-inf"), device=device)
        voxel_ext.scatter_reduce_(0, voxel_labels, key, reduce="amax", include_self=True)
        is_skel = key == voxel_ext[voxel_labels]

        # 5. Tie-break: lowest token index wins
        first_hit = torch.full((G,), M, device=device, dtype=torch.long)
        token_ids = torch.arange(M, device=device)
        first_hit.scatter_reduce_(
            0, voxel_labels,
            torch.where(is_skel, token_ids, torch.full_like(token_ids, M)),
            reduce="amin", include_self=True,
        )
        skeleton_idx = first_hit

        return skeleton_idx, voxel_labels, voxel_cnt.long()

    def voxel_fps_select(self, valid_xyz, K, voxel_ratio=0.4, weights=None, skel_mode="medoid",
                         prefer=None, feats=None, fps_lambda=0.0, tail=None, tail_frac=0.1,
                         valid_indices=None, depth_med=None, grid_n=None):
        """
        CoVeR token selection: voxel-coverage seed (Stage 1) followed by
        iterative farthest-point-sampling expansion (Stage 2).

        [SCoVeR] optional per-token `weights` (M,) in (0, 1]:
            skel_mode="max" picks the heaviest token of each voxel instead of
            the medoid, and the FPS picks argmax(dist_to_selected * weight), so
            the expansion favours salient tokens over far-but-bland ones.
            weights=None reproduces CoVeR exactly.

        prefer (M,): higher-is-better score for the voxel representative.
            Ties fall back to centroid distance. None keeps the medoid.
        feats (M, C) + fps_lambda: Stage-2 distance mixes 3D and cosine.
        tail: "neighbor" or "variance" spends the last tail_frac*K picks on
            2D depth-continuous neighbours, or on tokens unlike the ones
            already kept in the same voxel.
        """
        M = valid_xyz.shape[0]
        device = valid_xyz.device
        self._last_tail_got = 0
        if M <= K:
            return torch.arange(M, device=device)
        n_voxel = max(1, int(K * voxel_ratio))

        # Stage 1: binary search for a voxel size giving ~n_voxel occupied voxels
        lo, hi = 0.02, 5.0
        for _ in range(16):
            mid = (lo + hi) / 2
            G   = torch.unique(torch.floor(valid_xyz / mid).long(), dim=0).shape[0]
            if   G > n_voxel * 1.05: lo = mid
            elif G < n_voxel * 0.95: hi = mid
            else: break
        voxel_size = mid
        self._last_voxel_size = voxel_size  # [VMerge] reused as the merge radius unit

        skel_idx, voxel_labels, vox_cnt = self.voxel_skeletons(valid_xyz, voxel_size, prefer=prefer)
        G = skel_idx.shape[0]
        if weights is not None and skel_mode == "max":
            # [SCoVeR] representative = heaviest token of the voxel (first index on ties)
            vox_max = torch.full((G,), float("-inf"), device=device)
            vox_max.scatter_reduce_(0, voxel_labels, weights, reduce="amax", include_self=True)
            is_top = weights == vox_max[voxel_labels]
            token_ids = torch.arange(M, device=device)
            first_hit = torch.full((G,), M, device=device, dtype=torch.long)
            first_hit.scatter_reduce_(0, voxel_labels, torch.where(is_top, token_ids, torch.full_like(token_ids, M)),
                                      reduce="amin", include_self=True)
            skel_idx = first_hit

        # just for safe, not happend in normal setting
        n_tail = int(round(tail_frac * K)) if tail else 0
        n_fps = K - G - n_tail
        if n_fps < 0:
            n_tail = max(0, K - G)
            n_fps = 0
        if n_fps <= 0 and n_tail <= 0:
            if G == K: return skel_idx
            return skel_idx[vox_cnt.argsort(descending=True)[:K]]

        # Stage 2: iterative FPS seeded by the voxel skeletons
        # Distance from every token to its nearest seed (Stage-1 anchor)
        use_mix = feats is not None and fps_lambda > 0
        if use_mix:
            fn = F.normalize(feats.float(), dim=-1)
            d3 = torch.cdist(valid_xyz[skel_idx], valid_xyz, p=2)               # (G, M)
            pos = d3.min(dim=0).values
            scale = pos[pos > 0].median().clamp_min(1e-6)
            feat = (1.0 - fn[skel_idx] @ fn.T) / 2.0
            lam = float(fps_lambda)
            min_mix = ((1.0 - lam) * (d3 / scale).clamp(max=1.0) + lam * feat).min(dim=0).values
            min_mix[skel_idx] = -1.0
            fps_selected = torch.empty(n_fps, dtype=torch.long, device=device)
            for i in range(n_fps):
                far = min_mix.argmax()
                fps_selected[i] = far
                d3_i = torch.linalg.norm(valid_xyz - valid_xyz[far], dim=-1)
                feat_i = (1.0 - fn @ fn[far]) / 2.0
                step = (1.0 - lam) * (d3_i / scale).clamp(max=1.0) + lam * feat_i
                min_mix = torch.minimum(min_mix, step)
                min_mix[far] = -1.0
        else:
            D = torch.cdist(valid_xyz[skel_idx], valid_xyz, p=2).pow(2)  # (G, M)
            min_dist = D.min(dim=0).values                                       # (M,)
            min_dist[skel_idx] = -1.0  # exclude seeds from selection

            # Re-update min-distance after each pick 
            fps_selected = torch.empty(n_fps, dtype=torch.long, device=device)
            for i in range(n_fps):
                if weights is None:
                    far = min_dist.argmax()
                else:
                    far = (min_dist.clamp_min(0).sqrt() * weights).masked_fill(min_dist < 0, -1.0).argmax()
                fps_selected[i] = far
                d = ((valid_xyz - valid_xyz[far]) ** 2).sum(-1)
                min_dist = torch.minimum(min_dist, d)
                min_dist[far] = -1.0

        chosen = torch.cat([skel_idx, fps_selected]) if n_fps else skel_idx
        if n_tail <= 0:
            return chosen

        taken = torch.zeros(M, dtype=torch.bool, device=device)
        taken[chosen] = True
        if tail == "neighbor":
            extra = self._neighbor_fill(chosen, taken, valid_indices, depth_med, grid_n, n_tail)
        else:
            extra = self._variance_fill(chosen, taken, voxel_labels, feats, n_tail)
        self._last_tail_got = int(extra.shape[0])
        if extra.numel() < n_tail:
            # finish the budget with ordinary 3D FPS
            remain = n_tail - int(extra.numel())
            base = torch.cat([chosen, extra]) if extra.numel() else chosen
            dist = torch.cdist(valid_xyz[base], valid_xyz, p=2).pow(2).min(dim=0).values
            dist[base] = -1.0
            more = torch.empty(remain, dtype=torch.long, device=device)
            for i in range(remain):
                far = dist.argmax()
                more[i] = far
                dist = torch.minimum(dist, ((valid_xyz - valid_xyz[far]) ** 2).sum(-1))
                dist[far] = -1.0
            extra = torch.cat([extra, more]) if extra.numel() else more
        return torch.cat([chosen, extra])

    def _neighbor_fill(self, chosen, taken, valid_indices, depth_med, grid_n, n_tail):
        """Same-view 4-neighbours of the kept tokens, with continuous depth."""
        device = chosen.device
        M = taken.shape[0]
        if valid_indices is None or depth_med is None or grid_n is None or chosen.numel() == 0:
            return torch.empty(0, dtype=torch.long, device=device)
        N = int(grid_n)
        w = int(math.sqrt(N))
        inv = torch.full((int(valid_indices.max()) + 1,), -1, dtype=torch.long, device=device)
        inv[valid_indices] = torch.arange(M, device=device)
        glob = valid_indices
        view, local = glob // N, glob % N
        row, col = local // w, local % w
        offsets = torch.tensor([[0, 1], [0, -1], [1, 0], [-1, 0]], device=device)
        rr = row[chosen].unsqueeze(1) + offsets[:, 0]
        cc = col[chosen].unsqueeze(1) + offsets[:, 1]
        inside = (rr >= 0) & (cc >= 0) & (rr < w) & (cc < w)
        g = view[chosen].unsqueeze(1) * N + rr.clamp(min=0) * w + cc.clamp(min=0)
        in_table = g < inv.shape[0]
        vi = inv[g.clamp(max=inv.shape[0] - 1)]
        vi_c = vi.clamp(min=0)
        ds = depth_med[chosen].unsqueeze(1).expand_as(vi)
        dv = depth_med[vi_c]
        continuous = (ds > 0) & (dv > 0) & ((dv - ds).abs() <= 0.1 * torch.maximum(ds, dv))
        ok = inside & in_table & (vi >= 0) & continuous & ~taken[vi_c]
        if not bool(ok.any()):
            return torch.empty(0, dtype=torch.long, device=device)
        flat_vi = vi[ok]
        flat_gap = (dv - ds).abs()[ok]
        best = torch.full((M,), float("inf"), device=device)
        best.scatter_reduce_(0, flat_vi, flat_gap, reduce="amin", include_self=True)
        cand = torch.where(torch.isfinite(best))[0]
        order = torch.argsort(best[cand] * 1e6 + cand.float())
        return cand[order][:n_tail]

    def _variance_fill(self, chosen, taken, voxel_labels, feats, n_tail):
        """Tokens most unlike the ones already kept in the same voxel."""
        device = chosen.device
        M = taken.shape[0]
        if feats is None:
            return torch.empty(0, dtype=torch.long, device=device)
        fn = F.normalize(feats.float(), dim=-1)
        score = torch.full((M,), -1.0, device=device)
        G = int(voxel_labels.max()) + 1
        for g in range(G):
            mem = torch.where(voxel_labels == g)[0]
            sel = mem[taken[mem]]
            if sel.numel() == 0:
                continue
            sim = fn[mem] @ fn[sel].T
            score[mem] = 1.0 - sim.max(dim=1).values
        score[taken] = -1.0
        if (score > -0.5).sum() == 0:
            return torch.empty(0, dtype=torch.long, device=device)
        return score.topk(min(n_tail, int((score > -0.5).sum()))).indices

    def _finish_image_time(self):
        """p5s and p5t only. CoVeR keeps one generate time. A warm scene reports T_image = 0."""
        if getattr(self, "token_method", "") not in ("p5s", "p5t"):
            return
        if getattr(self, "_reuse_vt", False):
            return
        if getattr(self, "_image_state_hit", False):
            self._t_image = 0.0

    def _encode_views(self, images, need_attn=False):
        """Vision tower on the stacked views. Reused across the two passes of one generate()."""
        shape = tuple(images.shape)
        cache = getattr(self, "_vt_cache", None)
        if getattr(self, "_reuse_vt", False) and cache is not None and cache[0] == shape \
                and (not need_attn or getattr(self, "_vt_attn_recv", None) is not None):
            return cache[1]
        tower = self.get_model().get_vision_tower()
        if need_attn:
            out = tower.vision_tower(images.to(device=tower.device, dtype=tower.dtype),
                                     output_hidden_states=True, output_attentions=True)
            feats = out.hidden_states[-1].to(images.dtype)
            self._vt_attn_recv = out.attentions[-1].float().mean(dim=(1, 2))  # (V, N) attention received
        else:
            feats = tower(images)
            self._vt_attn_recv = None
        self._vt_cache = (shape, feats)
        return feats

    def qsel(self, intrinsic, images, patchsize, depths, cam2world):
        """
        [QSel] Question-conditioned token selection.

        Pass 1 (self._qsel_scores is None): keep every token; the caller runs the
        first few LLM layers and records how much the question attends to each
        visual token.  Pass 2: keep the budget K ranked by that attention,
        optionally seeded with a CoVeR coverage subset (qsel_cov_ratio) and
        optionally with the budget split evenly across views (qsel_alloc).
        Black padding patches never compete for the budget.
        """
        image_features = self._encode_views(images)
        B, N, C = image_features.shape
        device = image_features.device
        total = B * N
        K = self.get_visual_token_num()
        scores = getattr(self, "_qsel_scores", None)

        flat_mask = torch.zeros(total, dtype=torch.bool, device=device)
        if scores is None or K is None or K >= total:
            flat_mask[:] = True  # probe pass: the LLM sees everything
        else:
            scores = scores.to(device=device, dtype=torch.float32).clone()
            h = w = int(math.sqrt(N))
            # padding patches: constant pixels inside the patch
            pix = images[:, :, :h * patchsize, :w * patchsize].float().reshape(B, images.shape[1], h, patchsize, w, patchsize)
            is_pad = (pix.amax(dim=(1, 3, 5)) - pix.amin(dim=(1, 3, 5)) < 1e-6).reshape(total)
            if not getattr(self, "qsel_keep_pad", False):
                scores[is_pad] = float("-inf")

            cov_ratio = float(getattr(self, "qsel_cov_ratio", 0.0))
            if cov_ratio > 0:
                # CoVeR coverage seed on the non-pad tokens
                K_cov = max(1, int(round(K * cov_ratio)))
                all_xyz = self.patch_xyz(intrinsic, patchsize, depths, cam2world).to(device).reshape(-1, 3)
                valid_mask = torch.isfinite(all_xyz).all(dim=-1) & (all_xyz.abs().sum(dim=-1) > 1e-6) & ~is_pad
                valid_indices = torch.where(valid_mask)[0]
                if valid_indices.numel() <= K_cov:
                    cov_idx = valid_indices
                else:
                    cov_idx = valid_indices[self.voxel_fps_select(all_xyz[valid_indices], K_cov, voxel_ratio=self.get_voxel_ratio())]
                flat_mask[cov_idx] = True
                scores[cov_idx] = float("-inf")

            K_rem = K - int(flat_mask.sum())
            alloc = getattr(self, "qsel_alloc", "global")
            if alloc == "viewnorm":
                # remove the positional (recency / sink) bias between views: each view's
                # scores are divided by that view's total mass, then ranked globally
                sv = scores.view(B, N)
                finite = torch.isfinite(sv)
                mass = torch.where(finite, sv, torch.zeros_like(sv)).sum(1, keepdim=True).clamp_min(1e-12)
                scores = torch.where(finite, sv / mass, sv).reshape(-1)
            if K_rem > 0:
                if alloc == "uniform":
                    per_view = scores.view(B, N)
                    budget = torch.full((B,), K_rem // B, device=device, dtype=torch.long)
                    budget[: K_rem - int(budget.sum())] += 1
                    for v in range(B):
                        kv = min(int(budget[v]), int(torch.isfinite(per_view[v]).sum()))
                        if kv > 0:
                            flat_mask[v * N + per_view[v].topk(kv).indices] = True
                else:
                    kv = min(K_rem, int(torch.isfinite(scores).sum()))
                    flat_mask[scores.topk(kv).indices] = True

        index_masks = flat_mask.view(B, N)
        image_features = self.get_model().mm_projector(image_features)
        self._last_index_masks = index_masks
        self._last_num_visual_tokens = None
        return image_features, index_masks

    def qrho(self, images, patchsize):
        """Emit every original patch. The forward keeps the rho prefix itself.

        Question attention is read at layer L, and the shortest prefix of
        attention above the median that covers rho stays in the same cache.
        There is no token cap. Order stays the original view and raster order.
        """
        import time
        from llava.model.content_prune import attention_excess, mass_keep

        image_features = self._encode_views(images)
        B, N, _ = image_features.shape
        device = image_features.device
        total = B * N
        scores = getattr(self, "_qsel_scores", None)
        flat_mask = torch.zeros(total, dtype=torch.bool, device=device)
        rho = float(getattr(self, "rho", 0.9))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if scores is None:
            flat_mask[:] = True
            k = total
        else:
            kept, k = mass_keep(attention_excess(scores.to(device=device, dtype=torch.float32)), rho)
            flat_mask[kept] = True
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._select_ms = (time.perf_counter() - t0) * 1000.0
        self._content_info = {"kept": int(k), "rho": rho}
        index_masks = flat_mask.view(B, N)
        image_features = self.get_model().mm_projector(image_features)
        self._last_index_masks = index_masks
        self._last_num_visual_tokens = None
        return image_features, index_masks

    def p5c(self, images, patchsize, depths):
        """Not an answer path.

        Register calibration failed, so the extra token and the neuron edits are
        off and the original SigLIP forward is the only encoder. The seeded merge
        is not used to score questions: one seed can absorb a whole connected
        region, and that partition has not been accepted.
        """
        self._p5c_ref_tokens = None
        raise RuntimeError(
            "p5c is not scoring answers. The register intervention is disabled, "
            "and the seeded merge is not an accuracy run."
        )

    def token_salience(self, image_features, images, patchsize, sal_type):
        """
        [SCoVeR] Per-token salience in (0, 1] (rank-normalised over the scene).
            vattn    : attention received inside the SigLIP tower (VisionZip "dominant" score)
            distinct : 1 - max cosine to the 4 in-view neighbours (flat surfaces -> ~0)
            qattn    : question->token attention from the qsel probe (per-view normalised)
            none     : all ones (reproduces CoVeR up to the padding rule)
        Also returns the padding mask (constant black patches).
        """
        B, N, C = image_features.shape
        device = image_features.device
        total = B * N
        h = w = int(math.sqrt(N))
        pix = images[:, :, :h * patchsize, :w * patchsize].float().reshape(B, images.shape[1], h, patchsize, w, patchsize)
        is_pad = (pix.amax(dim=(1, 3, 5)) - pix.amin(dim=(1, 3, 5)) < 1e-6).reshape(total)

        if sal_type == "vattn":
            raw = self._vt_attn_recv.reshape(-1).to(device)
        elif sal_type == "distinct":
            f = F.normalize(image_features.float(), dim=-1).view(B, h, w, C)
            best = torch.full((B, h, w), -1.0, device=device)
            best[:, :, :-1] = torch.maximum(best[:, :, :-1], (f[:, :, :-1] * f[:, :, 1:]).sum(-1))
            best[:, :, 1:] = torch.maximum(best[:, :, 1:], (f[:, :, 1:] * f[:, :, :-1]).sum(-1))
            best[:, :-1] = torch.maximum(best[:, :-1], (f[:, :-1] * f[:, 1:]).sum(-1))
            best[:, 1:] = torch.maximum(best[:, 1:], (f[:, 1:] * f[:, :-1]).sum(-1))
            raw = (1.0 - best).reshape(-1)
        elif sal_type == "qattn":
            sc = getattr(self, "_qsel_scores", None)
            if sc is None:
                raise RuntimeError("scover/qattn needs the probe scores (run through generate)")
            sv = sc.to(device).view(B, N).clone()
            sv[is_pad.view(B, N)] = 0
            raw = (sv / sv.sum(1, keepdim=True).clamp_min(1e-12)).reshape(-1)
        else:
            raw = torch.ones(total, device=device)

        # rank-normalise over non-pad tokens -> (0, 1]
        raw = raw.float().clone()
        raw[is_pad] = float("-inf")
        order = raw.argsort()
        ranks = torch.empty_like(order)
        ranks[order] = torch.arange(total, device=device)
        n_pad = int(is_pad.sum())
        sal = ((ranks - n_pad).clamp_min(0).float() + 1.0) / max(1, total - n_pad)
        sal[is_pad] = 0.0
        return sal, is_pad

    def scover(self, intrinsic, images, patchsize, depths, cam2world):
        """
        [SCoVeR] Salience-weighted CoVeR.  Same voxel-skeleton + FPS machinery,
        but (i) black padding is excluded, (ii) only the top `sal_pool` fraction
        of tokens by salience is eligible, (iii) each voxel is represented by its
        most salient token, and (iv) the FPS maximises distance x salience^gamma.
        """
        sal_type = getattr(self, "sal_type", "vattn")
        image_features = self._encode_views(images, need_attn=(sal_type == "vattn"))
        B, N, C = image_features.shape
        device = image_features.device
        total = B * N
        K = self.get_visual_token_num()
        voxel_ratio = self.get_voxel_ratio()
        sal_pool = float(getattr(self, "sal_pool", 1.0))
        sal_gamma = float(getattr(self, "sal_gamma", 1.0))
        skel_mode = getattr(self, "sal_skel", "max")

        flat_mask = torch.zeros(total, dtype=torch.bool, device=device)
        if K is None or K >= total or (sal_type == "qattn" and getattr(self, "_qsel_scores", None) is None):
            flat_mask[:] = True  # probe pass / no budget
        else:
            sal, is_pad = self.token_salience(image_features, images, patchsize, sal_type)
            all_xyz = self.patch_xyz(intrinsic, patchsize, depths, cam2world).to(device).reshape(-1, 3)
            valid_mask = torch.isfinite(all_xyz).all(dim=-1) & (all_xyz.abs().sum(dim=-1) > 1e-6) & ~is_pad
            valid_indices = torch.where(valid_mask)[0]
            # eligible pool: most salient fraction (never fewer than the budget)
            n_pool = min(valid_indices.numel(), max(K, int(round(sal_pool * valid_indices.numel()))))
            pool = valid_indices[sal[valid_indices].topk(n_pool).indices]
            if n_pool <= K:
                sel = pool
            else:
                w = sal[pool].pow(sal_gamma) if sal_gamma > 0 else None
                sel = pool[self.voxel_fps_select(all_xyz[pool], K, voxel_ratio, weights=w, skel_mode=skel_mode)]
            flat_mask[sel] = True
            self._last_sal_info = {"n_pool": int(n_pool), "n_valid": int(valid_indices.numel()),
                                   "sel_sal_mean": float(sal[sel].mean())}

        index_masks = flat_mask.view(B, N)
        image_features = self.get_model().mm_projector(image_features)
        self._last_index_masks = index_masks
        self._last_num_visual_tokens = None
        return image_features, index_masks

    def sketch_prepare(self, intrinsic, images, patchsize, depths, cam2world):
        """
        Question-independent scene sketch.

        CoVeR picks M anchors. Every other valid token is assigned to one of its
        r nearest anchors by a mix of 3D distance and feature cosine. Each group
        stores the pairwise feature/geometry distance used by the greedy fill.
        Black padding and patches with no depth are excluded. Nothing is merged:
        every token keeps its own feature and its original index.
        """
        vt = self._encode_views(images)
        feats = self.get_model().mm_projector(vt)
        B, N, d = feats.shape
        device = feats.device
        h = w = int(math.sqrt(N))
        pix = images[:, :, :h * patchsize, :w * patchsize].float().reshape(B, images.shape[1], h, patchsize, w, patchsize)
        is_pad = (pix.amax(dim=(1, 3, 5)) - pix.amin(dim=(1, 3, 5)) < 1e-6).reshape(-1)

        depth = torch.stack([dd.to(device=device, dtype=torch.float32) for dd in depths], 0)
        depth = depth[:, :h * patchsize, :w * patchsize].reshape(B, h, patchsize, w, patchsize)
        has_depth = (depth.permute(0, 1, 3, 2, 4).reshape(B, h, w, -1).median(dim=-1).values > 0).reshape(-1)

        xyz = self.patch_xyz(intrinsic, patchsize, depths, cam2world).to(device).reshape(-1, 3)
        valid = (~is_pad) & has_depth & torch.isfinite(xyz).all(-1) & (xyz.abs().sum(-1) > 1e-6)
        valid_idx = torch.where(valid)[0]
        xyz_v = xyz[valid_idx]
        feat_v = feats.reshape(-1, d)[valid_idx].float()
        n_valid = int(valid_idx.numel())

        K = int(self.get_visual_token_num())
        M = min(int(getattr(self, "sketch_M", 384)), K, n_valid)
        picked = self.voxel_fps_select(xyz_v, M, voxel_ratio=self.get_voxel_ratio())
        anchor_xyz = xyz_v[picked]
        anchor_feat = feat_v[picked]
        M = int(picked.numel())

        dist = torch.cdist(xyz_v, anchor_xyz)
        s = dist.min(dim=1).values.median().clamp_min(1e-6)
        r = min(int(getattr(self, "sketch_r", 4)), M)
        eta = float(getattr(self, "sketch_eta", 0.5))
        d_k, nn = dist.topk(r, largest=False)
        fn = F.normalize(feat_v, dim=-1)
        an = F.normalize(anchor_feat, dim=-1)
        cos = (fn[:, None, :] * an[nn]).sum(-1)
        d_assign = eta * (d_k / s).clamp(max=1) + (1.0 - eta) * (1.0 - cos) / 2
        choice = d_assign.argmin(dim=1)
        assign = nn.gather(1, choice[:, None]).squeeze(1)
        assign[picked] = torch.arange(M, device=device)  # each anchor owns itself

        alpha = float(getattr(self, "sketch_alpha", 0.5))
        sigma_min = float(getattr(self, "sketch_sigma_min", 0.02))
        groups = []
        sizes = []
        for g in range(M):
            members = torch.where(assign == g)[0]
            anchor_local = int(torch.where(members == picked[g])[0])
            xf = fn[members]
            xx = xyz_v[members]
            cos_g = xf @ xf.T
            geo = torch.cdist(xx, xx)
            sigma = torch.clamp(geo[:, anchor_local].median(), min=sigma_min)
            D = alpha * (1.0 - cos_g) / 2 + (1.0 - alpha) * (geo / sigma).clamp(max=1)
            groups.append({
                "D": D,
                "anchor_local": anchor_local,
                "members_global": valid_idx[members],
            })
            sizes.append(int(members.numel()))

        self._sketch_info = {
            "M": M, "n_valid": n_valid, "scale_m": float(s),
            "group_min": min(sizes), "group_mean": sum(sizes) / len(sizes), "group_max": max(sizes),
        }
        return {
            "groups": groups,
            "anchor_global": valid_idx[picked],
            "vt": vt,
            "shape": tuple(images.shape),
        }

    def sketch_refine(self, scene, weights, K):
        """
        Greedy fill of the local weighted facility-location objective.
        Starts from the anchors and adds the token with the largest drop in
        sum_g w_g * E_g until |S| = K. Ties take the lowest group, then the
        lowest index inside the group.
        """
        groups = scene["groups"]
        M = len(groups)
        weights = weights.to(device=groups[0]["D"].device, dtype=torch.float32)
        residual, taken = [], []
        chosen = []
        for g, group in enumerate(groups):
            a = group["anchor_local"]
            residual.append(group["D"][:, a].clone())
            mask = torch.zeros(group["D"].shape[0], dtype=torch.bool, device=group["D"].device)
            mask[a] = True
            taken.append(mask)
            chosen.append(group["members_global"][a])

        def winner(g):
            D, r, sel = groups[g]["D"], residual[g], taken[g]
            if bool(sel.all()):
                return 0, torch.tensor(float("-inf"), device=D.device)
            gains = weights[g] * (r[:, None] - D).clamp_min(0).mean(0)
            gains = gains.masked_fill(sel, float("-inf"))
            j = int(torch.argmax(gains))
            return j, gains[j]

        best = [winner(g) for g in range(M)]
        gain_now = torch.stack([b[1] for b in best])
        while len(chosen) < K:
            g = int(torch.argmax(gain_now))
            if not torch.isfinite(gain_now[g]):
                break
            j = best[g][0]
            group = groups[g]
            taken[g][j] = True
            residual[g] = torch.minimum(residual[g], group["D"][:, j])
            chosen.append(group["members_global"][j])
            best[g] = winner(g)
            gain_now[g] = best[g][1]
        return torch.stack(chosen)

    def cover(self, intrinsic, images, patchsize, depths, cam2world):
        image_features = self._encode_views(images)
        B, N, C = image_features.shape
        device = image_features.device
        total = B * N

        self._last_index_masks = None

        K = self.get_visual_token_num()
        voxel_ratio = self.get_voxel_ratio()

        # Flatten across all views
        patch_xyz = self.patch_xyz(intrinsic, patchsize, depths, cam2world).to(device)
        all_xyz = patch_xyz.reshape(-1, 3)
        total = all_xyz.shape[0]

        # Filter invalid points
        valid_mask = (
            torch.isfinite(all_xyz).all(dim=-1)
            & (all_xyz.abs().sum(dim=-1) > 1e-6)
        )
        valid_indices = torch.where(valid_mask)[0]
        valid_xyz = all_xyz[valid_indices]

        M = valid_xyz.shape[0]

        if M <= K:
            selected_indices = valid_indices
            self._select_ms = 0.0
            self._mod_info = {}
        else:
            mod = getattr(self, "cover_mod", None)
            prefer = feats = depth_v = None
            fps_lambda = 0.0
            tail = None
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if mod in ("a2", "a3", "b1"):
                ratio, depth_v, frontal = self._patch_signals(
                    intrinsic, patchsize, depths, cam2world, patch_xyz, B, N,
                    want_ratio=(mod == "a2"), want_front=(mod == "a3"), want_depth=(mod == "b1"))
                if mod == "a2":
                    prefer = ratio.reshape(-1)[valid_indices]
                elif mod == "a3":
                    prefer = frontal.reshape(-1)[valid_indices]
            if mod in ("b2", "b4"):
                feats = image_features.reshape(-1, C)[valid_indices]
                if mod == "b2":
                    fps_lambda = float(getattr(self, "cover_fps_lambda", 0.2))
            if mod == "b1":
                tail = "neighbor"
            elif mod == "b4":
                tail = "variance"
            selected = self.voxel_fps_select(
                valid_xyz, K, voxel_ratio=voxel_ratio, prefer=prefer, feats=feats,
                fps_lambda=fps_lambda, tail=tail,
                valid_indices=valid_indices,
                depth_med=None if depth_v is None else depth_v.reshape(-1)[valid_indices],
                grid_n=N)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._select_ms = (time.perf_counter() - t0) * 1000.0
            self._mod_info = {"tail_got": int(getattr(self, "_last_tail_got", 0))}
            selected_indices = valid_indices[selected]

        flat_mask = torch.zeros(total, dtype=torch.bool, device=device)
        flat_mask[selected_indices] = True
        index_masks = flat_mask.view(B, N)

        image_features = self.get_model().mm_projector(image_features)

        self._last_index_masks = index_masks
        self._last_num_visual_tokens = None
        return image_features, index_masks

    def _patch_signals(self, intrinsic, patchsize, depths, cam2world, patch_xyz, B, N,
                       want_ratio=False, want_front=False, want_depth=False):
        """Per-patch depth reliability, median depth, and frontal score |n·v|."""
        h = w = int(math.sqrt(N))
        device = patch_xyz.device
        D = torch.stack([dd.to(device=device, dtype=torch.float32) for dd in depths], 0)
        crop = D[:, : h * patchsize, : w * patchsize]
        ratio = med = frontal = None
        if want_ratio:
            px = (crop > 0).reshape(B, h, patchsize, w, patchsize)
            ratio = px.float().mean(dim=(2, 4))
        if want_depth:
            flat = crop.reshape(B, h, patchsize, w, patchsize).permute(0, 1, 3, 2, 4).reshape(B, h, w, patchsize * patchsize)
            present = flat > 0
            med = flat.masked_fill(~present, float("inf")).median(dim=-1).values
            med = med.masked_fill(~torch.isfinite(med), 0.0)
        if want_front:
            frontal = torch.zeros(B, h, w, device=device)
        if not want_front:
            return ratio, med, frontal
        for b in range(B):
            world = self.compute_projection(intrinsic, depths[b].to(device), cam2world[b].to(device))
            valid = depths[b].to(device) > 0
            dx = world[:, 1:] - world[:, :-1]
            dy = world[1:, :] - world[:-1, :]
            dx, dy = dx[:-1], dy[:, :-1]
            ok = valid[:, 1:][:-1] & valid[:, :-1][:-1] & valid[1:, :][:, :-1] & valid[:-1, :][:, :-1]
            normal = torch.cross(dx, dy, dim=-1)
            normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            nsum = torch.zeros_like(world)
            ncnt = torch.zeros(world.shape[:2], device=device)
            nsum[:-1, :-1] = torch.where(ok[..., None], normal, torch.zeros_like(normal))
            ncnt[:-1, :-1] = ok.float()
            nsum = nsum[: h * patchsize, : w * patchsize].reshape(h, patchsize, w, patchsize, 3).sum(dim=(1, 3))
            ncnt = ncnt[: h * patchsize, : w * patchsize].reshape(h, patchsize, w, patchsize).sum(dim=(1, 3))
            nrm = nsum / ncnt.clamp_min(1.0).unsqueeze(-1)
            nrm = nrm / nrm.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            cam = cam2world[b].to(device)[:3, 3].float()
            view = cam - patch_xyz[b]
            view = view / view.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            score = (nrm.reshape(-1, 3) * view).sum(-1).abs()
            score = score.masked_fill(ncnt.reshape(-1) < 1, 0.0)
            frontal[b] = score.reshape(h, w)
        return ratio, med, frontal

    def _p5s_cache_key(self, images):
        scene = getattr(self, "scene_key", None)
        if not scene:
            return None
        K = self.get_visual_token_num()
        return (
            scene,
            getattr(self, "token_method", ""),
            tuple(int(x) for x in images.shape),
            None if K is None else int(K),
            float(getattr(self, "p5s_probe_mult", 2.0)),
            float(getattr(self, "boundary_lambda", 1.0)),
            float(getattr(self, "dedup_alpha", 2.0)),
            float(getattr(self, "tau_f", 0.05)),
            float(getattr(self, "tau_d", 0.0)),
            float(getattr(self, "eps_xyz", 0.10)),
            float(getattr(self, "tau_overlap", 0.70)),
            float(getattr(self, "tau_sem", 0.80)),
        )

    def _p5t_cut(self, sc, idx, N):
        """Question cutoff over the pool, by rule. Returns local indices into sc."""
        from llava.model.content_prune import (
            attention_excess, gap_keep, knee_keep, mass_keep, otsu_keep, rank_keep, z_keep)

        rule = str(getattr(self, "cut_rule", "otsu"))
        if rule == "pool":
            return torch.arange(sc.numel(), device=sc.device)
        if rule == "otsu":
            return otsu_keep(sc)
        if rule == "half":
            return rank_keep(sc, 0.5)
        if rule == "gap":
            return gap_keep(sc)
        if rule == "z":
            return z_keep(sc)
        if rule == "viewotsu":
            view = idx // N
            parts = []
            for v in torch.unique(view):
                m = view == v
                local = otsu_keep(sc[m])
                if local.numel():
                    parts.append(torch.where(m)[0][local])
            return torch.cat(parts) if parts else torch.arange(sc.numel(), device=sc.device)
        if rule == "knee":
            return knee_keep(sc)
        if rule == "mass" or (rule.startswith("mass") and rule[4:].isdigit()):
            from llava.model.content_prune import mass_keep_groups
            rho = float(getattr(self, "rho", 0.9)) if rule == "mass" else int(rule[4:]) / 100.0
            idea = str(getattr(self, "p5t_idea", "") or "")
            if idea == "viewknee":
                from llava.model.content_prune import knee_keep_groups
                return knee_keep_groups(sc, idx // N)
            if idea == "shoulder":
                from llava.model.content_prune import shoulder_keep
                return shoulder_keep(sc)
            if idea == "headknee":
                from llava.model.content_prune import head_knee_keep
                return head_knee_keep(sc)
            if idea == "cumknee":
                from llava.model.content_prune import cum_knee_keep
                return cum_knee_keep(sc)
            if idea == "viewcum":
                from llava.model.content_prune import cum_knee_groups
                return cum_knee_groups(sc, idx // N)
            if idea == "twoknee":
                from llava.model.content_prune import two_knee_keep
                return two_knee_keep(sc)
            if idea in ("viewmass", "qonlyview"):
                return mass_keep_groups(sc, idx // N, rho)
            # A situated question spreads attention across the whole description.
            # mass95 then keeps a long tail that hurts the answer. A knee inside
            # each view keeps that view's own peak without the tail. ScanQA has
            # no situation, so this stays mass95.
            if idea == "" and getattr(self, "has_situation", False) and str(getattr(self, "sqa_cut", "") or "") == "knee":
                from llava.model.content_prune import knee_keep_groups
                return knee_keep_groups(sc, idx // N)
            keep, _ = mass_keep(attention_excess(sc), rho)
            return keep
        if rule == "newline":
            nl = getattr(self, "_qsel_newline_attn", None)
            if nl is None:
                return torch.arange(sc.numel(), device=sc.device)
            ref = nl.to(device=sc.device, dtype=torch.float32)[idx // N]
            keep = torch.where(sc >= ref)[0]
            return keep if keep.numel() > 0 else torch.arange(sc.numel(), device=sc.device)
        raise ValueError(f"unknown cut_rule {rule}")

    def _p5s_recall(self, proj_out, mask, info, built, t_img, xyz=None):
        """Question cut on a scene's merged components. The components themselves are not rebuilt."""
        B, N = mask.shape
        device = mask.device
        K = self.get_visual_token_num()
        scores = getattr(self, "_qsel_scores", None)
        if scores is not None:
            flat_mask = mask.reshape(-1).clone()
            idx = torch.where(flat_mask)[0]
            sc = scores.to(device=device, dtype=torch.float32)[idx]
            if getattr(self, "token_method", "") == "p5t":
                local = self._p5t_cut(sc, idx, N)
                # Situation peaks and question peaks are different sets. Keep both.
                alt = getattr(self, "_qsel_scores_b", None)
                if str(getattr(self, "p5t_idea", "") or "") == "situnion" and alt is not None:
                    sc_b = alt.to(device=device, dtype=torch.float32)[idx]
                    extra = self._p5t_cut(sc_b, idx, N)
                    local = torch.unique(torch.cat([local, extra.to(local.device)]))
                if str(getattr(self, "p5t_idea", "") or "") == "segdiv" and xyz is not None:
                    from llava.model.content_prune import fused_fps_keep
                    feats = proj_out.reshape(-1, proj_out.shape[-1])[idx]
                    local = fused_fps_keep(
                        sc, xyz.reshape(-1, 3)[idx], feats, local, lam=0.5)
                if str(getattr(self, "p5t_idea", "") or "") == "viewgeom" and xyz is not None:
                    from llava.model.content_prune import view_geom_keep
                    rule = str(getattr(self, "cut_rule", "mass95"))
                    rho = 0.95 if not (rule.startswith("mass") and rule[4:].isdigit()) else int(rule[4:]) / 100.0
                    local = view_geom_keep(sc, xyz.reshape(-1, 3)[idx], idx // N, rho)
                keep = idx[local]
            else:
                keep = idx[sc.topk(min(K, idx.numel())).indices]
            flat_mask = torch.zeros_like(flat_mask)
            flat_mask[keep] = True
            mask = flat_mask.view(B, N)
            info = dict(info)
            info["pool"] = int(idx.numel())
            info["kept"] = int(mask.sum())
        self._content_info = info
        self._last_index_masks = mask
        self._last_num_visual_tokens = None
        if built and not getattr(self, "_reuse_vt", False):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._t_image = time.perf_counter() - t_img
            self._visual_stored = True
        elif not built and not getattr(self, "_reuse_vt", False):
            self._image_state_hit = True
            self._t_image = 0.0
            self._select_ms = 0.0
        return proj_out, mask

    def content_select(self, images, patchsize, depths, intrinsic=None, cam2world=None):
        """Feature medoids (p1/p9), local merge (p5), quadtree (p7), or medoid+summary (p6)."""
        from llava.model.content_prune import compress_views, patch_median_depth, voxel_skeleton_wins

        method = getattr(self, "token_method", "")
        scene_cached = method in ("p5s", "p5t")
        if scene_cached:
            key = self._p5s_cache_key(images)
            slot = getattr(self, "_p5s_scene_cache", None)
            if key is not None and slot is not None and slot[0] == key:
                cached_xyz = slot[4] if len(slot) > 4 else None
                return self._p5s_recall(slot[1], slot[2], slot[3], built=False, t_img=None, xyz=cached_xyz)
        if scene_cached and not getattr(self, "_reuse_vt", False):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_img = time.perf_counter()
        else:
            t_img = None
        vt = self._encode_views(images)
        proj = self.get_model().mm_projector(vt)
        B, N, _ = vt.shape
        h = w = int(math.sqrt(N))
        device = vt.device
        D = torch.stack([dd.to(device=device, dtype=torch.float32) for dd in depths], 0)
        crop = D[:, : h * patchsize, : w * patchsize]
        valid = (crop > 0).reshape(B, h, patchsize, w, patchsize).any(2).any(3).reshape(B, N)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        depth_patches = None
        boundary_lambda = 1.0
        quota_weights = None
        xyz = None
        mode = method
        # p5d and p5t stop from distortion, depth, and overlap. They have no token budget.
        K = None if method in ("p5d", "p5t") else self.get_visual_token_num()
        K_eff = K
        if method == "p5t":
            # Local distortion merge, no cross-view dedup. Positions are stored
            # for the fused-FPS idea; the default cutoff does not read them.
            mode = "tome"
            depth_patches = patch_median_depth(crop, patchsize)
            if str(getattr(self, "p5t_idea", "") or "") in ("segdiv", "viewgeom"):
                all_xyz = self.patch_xyz(intrinsic, patchsize, depths, cam2world).to(device)
                xyz = torch.nan_to_num(all_xyz.reshape(B, N, 3), nan=0.0)
        elif method == "p5d":
            mode = "p5d"
            depth_patches = patch_median_depth(crop, patchsize)
            all_xyz = self.patch_xyz(intrinsic, patchsize, depths, cam2world).to(device)
            xyz = torch.nan_to_num(all_xyz.reshape(B, N, 3), nan=0.0)
        elif method == "p5s":
            # [P5S] merge -> question probe -> select. Both passes build the same
            # p5x component set at probe_mult*K; pass 2 keeps the top K by the
            # question attention the probe recorded onto those components.
            mode = "p5x"
            K_eff = min(B * N, int(round(float(getattr(self, "p5s_probe_mult", 2.0)) * K)))
        if mode in ("p5b", "p5v", "p5x"):
            depth_patches = patch_median_depth(crop, patchsize)
            boundary_lambda = float(getattr(self, "boundary_lambda", 1.0))
        if mode in ("p5v", "p5x"):
            all_xyz = self.patch_xyz(intrinsic, patchsize, depths, cam2world).to(device)
            if mode == "p5v":
                flat = all_xyz.reshape(-1, 3)
                ok = torch.isfinite(flat).all(dim=-1) & (flat.abs().sum(dim=-1) > 1e-6)
                vi = torch.where(ok)[0]
                quota_weights = voxel_skeleton_wins(
                    flat[vi], vi // N, B, K, voxel_ratio=self.get_voxel_ratio())
            else:
                xyz = torch.nan_to_num(all_xyz.reshape(B, N, 3), nan=0.0)
        mask, proj_out, info = compress_views(
            vt, proj, valid, mode, K_eff,
            depth=depth_patches, boundary_lambda=boundary_lambda, quota_weights=quota_weights,
            xyz=xyz, dedup_alpha=float(getattr(self, "dedup_alpha", 2.0)),
            tau_f=float(getattr(self, "tau_f", 0.05)),
            tau_d=float(getattr(self, "tau_d", 0.0)),
            eps_xyz=float(getattr(self, "eps_xyz", 0.10)),
            tau_overlap=float(getattr(self, "tau_overlap", 0.70)),
            tau_sem=float(getattr(self, "tau_sem", 0.80)),
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._select_ms = (time.perf_counter() - t0) * 1000.0
        if scene_cached:
            key = self._p5s_cache_key(images)
            if key is not None:
                pool_xyz = xyz.detach() if method == "p5t" and xyz is not None else None
                self._p5s_scene_cache = (
                    key, proj_out.detach().clone(), mask.detach().clone(), dict(info), pool_xyz)
            return self._p5s_recall(
                proj_out, mask, info, built=True, t_img=t_img,
                xyz=xyz if method == "p5t" else None)
        self._content_info = info
        self._last_index_masks = mask
        self._last_num_visual_tokens = None
        return proj_out, mask

    # [VMerge]
    def cover_merge(self, intrinsic, images, patchsize, depths, cam2world):
        """
        CoVeR selection + merging instead of pruning.

        The K kept tokens are exactly CoVeR's (voxel skeletons + FPS), so the
        LLM sees the same number of tokens. Every other valid token is merged
        (averaged) into the most feature-similar of its `merge_knn` nearest kept
        tokens in 3D, provided it lies within `merge_radius_scale * voxel_size`
        and its vision-tower cosine similarity is >= `merge_sim_thresh`;
        otherwise it is dropped as in CoVeR. Padding / depth-hole tokens are
        dropped (they have no 3D position).

        Returns:
            image_features : (B, N, d) projector features, merged values written at kept positions
            index_masks    : (B, N) bool, kept positions
            size_map       : (B, N) long, number of tokens represented by each kept position
        """
        vt_feats = self.get_model().get_vision_tower()(images)          # (B, N, C)
        B, N, C = vt_feats.shape
        device = vt_feats.device
        total = B * N

        K = self.get_visual_token_num()
        voxel_ratio = self.get_voxel_ratio()
        knn = int(getattr(self, "merge_knn", 4))
        radius_scale = float(getattr(self, "merge_radius_scale", 1.5))
        sim_thresh = getattr(self, "merge_sim_thresh", 0.5)

        all_xyz = self.patch_xyz(intrinsic, patchsize, depths, cam2world).to(device).reshape(-1, 3)
        valid_mask = torch.isfinite(all_xyz).all(dim=-1) & (all_xyz.abs().sum(dim=-1) > 1e-6)
        valid_indices = torch.where(valid_mask)[0]
        valid_xyz = all_xyz[valid_indices]
        M = valid_xyz.shape[0]

        # Tokens whose patch has (almost) no depth -- black padding bands, depth holes --
        # get a bogus 3D position at the camera centre in `patch_xyz`. CoVeR's selection is
        # kept as-is, but such tokens are never merged into anything (they are dropped).
        h = w = int(math.sqrt(N))
        Dstk = torch.stack([dd.to(device=device, dtype=torch.float32) for dd in depths], 0)
        px_ok = (Dstk[:, : h * patchsize, : w * patchsize] > 0).reshape(B, h, patchsize, w, patchsize)
        has_depth = (px_ok.float().mean(dim=(2, 4)) >= 0.25).reshape(total)

        self._last_voxel_size = None
        if M <= K:
            selected = torch.arange(M, device=device)
        else:
            selected = self.voxel_fps_select(valid_xyz, K, voxel_ratio=voxel_ratio)
        sel_global = valid_indices[selected]

        image_features = self.get_model().mm_projector(vt_feats)         # (B, N, d)
        d = image_features.shape[-1]
        flat_feat = image_features.reshape(total, d)
        flat_mask = torch.zeros(total, dtype=torch.bool, device=device)
        flat_mask[sel_global] = True
        cnt = torch.ones(total, device=device)
        n_merged = 0

        voxel_size = self._last_voxel_size
        if M > K and voxel_size is not None and knn > 0:
            is_sel = torch.zeros(M, dtype=torch.bool, device=device)
            is_sel[selected] = True
            rest = torch.where(~is_sel & has_depth[valid_indices])[0]    # mergeable, indices into valid set
            k = min(knn, selected.numel())
            d_k, i_k = torch.cdist(valid_xyz[rest], valid_xyz[selected]).topk(k, dim=1, largest=False)
            rest_g = valid_indices[rest]                                 # (R,)
            cand_g = valid_indices[selected[i_k]]                        # (R, k)
            vn = F.normalize(vt_feats.reshape(total, C).float(), dim=-1)
            cos = (vn[rest_g][:, None, :] * vn[cand_g]).sum(-1)         # (R, k)
            allowed = (d_k <= radius_scale * voxel_size) & has_depth[cand_g]
            cos = torch.where(allowed, cos, torch.full_like(cos, float("-inf")))
            best_cos, best_j = cos.max(dim=1)
            ok = torch.isfinite(best_cos)
            if sim_thresh is not None:
                ok &= best_cos >= float(sim_thresh)
            src_g = rest_g[ok]
            tgt_g = cand_g.gather(1, best_j[:, None]).squeeze(1)[ok]
            n_merged = int(ok.sum())
            if n_merged > 0:
                acc = flat_feat.float().clone()
                acc.index_add_(0, tgt_g, flat_feat[src_g].float())
                cnt.index_add_(0, tgt_g, torch.ones_like(tgt_g, dtype=cnt.dtype))
                flat_feat = flat_feat.clone()
                flat_feat[sel_global] = (acc[sel_global] / cnt[sel_global, None]).to(flat_feat.dtype)

        image_features = flat_feat.view(B, N, d)
        index_masks = flat_mask.view(B, N)
        self._last_index_masks = index_masks
        self._last_num_visual_tokens = None
        self._last_merge_info = {"merged": n_merged, "dropped": int(M - sel_global.numel() - n_merged),
                                 "invalid": int(total - int(has_depth.sum())), "voxel_size": voxel_size}
        return image_features, index_masks, cnt.long().view(B, N)

    # [CorrMerge]
    def corr_merge(self, intrinsic, images, patchsize, depths, cam2world):
        """
        Correspondence merging for multi-view 3D VLM tokens.

        Tokens that observe the same 3D surface patch from different views
        (cycle-consistent reprojection, within footprint distance, and at least
        as similar as their in-view neighbours) are merged by averaging.
        All ops are batched; no Python loops over tokens.

        Returns:
            X_out : (M, d)  merged tokens, ordered by min original index
            s     : (M,)    component sizes (for the attention bias)
            rep   : (M,)    min original flat index (v, i, j order) per token
            V, hw : number of views, tokens per view
        """
        vision_tower = self.get_model().get_vision_tower()
        X = self.get_model().mm_projector(vision_tower(images))   # (V, h*w, d)
        V, hw, d = X.shape
        h = w = int(math.sqrt(hw))
        assert h * w == hw, "corr_merge expects a square token grid per view"
        P = patchsize
        device = X.device
        N = V * hw
        self._last_index_masks = None

        D = torch.stack([dd.to(device=device, dtype=torch.float32) for dd in depths], 0)      # (V, H, W)
        T = torch.stack([t.to(device=device, dtype=torch.float32) for t in cam2world], 0)     # (V, 4, 4)
        K = intrinsic.to(device=device, dtype=torch.float32)
        K = K[:3, :3].expand(V, 3, 3) if K.dim() == 2 else K[:, :3, :3]

        # ---- STEP 1: token geometry (median depth at the patch centre) ----
        Dc = D[:, : h * P, : w * P].reshape(V, h, P, w, P).permute(0, 1, 3, 2, 4).reshape(N, P * P)
        Dn = torch.where(Dc > 0, Dc, torch.full_like(Dc, float("nan")))
        Z = torch.nanmedian(Dn, dim=1).values                                                # (N,)
        valid = torch.isfinite(Z) & (Z > 0)
        Z = torch.where(valid, Z, torch.zeros_like(Z))

        gi, gj = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
        u = ((gj + 0.5) * P).reshape(-1).repeat(V)
        y = ((gi + 0.5) * P).reshape(-1).repeat(V)
        view = torch.arange(V, device=device).repeat_interleave(hw)                          # (N,)

        fx, fy = K[view, 0, 0], K[view, 1, 1]
        cx, cy = K[view, 0, 2], K[view, 1, 2]
        cam = torch.stack([(u - cx) / fx * Z, (y - cy) / fy * Z, Z], dim=-1)                   # (N, 3)
        p = torch.einsum("nij,nj->ni", T[view, :3, :3], cam) + T[view, :3, 3]                 # (N, 3)
        r = Z * P / ((fx + fy) * 0.5)                                                        # (N,) footprint

        # ---- STEP 2: neighbour-similarity threshold ----
        Xf = X.reshape(N, d).float()
        xn = F.normalize(Xf, dim=-1)
        xg = xn.view(V, h, w, d)
        sim_sum = torch.zeros(V, h, w, device=device)
        cnt = torch.zeros(V, h, w, device=device)
        s_r = (xg[:, :, :-1] * xg[:, :, 1:]).sum(-1)
        sim_sum[:, :, :-1] += s_r; cnt[:, :, :-1] += 1
        sim_sum[:, :, 1:] += s_r;  cnt[:, :, 1:] += 1
        s_d = (xg[:, :-1] * xg[:, 1:]).sum(-1)
        sim_sum[:, :-1] += s_d; cnt[:, :-1] += 1
        sim_sum[:, 1:] += s_d;  cnt[:, 1:] += 1
        tau = (sim_sum / cnt).reshape(N)

        # ---- STEP 3: project every token into every view ----
        Tinv = torch.linalg.inv(T)
        c = torch.einsum("vij,nj->nvi", Tinv[:, :3, :3], p) + Tinv[:, :3, 3][None]          # (N, V, 3)
        cz = c[..., 2]
        uv = torch.einsum("vij,nvj->nvi", K, c)
        safe_z = torch.where(cz.abs() > 1e-6, cz, torch.full_like(cz, 1e-6))
        pj = torch.floor(uv[..., 0] / safe_z / P).long()
        pi = torch.floor(uv[..., 1] / safe_z / P).long()
        inb = (cz > 0) & (pj >= 0) & (pj < w) & (pi >= 0) & (pi < h)
        vids = torch.arange(V, device=device)[None]
        cell = vids * hw + pi.clamp(0, h - 1) * w + pj.clamp(0, w - 1)                        # (N, V)
        ok = inb & (vids != view[:, None]) & valid[cell] & valid[:, None]
        cell = torch.where(ok, cell, torch.full_like(cell, -1))

        # ---- STEP 4: edges ----
        a_idx, v_idx = torch.nonzero(cell >= 0, as_tuple=True)
        b_idx = cell[a_idx, v_idx]
        keep = a_idx < b_idx
        a_idx, b_idx = a_idx[keep], b_idx[keep]
        cyc = cell[b_idx, view[a_idx]] == a_idx
        # knobs (defaults reproduce the spec): dist_scale * (r_a + r_b)/2 ; sim >= max(tau) - sim_margin
        dist_scale = float(getattr(self, "merge_dist_scale", 1.0))
        sim_margin = getattr(self, "merge_sim_margin", 0.0)
        dist = (p[a_idx] - p[b_idx]).norm(dim=-1) < dist_scale * 0.5 * (r[a_idx] + r[b_idx])
        if sim_margin is None:
            sim = torch.ones_like(cyc)
        else:
            sim = (xn[a_idx] * xn[b_idx]).sum(-1) >= torch.maximum(tau[a_idx], tau[b_idx]) - float(sim_margin)
        keep = cyc & dist & sim
        e0, e1 = a_idx[keep], b_idx[keep]
        if getattr(self, "_merge_debug", False):
            self._merge_stats = {
                "valid_tokens": int(valid.sum()), "candidate_pairs": int(a_idx.numel()),
                "pass_cycle": int(cyc.sum()), "pass_dist": int(dist.sum()), "pass_sim": int(sim.sum()),
                "pass_cycle_dist": int((cyc & dist).sum()), "edges": int(keep.numel() and keep.sum()),
                "tau_mean": float(tau[valid].mean()),
                "pair_sim_mean": float((xn[a_idx] * xn[b_idx]).sum(-1)[cyc & dist].mean()) if int((cyc & dist).sum()) else float("nan"),
                "pair_dist_over_r_median": float(((p[a_idx] - p[b_idx]).norm(dim=-1) / (0.5 * (r[a_idx] + r[b_idx])))[cyc].median()) if int(cyc.sum()) else float("nan"),
            }

        # ---- STEP 5: connected components (min-label propagation) ----
        label = torch.arange(N, device=device)
        if e0.numel() > 0:
            for _ in range(64):
                new = label.scatter_reduce(0, e0, label[e1], reduce="amin")
                new = new.scatter_reduce(0, e1, new[e0], reduce="amin")
                if torch.equal(new, label):
                    break
                label = new
        _, label = torch.unique(label, return_inverse=True)
        M0 = int(label.max().item()) + 1
        cnt0 = torch.bincount(label, minlength=M0).float()
        mean_p = torch.zeros(M0, 3, device=device).index_add_(0, label, p) / cnt0[:, None]
        drift = ((p - mean_p[label]).norm(dim=-1) > r) & (cnt0[label] > 1)
        label = torch.where(drift, M0 + torch.arange(N, device=device), label)
        _, label = torch.unique(label, return_inverse=True)
        M = int(label.max().item()) + 1

        # ---- STEP 6: merge ----
        s = torch.bincount(label, minlength=M)
        X_out = torch.zeros(M, d, device=device).index_add_(0, label, Xf) / s[:, None].float()
        rep = torch.full((M,), N, device=device, dtype=torch.long).scatter_reduce(
            0, label, torch.arange(N, device=device), reduce="amin")
        order = torch.argsort(rep)
        X_out, s, rep = X_out[order].to(X.dtype), s[order], rep[order]

        self._last_num_visual_tokens = M
        return X_out, s, rep, V, hw

    # [CoVeR]
    def prepare_inputs_labels_for_multimodal(self, input_ids, position_ids, attention_mask, past_key_values, labels, images, modalities=["image"], image_sizes=None, depths=None, cam2world=None, intrinsic=None):
        vision_tower = self.get_vision_tower()
        # rank_print(modalities)
        if vision_tower is None or images is None or input_ids.shape[1] == 1:
            return input_ids, position_ids, attention_mask, past_key_values, None, labels

        if isinstance(modalities, str):
            modalities = [modalities]

        # [CorrMerge] per-image component sizes (None when not merging)
        image_token_sizes = None
        image_token_vidx = None  # [QSel] per-image global visual indices (None when unknown)
        self._cover_key_bias = None
        self._last_num_visual_tokens = None
        self._last_visual_pos_map = None
        self._p5c_ref_tokens = None
        self._image_state_hit = False
        self._visual_stored = False
        if not getattr(self, "_reuse_vt", False):
            self._t_image = 0.0

        # import pdb; pdb.set_trace()
        if type(images) is list or images.ndim == 5:

            if type(images) is list:
                images = [x.unsqueeze(0) if x.ndim == 3 else x for x in images]

            video_idx_in_batch = []
            for _ in range(len(modalities)):
                if modalities[_] == "video":
                    video_idx_in_batch.append(_)

            images_list = []
            for image in images:
                if image.ndim == 4:
                    images_list.append(image)
                else:
                    images_list.append(image.unsqueeze(0))

            concat_images = torch.cat([image for image in images_list], dim=0)
            split_sizes = [image.shape[0] for image in images_list]

            if getattr(self, "token_method", "cover") == "merge":
                # [CorrMerge] one merged token stream for all views; tokens are
                # ordered by their first occurrence, so each view keeps a block
                # of tokens (those first seen in that view) followed by newline.
                if len(video_idx_in_batch) > 0 or any(sz != 1 for sz in split_sizes):
                    raise NotImplementedError("corr_merge expects one single-tile image per view")
                X_out, s, rep, V, hw = self.corr_merge(intrinsic, concat_images, 14, depths, cam2world)
                per_view = torch.bincount(rep // hw, minlength=V).tolist()
                feats_per_view = torch.split(X_out, per_view, dim=0)
                sizes_per_view = torch.split(s, per_view, dim=0)
                mm_patch_merge_type = getattr(self.config, "mm_patch_merge_type", "flat")
                newline = None
                if "unpad" in mm_patch_merge_type:
                    newline = self.model.image_newline[None].to(device=X_out.device, dtype=X_out.dtype)
                image_features, image_token_sizes = [], []
                for f_v, s_v in zip(feats_per_view, sizes_per_view):
                    if newline is not None:
                        f_v = torch.cat((f_v, newline), dim=0)
                        s_v = torch.cat((s_v, s_v.new_ones(1)), dim=0)
                    image_features.append(f_v)
                    image_token_sizes.append(s_v)
            else:
                size_map = None
                token_method = getattr(self, "token_method", "cover")
                if token_method == "vmerge":
                    # [VMerge] CoVeR selection, non-selected tokens merged into kept ones
                    encoded_image_features, index_masks, size_map = self.cover_merge(intrinsic, concat_images, 14, depths, cam2world)
                elif token_method == "qsel":
                    # [QSel] question-conditioned selection (two-pass, see llava_qwen.generate)
                    encoded_image_features, index_masks = self.qsel(intrinsic, concat_images, 14, depths, cam2world)
                elif token_method == "scover":
                    # [SCoVeR] salience-weighted CoVeR
                    encoded_image_features, index_masks = self.scover(intrinsic, concat_images, 14, depths, cam2world)
                elif token_method == "sketch":
                    # [Sketch] mask was chosen by sketch_prepare + sketch_refine; features are not merged
                    encoded_image_features = self._encode_views(concat_images)
                    encoded_image_features = self.get_model().mm_projector(encoded_image_features)
                    index_masks = self._sketch_mask
                    self._last_index_masks = index_masks
                    self._last_num_visual_tokens = None
                elif token_method == "qrho":
                    encoded_image_features, index_masks = self.qrho(concat_images, 14)
                elif token_method == "p5c":
                    encoded_image_features, index_masks = self.p5c(concat_images, 14, depths)
                elif token_method in ("p1", "p5", "p5a", "p5q", "p5b", "p5v", "p5x", "p5s", "p5t", "p5d", "p7", "p9", "p6"):
                    encoded_image_features, index_masks = self.content_select(
                        concat_images, 14, depths, intrinsic=intrinsic, cam2world=cam2world)
                elif token_method == "p14":
                    # full sequence; layers 0..3 run on every token, then the cache is sliced
                    encoded_image_features = self._encode_views(concat_images)
                    encoded_image_features = self.get_model().mm_projector(encoded_image_features)
                    index_masks = torch.ones(encoded_image_features.shape[:2], dtype=torch.bool, device=encoded_image_features.device)
                    self._last_index_masks = index_masks
                    self._last_num_visual_tokens = None
                else:
                    # [CoVeR]
                    encoded_image_features, index_masks = self.cover(intrinsic, concat_images, 14, depths, cam2world)
                # [C2] same CoVeR set, views reversed so the last frame sits next to the question
                if getattr(self, "cover_mod", None) == "c2":
                    encoded_image_features = encoded_image_features.flip(0)
                    index_masks = index_masks.flip(0)
                self._finish_image_time()
                # [QSel] global visual index of every emitted token (raster order per view, -1 for newline)
                add_newline = "unpad" in getattr(self.config, "mm_patch_merge_type", "flat")
                image_token_vidx, off = [], 0
                for mk in torch.split(index_masks, split_sizes, dim=0):
                    mk = mk.reshape(-1)
                    vidx = torch.where(mk)[0] + off
                    off += mk.numel()
                    if getattr(self, "_p5c_ref_tokens", None) is not None:
                        vidx = torch.cat((vidx, vidx.new_full((1,), -2)))
                    if add_newline:
                        vidx = torch.cat((vidx, vidx.new_full((1,), -1)))
                    image_token_vidx.append(vidx)
                if size_map is not None:
                    # per-view sizes in the same order the masked features come out below
                    # (raster order, then one newline token per view when "unpad")
                    add_newline = "unpad" in getattr(self.config, "mm_patch_merge_type", "flat")
                    size_split = torch.split(size_map, split_sizes, dim=0)
                    mask_split = torch.split(index_masks, split_sizes, dim=0)
                    image_token_sizes = []
                    for sm, mk in zip(size_split, mask_split):
                        s_v = sm[mk]
                        if add_newline:
                            s_v = torch.cat((s_v, s_v.new_ones(1)))
                        image_token_sizes.append(s_v)

                # This is a list, each element is [num_images, patch * patch, dim]
                # rank_print(f"Concat images : {concat_images.shape}")
                encoded_image_features = torch.split(encoded_image_features, split_sizes)
                index_masks = torch.split(index_masks, split_sizes, dim=0)

                image_features = []
                for idx, image_feat in enumerate(encoded_image_features):
                    if idx in video_idx_in_batch:
                        image_features.append(self.get_2dPool(image_feat))
                    else:
                        image_features.append(image_feat)
                # image_features = self.encode_multimodals(concat_images, video_idx_in_batch, split_sizes)
                # rank_print(f"Encoded image feats : {[x.shape for x in image_features]}")
                # image_features = torch.split(image_features, split_sizes, dim=0)
                mm_patch_merge_type = getattr(self.config, "mm_patch_merge_type", "flat")
                image_aspect_ratio = getattr(self.config, "image_aspect_ratio", "square")
                mm_newline_position = getattr(self.config, "mm_newline_position", "one_token")

                if mm_patch_merge_type == "flat":
                    image_features = [x.flatten(0, 1) for x in image_features]
                    index_masks = [x.flatten(0, 1) for x in index_masks]
                    image_features = [x[m] for x, m in zip(image_features, index_masks)]

                elif mm_patch_merge_type.startswith("spatial"):
                    new_image_features = []
                    for image_idx, (image_feature, index_mask) in enumerate(zip(image_features, index_masks)):
                        # FIXME: now assume the image is square, and split to 2x2 patches
                        # num_patches = h * w, where h = w = sqrt(num_patches)
                        # currently image_feature is a tensor of shape (4, num_patches, hidden_size)
                        # we want to first unflatten it to (2, 2, h, w, hidden_size)
                        # rank0_print("At least we are reaching here")
                        # import pdb; pdb.set_trace()
                        if image_idx in video_idx_in_batch:  # video operations
                            # rank0_print("Video")
                            if mm_newline_position == "grid":
                                # Grid-wise
                                image_feature = self.add_token_per_grid(image_feature)
                                if getattr(self.config, "add_faster_video", False):
                                    faster_video_feature = self.add_token_per_grid(all_faster_video_features[image_idx])
                                    # Add a token for each frame
                                    concat_slow_fater_token = []
                                    # import pdb; pdb.set_trace()
                                    for _ in range(image_feature.shape[0]):
                                        if _ % self.config.faster_token_stride == 0:
                                            concat_slow_fater_token.append(torch.cat((image_feature[_], self.model.faster_token[None].to(image_feature.device)), dim=0))
                                        else:
                                            concat_slow_fater_token.append(torch.cat((faster_video_feature[_], self.model.faster_token[None].to(image_feature.device)), dim=0))
                                    # import pdb; pdb.set_trace()
                                    image_feature = torch.cat(concat_slow_fater_token)
                                new_image_features.append(image_feature)
                            elif mm_newline_position == "frame":
                                # Frame-wise
                                image_feature = self.add_token_per_frame(image_feature)

                                new_image_features.append(image_feature.flatten(0, 1))

                            elif mm_newline_position == "one_token":
                                # one-token
                                image_feature = image_feature.flatten(0, 1)
                                if 'unpad' in mm_patch_merge_type:
                                    image_feature = torch.cat((
                                        image_feature,
                                        self.model.image_newline[None].to(image_feature.device)
                                    ), dim=0)
                                new_image_features.append(image_feature)
                            elif mm_newline_position == "no_token":
                                new_image_features.append(image_feature.flatten(0, 1))
                            else:
                                raise ValueError(f"Unexpected mm_newline_position: {mm_newline_position}")
                        elif image_feature.shape[0] > 1:  # multi patches and multi images operations
                            # rank0_print("Single-images")
                            base_image_feature, base_index_mask = image_feature[0], index_mask[0]
                            image_feature, index_mask = image_feature[1:], index_mask[1:]
                            height = width = self.get_vision_tower().num_patches_per_side
                            assert height * width == base_image_feature.shape[0]

                            if "anyres_max" in image_aspect_ratio:
                                matched_anyres_max_num_patches = re.match(r"anyres_max_(\d+)", image_aspect_ratio)
                                if matched_anyres_max_num_patches:
                                    max_num_patches = int(matched_anyres_max_num_patches.group(1))

                            if image_aspect_ratio == "anyres" or "anyres_max" in image_aspect_ratio:
                                if hasattr(self.get_vision_tower(), "image_size"):
                                    vision_tower_image_size = self.get_vision_tower().image_size
                                else:
                                    raise ValueError("vision_tower_image_size is not found in the vision tower.")
                                try:
                                    # num_patch_width, num_patch_height = get_anyres_image_grid_shape(image_sizes[image_idx], self.config.image_grid_pinpoints, vision_tower_image_size)
                                    # image_feature = image_feature.view(num_patch_height, num_patch_width, height, width, -1)#(1,1, 27,27,3584)
                                    image_feature = image_feature.view(1, 1, height, width, -1)#(1,1, 27,27,3584)
                                    # index_mask = index_mask.view(num_patch_height, num_patch_width, height, width)
                                    index_mask = index_mask.view(1, 1, height, width)
                                except Exception as e:
                                    rank0_print(f"Error: {e}")
                                    num_patch_width, num_patch_height = 2, 2
                                # image_feature = image_feature.view(num_patch_height, num_patch_width, height, width, -1)
                                image_feature = image_feature.view(1, 1, height, width, -1)
                            else:
                                image_feature = image_feature.view(2, 2, height, width, -1)

                            if "maxpool2x2" in mm_patch_merge_type:
                                image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                                image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                                image_feature = nn.functional.max_pool2d(image_feature, 2)
                                image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                            elif "unpad" in mm_patch_merge_type and "anyres_max" in image_aspect_ratio and matched_anyres_max_num_patches:
                                unit = image_feature.shape[2]
                                image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                                image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                                # image_feature = unpad_image(image_feature, image_sizes[image_idx])
                                c, h, w = image_feature.shape
                                times = math.sqrt(h * w / (max_num_patches * unit**2))
                                if times > 1.1:
                                    image_feature = image_feature[None]
                                    image_feature = nn.functional.interpolate(image_feature, [int(h // times), int(w // times)], mode="bilinear")[0]
                                image_feature = torch.cat((image_feature, self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device)), dim=-1)
                                image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                                # Follow Vispruner/SeGPruner
                                index_mask = index_mask.permute(0, 2, 1, 3).contiguous().unsqueeze(0)
                                index_mask = index_mask.flatten(1, 2).flatten(2, 3)
                                # index_mask = unpad_image(index_mask, image_sizes[image_idx])
                                index_mask = torch.cat((
                                    index_mask,
                                    torch.ones(*index_mask.shape[:-1], 1, dtype=torch.bool).to(index_mask.device)
                                ), dim=-1)
                                index_mask = index_mask.flatten(1, 2).squeeze(0)
                                image_feature = image_feature[index_mask]

                            elif "unpad" in mm_patch_merge_type:
                                image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                                image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                                image_feature = unpad_image(image_feature, image_sizes[image_idx])
                                image_feature = torch.cat((image_feature, self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device)), dim=-1)
                                image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                                index_mask = index_mask.permute(0, 2, 1, 3).contiguous().unsqueeze(0)
                                index_mask = index_mask.flatten(1, 2).flatten(2, 3)
                                index_mask = unpad_image(index_mask, image_sizes[image_idx])
                                index_mask = torch.cat((
                                    index_mask,
                                    torch.ones(*index_mask.shape[:-1], 1, dtype=torch.bool).to(index_mask.device)
                                ), dim=-1)
                                index_mask = index_mask.flatten(1, 2).squeeze(0)
                                image_feature = image_feature[index_mask]
                            else:
                                image_feature = image_feature.permute(0, 2, 1, 3, 4).contiguous()
                                image_feature = image_feature.flatten(0, 3)
                                index_mask = index_mask.permute(0, 2, 1, 3).contiguous()
                                index_mask = index_mask.flatten(0, 3)
                                image_feature = image_feature[index_mask]

                            # if "nobase" in mm_patch_merge_type:
                            #     pass
                            # else:
                            #     image_feature = torch.cat((base_image_feature, image_feature), dim=0)
                            # new_image_features.append(image_feature)
                            if "nobase" in mm_patch_merge_type:
                                pass
                            else:
                                base_image_feature = base_image_feature[base_index_mask]
                                # image_feature = torch.cat((base_image_feature, image_feature), dim=0)
                                # image_feature = base_image_feature

                            new_image_features.append(image_feature)
                        else:  # single image operations
                            image_feature = image_feature[0]
                            index_mask = index_mask[0]
                            refs = getattr(self, "_p5c_ref_tokens", None)
                            if refs is not None:
                                ref = refs[image_idx].to(device=image_feature.device, dtype=image_feature.dtype).reshape(1, -1)
                                image_feature = torch.cat((image_feature, ref), dim=0)
                                index_mask = torch.cat((
                                    index_mask,
                                    torch.ones(1, dtype=torch.bool, device=index_mask.device),
                                ), dim=0)
                            if "unpad" in mm_patch_merge_type:
                                newline = self.model.image_newline[None].to(
                                    device=image_feature.device, dtype=image_feature.dtype, non_blocking=True
                                )
                                image_feature = torch.cat((image_feature, newline), dim=0)
                                index_mask = torch.cat((
                                    index_mask,
                                    torch.ones(1, dtype=torch.bool).to(index_mask.device)
                                ), dim=0)
                            image_feature = image_feature[index_mask]
                            new_image_features.append(image_feature)
                    image_features = new_image_features
                else:
                    raise ValueError(f"Unexpected mm_patch_merge_type: {self.config.mm_patch_merge_type}")
        else:
            image_features, index_masks = self.encode_images(images)
            image_features = image_features[index_masks].unsqueeze(0)

        # [VMerge] the size vectors must line up with the final per-view token layout
        if image_token_sizes is not None and any(
            s.shape[0] != f.shape[0] for s, f in zip(image_token_sizes, image_features)
        ):
            rank0_print("[VMerge] token-size/feature length mismatch; attention bias disabled for this sample")
            image_token_sizes = None
        if image_token_vidx is not None and (
            len(image_token_vidx) != len(image_features)
            or any(v.shape[0] != f.shape[0] for v, f in zip(image_token_vidx, image_features))
        ):
            image_token_vidx = None

        # TODO: image start / end is not implemented here to support pretraining.
        if getattr(self.config, "tune_mm_mlp_adapter", False) and getattr(self.config, "mm_use_im_start_end", False):
            raise NotImplementedError
        # rank_print(f"Total images : {len(image_features)}")

        # Let's just add dummy tensors if they do not exist,
        # it is a headache to deal with None all the time.
        # But it is not ideal, and if you have a better idea,
        # please open an issue / submit a PR, thanks.
        _labels = labels
        _position_ids = position_ids
        _attention_mask = attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
        if labels is None:
            labels = torch.full_like(input_ids, IGNORE_INDEX)

        # remove the padding using attention_mask -- FIXME
        _input_ids = input_ids
        input_ids = [cur_input_ids[cur_attention_mask] for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask)]
        labels = [cur_labels[cur_attention_mask] for cur_labels, cur_attention_mask in zip(labels, attention_mask)]

        new_input_embeds = []
        new_labels = []
        new_key_bias = []  # [CorrMerge] log(component size) per position, 0 for text
        new_vidx = []      # [QSel] global visual index per position, -1 for text/newline
        keep_pos = getattr(self, "cover_mod", None) == "c1"
        new_pos = []       # [C1] pre-pruning position ids
        cur_image_idx = 0
        # rank_print("Inserting Images embedding")
        for batch_idx, cur_input_ids in enumerate(input_ids):
            num_images = (cur_input_ids == IMAGE_TOKEN_INDEX).sum()
            # rank0_print(num_images)
            if num_images == 0:
                cur_image_features = image_features[cur_image_idx]
                target_device = self.get_model().embed_tokens.weight.device
                cur_input_embeds_1 = self.get_model().embed_tokens(cur_input_ids.to(target_device))
                cur_input_embeds = torch.cat([cur_input_embeds_1, cur_image_features[0:0]], dim=0)
                new_input_embeds.append(cur_input_embeds)
                new_labels.append(labels[batch_idx])
                new_key_bias.append(torch.zeros(cur_input_embeds.shape[0], dtype=torch.float32, device=self.device))
                new_vidx.append(torch.full((cur_input_embeds.shape[0],), -1, dtype=torch.long, device=self.device))
                if keep_pos:
                    new_pos.append(torch.arange(cur_input_embeds.shape[0], device=self.device))
                cur_image_idx += 1
                continue

            image_token_indices = [-1] + torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0].tolist() + [cur_input_ids.shape[0]]
            cur_input_ids_noim = []
            cur_labels = labels[batch_idx]
            cur_labels_noim = []
            for i in range(len(image_token_indices) - 1):
                cur_input_ids_noim.append(cur_input_ids[image_token_indices[i] + 1 : image_token_indices[i + 1]])
                cur_labels_noim.append(cur_labels[image_token_indices[i] + 1 : image_token_indices[i + 1]])
            split_sizes = [x.shape[0] for x in cur_labels_noim]
            target_device = self.get_model().embed_tokens.weight.device
            cur_input_embeds = self.get_model().embed_tokens(torch.cat(cur_input_ids_noim).to(target_device))
            cur_input_embeds_no_im = torch.split(cur_input_embeds, split_sizes, dim=0)
            cur_new_input_embeds = []
            cur_new_labels = []
            cur_new_bias = []
            cur_new_vidx = []
            cur_new_pos = []
            pos_cursor = 0

            for i in range(num_images + 1):
                n_txt = cur_input_embeds_no_im[i].shape[0]
                cur_new_input_embeds.append(cur_input_embeds_no_im[i])
                cur_new_labels.append(cur_labels_noim[i])
                cur_new_bias.append(torch.zeros(n_txt, dtype=torch.float32, device=self.device))
                cur_new_vidx.append(torch.full((n_txt,), -1, dtype=torch.long, device=self.device))
                if keep_pos:
                    cur_new_pos.append(torch.arange(pos_cursor, pos_cursor + n_txt, device=self.device))
                    pos_cursor += n_txt
                if i < num_images:
                    feat_idx = cur_image_idx if cur_image_idx < len(image_features) else cur_image_idx - 1
                    cur_image_features = image_features[feat_idx]
                    cur_image_idx += 1
                    cur_new_input_embeds.append(cur_image_features)
                    cur_new_labels.append(torch.full((cur_image_features.shape[0],), IGNORE_INDEX, device=cur_labels.device, dtype=cur_labels.dtype))
                    if image_token_sizes is not None:
                        cur_new_bias.append(torch.log(image_token_sizes[feat_idx].float()).to(self.device))
                    else:
                        cur_new_bias.append(torch.zeros(cur_image_features.shape[0], dtype=torch.float32, device=self.device))
                    if image_token_vidx is not None:
                        cur_new_vidx.append(image_token_vidx[feat_idx].to(self.device))
                    else:
                        cur_new_vidx.append(torch.full((cur_image_features.shape[0],), -1, dtype=torch.long, device=self.device))
                    if keep_pos:
                        if image_token_vidx is None:
                            raise RuntimeError("c1 needs per-token visual indices")
                        v = image_token_vidx[feat_idx].to(self.device)
                        has_nl = v.numel() > 0 and int(v[-1]) < 0
                        patches = v[:-1] if has_nl else v
                        local = patches.clamp(min=0) % 729
                        img_pos = pos_cursor + local
                        block = 730 if has_nl else 729
                        if has_nl:
                            img_pos = torch.cat((img_pos, img_pos.new_tensor([pos_cursor + 729])))
                        if img_pos.shape[0] != cur_image_features.shape[0]:
                            raise RuntimeError(
                                f"c1 position length {img_pos.shape[0]} != features {cur_image_features.shape[0]}")
                        cur_new_pos.append(img_pos.to(self.device))
                        pos_cursor += block

            cur_new_input_embeds = [x.to(self.device) for x in cur_new_input_embeds]

            # import pdb; pdb.set_trace()
            cur_new_input_embeds = torch.cat(cur_new_input_embeds)
            cur_new_labels = torch.cat(cur_new_labels)

            new_input_embeds.append(cur_new_input_embeds)
            new_labels.append(cur_new_labels)
            new_key_bias.append(torch.cat(cur_new_bias))
            new_vidx.append(torch.cat(cur_new_vidx))
            if keep_pos:
                new_pos.append(torch.cat(cur_new_pos))

        # Truncate sequences to max length as image embeddings can make the sequence longer
        tokenizer_model_max_length = getattr(self.config, "tokenizer_model_max_length", None)
        # rank_print("Finishing Inserting")

        new_input_embeds = [x[:tokenizer_model_max_length] for x, modality in zip(new_input_embeds, modalities)]
        new_labels = [x[:tokenizer_model_max_length] for x, modality in zip(new_labels, modalities)]
        new_key_bias = [x[:tokenizer_model_max_length] for x in new_key_bias]
        new_vidx = [x[:tokenizer_model_max_length] for x in new_vidx]
        if keep_pos:
            new_pos = [x[:tokenizer_model_max_length] for x in new_pos]
        # TODO: Hard code for control loss spike
        # if tokenizer_model_max_length is not None:
        #     new_input_embeds = [x[:4096] if modality != "video" else x[:tokenizer_model_max_length] for x, modality in zip(new_input_embeds, modalities)]
        #     new_labels = [x[:4096] if modality != "video" else x[:tokenizer_model_max_length] for x, modality in zip(new_labels, modalities)]

        # Combine them
        max_len = max(x.shape[0] for x in new_input_embeds)
        batch_size = len(new_input_embeds)

        new_input_embeds_padded = []
        new_labels_padded = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=new_labels[0].device)
        attention_mask = torch.zeros((batch_size, max_len), dtype=attention_mask.dtype, device=attention_mask.device)
        position_ids = torch.zeros((batch_size, max_len), dtype=position_ids.dtype, device=position_ids.device)
        key_bias_padded = torch.zeros((batch_size, max_len), dtype=torch.float32, device=self.device)
        vidx_padded = torch.full((batch_size, max_len), -1, dtype=torch.long, device=self.device)
        # rank0_print("Prepare pos id")

        for i, (cur_new_embed, cur_new_labels, cur_bias, cur_vidx) in enumerate(zip(new_input_embeds, new_labels, new_key_bias, new_vidx)):
            cur_len = cur_new_embed.shape[0]
            if getattr(self.config, "tokenizer_padding_side", "right") == "left":
                new_input_embeds_padded.append(torch.cat((torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device), cur_new_embed), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, -cur_len:] = cur_new_labels
                    attention_mask[i, -cur_len:] = True
                    if keep_pos:
                        position_ids[i, -cur_len:] = new_pos[i][:cur_len].to(position_ids.dtype)
                    else:
                        position_ids[i, -cur_len:] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
                    key_bias_padded[i, -cur_len:] = cur_bias
                    vidx_padded[i, -cur_len:] = cur_vidx
            else:
                new_input_embeds_padded.append(torch.cat((cur_new_embed, torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device)), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, :cur_len] = cur_new_labels
                    attention_mask[i, :cur_len] = True
                    if keep_pos:
                        position_ids[i, :cur_len] = new_pos[i][:cur_len].to(position_ids.dtype)
                    else:
                        position_ids[i, :cur_len] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
                    key_bias_padded[i, :cur_len] = cur_bias
                    vidx_padded[i, :cur_len] = cur_vidx

        new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)
        # [CorrMerge] additive key bias log(s), consumed by the attention pre-hook in llava_qwen.py
        self._cover_key_bias = key_bias_padded if image_token_sizes is not None else None
        # [QSel] sequence position -> global visual token index
        self._last_visual_pos_map = vidx_padded if image_token_vidx is not None else None
        # rank0_print("tokenizer padding")

        if _labels is None:
            new_labels = None
        else:
            new_labels = new_labels_padded

        if _attention_mask is None:
            attention_mask = None
        else:
            attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

        self._keep_orig_pos = keep_pos
        if _position_ids is None and not keep_pos:
            position_ids = None
        if getattr(self.config, "use_pos_skipping", False) and self.training:
            position_ids = torch.arange(new_input_embeds.size(1), device=new_input_embeds.device).unsqueeze(0).to(new_input_embeds.device)
            split_position = random.randint(0, new_input_embeds.size(1))
            left_add = random.randint(0, self.config.pos_skipping_range)
            right_add = random.randint(left_add, self.config.pos_skipping_range)
            position_ids[:, :split_position] += left_add
            position_ids[:, split_position:] += right_add
        # import pdb; pdb.set_trace()
        # rank0_print("Finish preparing")
        num_visual = self._last_num_visual_tokens if self._last_num_visual_tokens is not None else image_features[0].shape[0]
        return None, position_ids, attention_mask, past_key_values, new_input_embeds, new_labels, num_visual

    def initialize_vision_tokenizer(self, model_args, tokenizer):
        if model_args.mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))

        if model_args.mm_use_im_start_end:
            num_new_tokens = tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))

            if num_new_tokens > 0:
                input_embeddings = self.get_input_embeddings().weight.data
                output_embeddings = self.get_output_embeddings().weight.data

                input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
                output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)

                input_embeddings[-num_new_tokens:] = input_embeddings_avg
                output_embeddings[-num_new_tokens:] = output_embeddings_avg

            if model_args.tune_mm_mlp_adapter:
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = True
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False

            if model_args.pretrain_mm_mlp_adapter:
                mm_projector_weights = torch.load(model_args.pretrain_mm_mlp_adapter, map_location="cpu")
                embed_tokens_weight = mm_projector_weights["model.embed_tokens.weight"]
                assert num_new_tokens == 2
                if input_embeddings.shape == embed_tokens_weight.shape:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight[-num_new_tokens:]
                elif embed_tokens_weight.shape[0] == num_new_tokens:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight
                else:
                    raise ValueError(f"Unexpected embed_tokens_weight shape. Pretrained: {embed_tokens_weight.shape}. Current: {input_embeddings.shape}. Numer of new tokens: {num_new_tokens}.")
        elif model_args.mm_use_im_patch_token:
            if model_args.tune_mm_mlp_adapter:
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = False
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False
