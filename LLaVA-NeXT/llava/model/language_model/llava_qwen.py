#    Copyright 2024 Hao Zhang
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


from typing import List, Optional, Tuple, Union, Dict
import math
import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss

import transformers
from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig, LlamaModel, LlamaForCausalLM

from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.generation.utils import GenerateOutput

# from ...constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.constants import IMAGE_TOKEN_INDEX
from llava.model.llava_arch import LlavaMetaModel, LlavaMetaForCausalLM
from transformers import Qwen2Config, Qwen2Model, Qwen2ForCausalLM
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

NTOK_EMQ = 729  # [EMQ] patches per 384px SigLIP view (27 x 27)

# from .qwen.modeling_qwen import QWenLMHeadModel, QWenModel
# from .qwen.configuration_qwen import QWenConfig


class LlavaQwenConfig(Qwen2Config):
    model_type = "llava_qwen"


class LlavaQwenModel(LlavaMetaModel, Qwen2Model):
    config_class = LlavaQwenConfig

    def __init__(self, config: Qwen2Config):
        super(LlavaQwenModel, self).__init__(config)


def _make_key_bias_hook(owner):
    """
    [CorrMerge] Forward pre-hook for Qwen2 attention layers.

    Adds `owner._cover_key_bias` (log of merged-component size, 0 for text) to
    every key column of the additive attention mask so that a merged token
    attracts attention proportional to how many original tokens it stands for:
        softmax(q.k + log s) == s * exp(q.k) / Z
    Works with the "sdpa" and "eager" implementations, which take a float
    4D mask. flash_attention_2 takes no float bias, so the hook is a no-op there.
    """

    def hook(module, args, kwargs):
        key_bias = getattr(owner, "_cover_key_bias", None)
        if key_bias is None or "Flash" in type(module).__name__:
            return None
        hidden_states = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        attention_mask = kwargs.get("attention_mask", None)
        past_key_value = kwargs.get("past_key_value", None)
        bsz, q_len, _ = hidden_states.shape
        kv_len = q_len
        if past_key_value is not None:
            kv_len += past_key_value.get_usable_length(q_len, module.layer_idx)
        dtype, device = hidden_states.dtype, hidden_states.device

        # the same bias is needed by every layer of one forward pass -> build once
        cache = getattr(owner, "_cover_mask_cache", None)
        if cache is not None and cache[0] is key_bias and cache[1] == (q_len, kv_len, attention_mask is None):
            kb = cache[2]
        else:
            kb = torch.zeros(bsz, 1, 1, kv_len, dtype=dtype, device=device)
            n = min(key_bias.shape[1], kv_len)
            kb[:, 0, 0, :n] = key_bias[:, :n].to(dtype=dtype, device=device)
            if attention_mask is None and q_len > 1:
                causal = torch.full((q_len, kv_len), torch.finfo(dtype).min, dtype=dtype, device=device)
                causal = torch.triu(causal, diagonal=kv_len - q_len + 1)
                kb = (causal[None, None] + kb).contiguous()
            owner._cover_mask_cache = (key_bias, (q_len, kv_len, attention_mask is None), kb)

        if attention_mask is None:
            attention_mask = kb.expand(bsz, 1, q_len, kv_len)
        else:
            attention_mask = attention_mask + kb
        kwargs["attention_mask"] = attention_mask
        return args, kwargs

    return hook


class _ProbeDone(Exception):
    """Raised inside the probe pass once the last requested layer was read."""


def _paq_scores(cross, group=9):
    """HAP's prompt-grounded attention quality.

    cross is (heads, text, visual) or (text, visual). Adjacent visual tokens
    are summed in bins of `group` (9 in the paper) before the mutual information
    between the text rows and those bins. The score is that MI divided by the
    entropy of the visual marginal. A flat head scores near 0; a head that
    parks each question token on its own region scores higher.
    """
    eps = 1e-6
    if cross.dim() == 2:
        cross = cross.unsqueeze(0)
    heads, nt, nv = cross.shape
    group = int(group)
    if group > 1 and nv >= group:
        valid = (nv // group) * group
        x = cross[..., :valid].reshape(heads, nt, -1, group).sum(-1)
    else:
        x = cross
    p_vt = x / (x.sum(dim=-1, keepdim=True) + eps) / max(nt, 1)
    p_v = p_vt.sum(dim=1)
    p_t = torch.full((heads, nt), 1.0 / max(nt, 1), device=x.device, dtype=x.dtype)
    p_vt_c = p_vt.clamp_min(eps)
    denom = (p_v.unsqueeze(1) * p_t.unsqueeze(2)).clamp_min(eps)
    mi = (p_vt_c * torch.log(p_vt_c / denom)).sum(dim=(1, 2))
    p_v_c = p_v.clamp_min(eps)
    entropy = -(p_v_c * torch.log(p_v_c)).sum(dim=1)
    return mi / (entropy + eps)


def _hap_weights(scores, temp):
    """HAP's temperature softmax. Centered so a constant score stays uniform."""
    return torch.softmax((scores - scores.mean()) / float(temp), dim=0)


def _aggregate_v2t(v2t, mode):
    """Question-to-visual attention (heads, text, visual) -> one score per visual token.

    mean is the uniform head average the probe already uses. paq* reweights
    heads by PAQ (HAP_head). tophalf keeps the half of the heads with the
    largest text-to-visual mass (the SparseVLM rule shipped next to HAP).
    """
    if mode == "tophalf":
        strength = v2t.sum(dim=(1, 2))
        keep = strength.topk(max(1, v2t.shape[0] // 2)).indices
        return v2t[keep].mean(dim=(0, 1))
    group, temp = {"paq25": (9, 0.25), "paq1": (9, 1.0), "paq_g1": (1, 0.25)}[mode]
    weights = _hap_weights(_paq_scores(v2t, group), temp)
    return (weights[:, None, None] * v2t).sum(dim=0).mean(dim=0)


def _reduce_query_attention(att, mode):
    """att is (batch, heads, queries, keys). mean is the existing probe reduction."""
    if mode == "mean":
        return att.mean(dim=(1, 2))[0]
    if mode == "qmax":
        # One query token can keep a patch even when the other rows dilute it.
        return att.mean(dim=1).max(dim=1).values[0]
    if mode == "hmax":
        return att.max(dim=1).values.mean(dim=1)[0]
    raise ValueError(mode)


def _make_probe_hook(module_layer_idx, query_idx, acc, is_last, mean_layers=None, vis_idx=None, extras=None, reduce_mode="mean", parts=None):
    """
    [QSel] Forward pre-hook on one Qwen2 attention layer.  Recomputes q/k
    (with RoPE) from the layer input and accumulates into `acc[n]` the
    attention that the query rows `query_idx` pay to every key position,
    averaged over heads and query rows.
    """

    def hook(module, args, kwargs):
        h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        position_ids = kwargs.get("position_ids", None)
        bsz, n, _ = h.shape
        if position_ids is None:
            position_ids = torch.arange(n, device=h.device)[None]
        q = module.q_proj(h).view(bsz, n, module.num_heads, module.head_dim).transpose(1, 2)
        k = module.k_proj(h).view(bsz, n, module.num_key_value_heads, module.head_dim).transpose(1, 2)
        cos, sin = module.rotary_emb(k, seq_len=n)
        q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids)
        k = repeat_kv(k, module.num_key_value_groups)
        qq = q[:, :, query_idx].float()                                     # (B,H,Q,d)
        att = torch.matmul(qq, k.float().transpose(-1, -2)) / math.sqrt(module.head_dim)  # (B,H,Q,n)
        key_pos = torch.arange(n, device=h.device)
        causal = key_pos[None, :] > query_idx[:, None]                      # (Q,n)
        att = att.masked_fill(causal[None, None], float("-inf")).softmax(-1)
        if mean_layers is None or module_layer_idx in mean_layers:
            if parts is None:
                acc.add_(_reduce_query_attention(att, reduce_mode))
            else:
                headed = att.mean(dim=1)[0]
                q_rows = parts.get("q")
                s_rows = parts.get("s")
                if q_rows is not None and bool(q_rows.any()):
                    acc.add_(headed[q_rows].mean(dim=0))
                if s_rows is not None and bool(s_rows.any()):
                    parts["acc_s"].add_(headed[s_rows].mean(dim=0))
        if extras is not None and vis_idx is not None and vis_idx.numel() > 0:
            v2t = att[0][:, :, vis_idx]
            if module_layer_idx == extras["primary"]:
                for mode in extras["modes"]:
                    if mode in ("mean", "layerpaq"):
                        continue
                    extras["vis"][mode] = _aggregate_v2t(v2t, mode)
            if module_layer_idx in extras["layer_ids"]:
                averaged = v2t.mean(dim=0)
                extras["layer_maps"].append(averaged)
                extras["layer_paq"].append(_paq_scores(averaged, 9))
        if is_last:
            raise _ProbeDone()

    return hook


class LlavaQwenForCausalLM(Qwen2ForCausalLM, LlavaMetaForCausalLM):
    config_class = LlavaQwenConfig

    def __init__(self, config, visual_token_num=None, voxel_ratio=0.4, token_method="cover"):
        Qwen2ForCausalLM.__init__(self, config)
        config.model_type = "llava_qwen"
        config.rope_scaling = None

        self.model = LlavaQwenModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # [CoVeR]
        self.visual_token_num = visual_token_num
        self.voxel_ratio = voxel_ratio

        # [CorrMerge] "cover" = CoVeR voxel/FPS pruning, "merge" = correspondence merging
        self.token_method = token_method
        self._cover_key_bias = None
        self._cover_mask_cache = None
        self._last_num_visual_tokens = None
        for layer in self.model.layers:
            layer.self_attn.register_forward_pre_hook(_make_key_bias_hook(self), with_kwargs=True)

        # Initialize weights and apply final processing
        self.post_init()

    def get_model(self):
        return self.model

    def get_visual_token_num(self):
        return self.visual_token_num

    def get_voxel_ratio(self):
        return self.voxel_ratio

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        return_dict: Optional[bool] = None,
        modalities: Optional[List[str]] = ["image"],
        dpo_forward: Optional[bool] = False,
        cache_position=None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        if inputs_embeds is None:
            (input_ids, position_ids, attention_mask, past_key_values, inputs_embeds, labels) = self.prepare_inputs_labels_for_multimodal(input_ids, position_ids, attention_mask, past_key_values, labels, images, modalities, image_sizes)

        if dpo_forward:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )

            hidden_states = outputs[0]
            logits = self.lm_head(hidden_states)
            return logits, labels

        else:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )

    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        image_sizes: Optional[torch.Tensor] = None,
        modalities: Optional[List[str]] = ["image"],
        depths: Optional[torch.Tensor] = None,
        poses: Optional[torch.Tensor] = None,
        intrinsic: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")

        # [CorrMerge] no stale bias from a previous sample
        self._cover_key_bias = None
        self._cover_mask_cache = None
        self._keep_orig_pos = False
        self._orig_pos_next = None
        self._select_ms = 0.0
        self._p14_shallow_ms = 0.0
        # [QSel] pass 1: full-token probe -> per-token question attention; pass 2 reuses vision features
        self._qsel_scores = None
        self._qsel_scores_b = None
        self._reuse_vt = False
        if images is not None and getattr(self, "token_method", None) == "qrho":
            return self._qrho_generate(
                inputs, position_ids, attention_mask, images, modalities, image_sizes,
                depths, poses, intrinsic, int(kwargs.get("max_new_tokens") or 128))
        if images is not None and getattr(self, "token_method", None) == "p5c":
            return self._p5c_generate(
                inputs, position_ids, attention_mask, images, modalities, image_sizes,
                depths, poses, intrinsic, int(kwargs.get("max_new_tokens") or 128))
        if images is not None and getattr(self, "token_method", None) == "emq":
            return self._emq_generate(inputs, images, depths, poses, intrinsic, kwargs)
        needs_probe = getattr(self, "token_method", "cover") in ("qsel", "p5s", "p5t") or (
            getattr(self, "token_method", "cover") == "scover" and getattr(self, "sal_type", "vattn") == "qattn")
        if images is not None and needs_probe:
            saved = getattr(self, "_probe_saved", None)
            if getattr(self, "reuse_probe", False) and saved is not None:
                # same question, same scene: a test driver compares cutoff rules on one probe
                bank = getattr(self, "_qsel_score_bank", None)
                mode = getattr(self, "head_agg", "mean")
                if bank is not None and mode in bank:
                    self._qsel_scores = bank[mode]
                    self._qsel_newline_attn = saved[1]
                else:
                    self._qsel_scores, self._qsel_newline_attn = saved
                self._t_image = 0.0
            else:
                self._qsel_scores = self._qsel_probe(inputs, position_ids, attention_mask, images, modalities, image_sizes, depths, poses, intrinsic)
                self._probe_saved = (self._qsel_scores, getattr(self, "_qsel_newline_attn", None))
            self._reuse_vt = True
        if images is not None and getattr(self, "token_method", "cover") == "sketch":
            self._sketch_select(inputs, images, modalities, image_sizes, depths, poses, intrinsic)

        if images is not None:
            (
                inputs,
                position_ids,
                attention_mask,
                _,
                inputs_embeds,
                _,
                visual_token_num,
            ) = self.prepare_inputs_labels_for_multimodal(
                inputs,
                position_ids,
                attention_mask,
                None,
                None,
                images,
                modalities,
                image_sizes=image_sizes,
                depths=depths,
                cam2world=poses,
                intrinsic=intrinsic,
            )
        else:
            inputs_embeds = self.get_model().embed_tokens(inputs)
            visual_token_num = 0

        # [C1] gapped position ids can exceed the packed length. Flash grows the
        # RoPE cache from the last id; extend it here so every layer can index it.
        if getattr(self, "_keep_orig_pos", False) and position_ids is not None:
            need = int(position_ids.max()) + int(kwargs.get("max_new_tokens") or 128) + 8
            rotary = self.model.layers[0].self_attn.rotary_emb
            if need > rotary.max_seq_len_cached:
                for layer in self.model.layers:
                    layer.self_attn.rotary_emb._set_cos_sin_cache(
                        need, device=position_ids.device, dtype=rotary.cos_cached.dtype)

        if images is not None and getattr(self, "token_method", None) == "p14":
            out, visual_token_num = self._p14_generate(
                inputs_embeds, attention_mask, int(kwargs.get("max_new_tokens") or 128))
            self._reuse_vt = False
            return out, visual_token_num

        out = super().generate(position_ids=position_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, **kwargs)
        self._reuse_vt = False
        return out, visual_token_num

    # ------------------------------------------------------------------ [EMQ]
    def _emq_cfg(self):
        return dict(
            variant=getattr(self, "emq_variant", "wem"),
            lam=float(getattr(self, "emq_lam", 1.0)),
            voxel=float(getattr(self, "emq_voxel", 0.10)),
            T=int(getattr(self, "emq_T", 10)),
            pool_mult=float(getattr(self, "emq_pool_mult", 2.0)),
            pool_min=int(getattr(self, "emq_pool_min", 2048)),
            layers=tuple(getattr(self, "emq_layers", (20,))),
            query=getattr(self, "emq_query", "all"),
            sigma=float(getattr(self, "emq_sigma", 0.5)),
            eta=float(getattr(self, "emq_eta", 0.5)),
            floor=float(getattr(self, "emq_floor", 0.1)),
            gamma=float(getattr(self, "emq_gamma", 1.0)),
            fill=bool(getattr(self, "emq_fill", True)),
        )

    def _emq_blocks(self, proj, mask):
        nl = self.model.image_newline[None].to(device=proj.device, dtype=proj.dtype)
        out = []
        for v in range(proj.shape[0]):
            out.append(proj[v, torch.where(mask[v])[0]])
            out.append(nl)
        return torch.cat(out, 0)

    @torch.no_grad()
    def _emq_probe(self, cache, s, suffix, layers, query):
        """Question tokens over a cached prefix up to max(layers); attention on the s prefix slots."""
        m = suffix.shape[0]
        acc = torch.zeros(s, device=suffix.device, dtype=torch.float32)
        deepest = max(layers)
        rows = torch.arange(m, device=suffix.device) if query == "all" else torch.tensor([m - 1], device=suffix.device)

        def make(li):
            def hook(module, args, kwargs):
                h = kwargs["hidden_states"]
                pos = kwargs["position_ids"]
                pkv = kwargs["past_key_value"]
                H, KVH, HD = module.num_heads, module.num_key_value_heads, module.head_dim
                q = module.q_proj(h).view(1, m, H, HD).transpose(1, 2)
                k = module.k_proj(h).view(1, m, KVH, HD).transpose(1, 2)
                cos, sin = module.rotary_emb(k, seq_len=s + m)
                q, k = apply_rotary_pos_emb(q, k, cos, sin, pos)
                kall = repeat_kv(torch.cat([pkv.key_cache[li][:, :, :s], k], 2), H // KVH)
                att = torch.matmul(q[:, :, rows].float(), kall.float().transpose(-1, -2)) / math.sqrt(HD)
                kpos = torch.arange(s + m, device=h.device)[None, :]
                att = att.masked_fill((kpos > (rows[:, None] + s))[None, None], float("-inf")).softmax(-1)
                acc.add_(att[0].mean(0).mean(0)[:s])
                if li == deepest:
                    raise _ProbeDone()
            return hook

        hs = [self.model.layers[li].self_attn.register_forward_pre_hook(make(li), with_kwargs=True) for li in layers]
        try:
            pos = torch.arange(s, s + m, device=suffix.device)[None]
            self.model(inputs_embeds=suffix[None], past_key_values=cache, position_ids=pos, use_cache=True)
        except _ProbeDone:
            pass
        finally:
            for hd in hs:
                hd.remove()
            for li in range(len(cache.key_cache)):
                cache.key_cache[li] = cache.key_cache[li][:, :, :s]
                cache.value_cache[li] = cache.value_cache[li][:, :, :s]
            cache._seen_tokens = s
        return acc / len(layers)

    @torch.no_grad()
    def _emq_generate(self, inputs, images, depths, poses, intrinsic, gen_kwargs):
        """[EMQ] e-means quantization (+ cached question probe). See llava/model/emq.py."""
        import time
        from transformers.cache_utils import DynamicCache
        from llava.model import emq

        cfg = self._emq_cfg()
        K = int(self.get_visual_token_num())
        dev = self.device
        if isinstance(images, list):
            images_t = torch.stack([x if x.ndim == 3 else x[0] for x in images], 0)
        else:
            images_t = images
        images_t = images_t.to(device=dev, dtype=self.dtype)
        V = images_t.shape[0]
        ids = inputs[0]
        img_pos = torch.where(ids == IMAGE_TOKEN_INDEX)[0]
        embed = self.get_model().embed_tokens
        t0 = embed(ids[: int(img_pos[0])].to(dev))
        t1 = embed(ids[int(img_pos[-1]) + 1:].to(dev))

        torch.cuda.synchronize()
        t_start = time.perf_counter()
        use_cache = bool(getattr(self, "emq_cache_scene", True)) and getattr(self, "scene_key", None)
        key = (getattr(self, "scene_key", None), tuple(images_t.shape), K, tuple(sorted(cfg.items())),
               tuple(ids[: int(img_pos[0])].tolist()))
        slot = getattr(self, "_emq_scene", None)
        hit = use_cache and slot is not None and slot["key"] == key
        if not hit:
            tower = self.get_model().get_vision_tower()
            vt = tower(images_t)
            proj = self.get_model().mm_projector(vt)
            xyz, valid, _ = emq.patch_geometry(self.compute_projection, images_t, depths, poses, intrinsic,
                                                fill=cfg["fill"])
            space = emq.scene_space(vt, xyz, valid, lam=cfg["lam"], voxel=cfg["voxel"])
            slot = dict(key=key, proj=proj, space=space, V=V)
            if cfg["variant"] == "emq0":
                gidx, _, _ = emq.quantize(space, K, space["wcov"], T=cfg["T"])
                slot["mask"] = emq.mask_from(gidx, V, dev)
            else:
                P = max(cfg["pool_min"], int(round(cfg["pool_mult"] * K)))
                pg, plabels, preps = emq.quantize(space, P, space["wcov"], T=cfg["T"])
                pmask = emq.mask_from(pg, V, dev)
                pre = torch.cat([t0, self._emq_blocks(proj, pmask)], 0)
                cache = DynamicCache()
                self.model(inputs_embeds=pre[None], past_key_values=cache, use_cache=True)
                # prefix slot of every pool token, in the same order as pg
                order = torch.where(pmask.reshape(-1))[0]           # raster order of the blocks
                slot_of = torch.full((V * NTOK_EMQ,), -1, dtype=torch.long, device=dev)
                view = order // NTOK_EMQ
                slot_of[order] = t0.shape[0] + torch.arange(order.numel(), device=dev) + view  # + one newline per earlier view
                slot.update(cache=cache, s=pre.shape[0], pg=pg, plabels=plabels, preps=preps, slot_of=slot_of)
            if use_cache:
                self._emq_scene = slot
        torch.cuda.synchronize()
        t_scene = time.perf_counter() - t_start

        t_sel0 = time.perf_counter()
        if cfg["variant"] == "emq0":
            mask = slot["mask"]
        else:
            att = self._emq_probe(slot["cache"], slot["s"], t1, list(cfg["layers"]), cfg["query"])
            score_pool = att[slot["slot_of"][slot["pg"]]]
            space = slot["space"]
            if cfg["variant"] == "top":
                gl = slot["pg"][score_pool.topk(min(K, score_pool.numel())).indices]
            else:
                w, _ = emq.relevance_weights(space, slot["plabels"], slot["preps"], score_pool,
                                             sigma=cfg["sigma"], eta=cfg["eta"], floor=cfg["floor"],
                                             gamma=cfg["gamma"])
                gl, _, _ = emq.quantize(space, K, w, T=cfg["T"])
            mask = emq.mask_from(gl, V, dev)
        torch.cuda.synchronize()
        self._select_ms = (time.perf_counter() - t_sel0) * 1000.0
        self._t_image = 0.0 if hit else t_scene
        self._last_index_masks = mask
        self._last_num_visual_tokens = None
        self._cover_key_bias = None
        self._keep_orig_pos = False
        emb = torch.cat([t0, self._emq_blocks(slot["proj"], mask), t1], 0)[None]
        out = super().generate(position_ids=None, attention_mask=None, inputs_embeds=emb, **gen_kwargs)
        return out, int(mask.sum())

    @torch.no_grad()
    def _p14_generate(self, inputs_embeds, attention_mask, max_new_tokens):
        """Run 4 decoder layers on every token, keep K visual tokens, finish the same forward.

        Early-layer keys are already rotated, so the kept tokens retain the
        position ids they had in the full sequence. Text tokens and the
        per-view newline stay. The returned ids are only the newly generated
        tokens, matching ``generate``.
        """
        import time
        from transformers.cache_utils import DynamicCache
        from llava.model.content_prune import feature_medoids, quotas

        n_shallow = int(getattr(self, "p14_layers", 4))
        if attention_mask is not None:
            real = int(attention_mask[0].sum())
            inputs_embeds = inputs_embeds[:, :real]
        pos_map = self._last_visual_pos_map
        if pos_map is None:
            raise RuntimeError("p14 needs the visual position map")
        pos_map = pos_map[0, : inputs_embeds.shape[1]]
        device = inputs_embeds.device
        seqlen = inputs_embeds.shape[1]
        position_ids = torch.arange(seqlen, device=device).view(1, seqlen)
        cache = DynamicCache()
        hidden = inputs_embeds
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for layer in self.model.layers[:n_shallow]:
            hidden = layer(
                hidden, attention_mask=None, position_ids=position_ids,
                past_key_value=cache, use_cache=True,
            )[0]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._p14_shallow_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        vis_pos = torch.where(pos_map >= 0)[0]
        vidx = pos_map[vis_pos]
        view = vidx // 729
        n_views = int(view.max()) + 1 if view.numel() else 0
        K = int(self.get_visual_token_num())
        caps = [int((view == b).sum()) for b in range(n_views)]
        qs = quotas(K, caps)
        h = hidden[0]
        picked = []
        ones = None
        for b in range(n_views):
            sel = torch.where(view == b)[0]
            if ones is None or ones.numel() != sel.numel():
                ones = torch.ones(sel.numel(), dtype=torch.bool, device=device)
            anchors = feature_medoids(h[vis_pos[sel]], qs[b], ones[: sel.numel()])
            picked.append(vis_pos[sel[anchors]])
        vis_keep = torch.cat(picked) if picked else vis_pos[:0]
        non = torch.where(pos_map < 0)[0]
        keep = torch.sort(torch.cat([non, vis_keep])).values
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._select_ms = (time.perf_counter() - t1) * 1000.0
        self._last_num_visual_tokens = int(vis_keep.numel())
        self._content_info = {"quotas": qs, "kept": int(vis_keep.numel()), "shallow_layers": n_shallow}

        hidden = hidden.index_select(1, keep)
        position_ids = position_ids.index_select(1, keep)
        for i in range(n_shallow):
            cache.key_cache[i] = cache.key_cache[i].index_select(-2, keep).contiguous()
            cache.value_cache[i] = cache.value_cache[i].index_select(-2, keep).contiguous()
        cache._seen_tokens = int(keep.numel())

        for layer in self.model.layers[n_shallow:]:
            hidden = layer(
                hidden, attention_mask=None, position_ids=position_ids,
                past_key_value=cache, use_cache=True,
            )[0]
        hidden = self.model.norm(hidden)
        next_id = self.lm_head(hidden[:, -1, :]).argmax(-1)
        eos = self.config.eos_token_id
        eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
        pos_next = int(position_ids[0, -1]) + 1
        generated = []
        for _ in range(max_new_tokens):
            generated.append(next_id)
            if int(next_id[0]) in eos_ids or len(generated) >= max_new_tokens:
                break
            emb = self.model.embed_tokens(next_id.view(1, 1))
            pos = torch.tensor([[pos_next]], device=device)
            step = emb
            for layer in self.model.layers:
                step = layer(
                    step, attention_mask=None, position_ids=pos,
                    past_key_value=cache, use_cache=True,
                )[0]
            step = self.model.norm(step)
            next_id = self.lm_head(step[:, -1, :]).argmax(-1)
            pos_next += 1
        return torch.stack(generated, dim=1), int(vis_keep.numel())

    @torch.no_grad()
    def _p5t_generate(self, inputs, position_ids, attention_mask, images, modalities, image_sizes, depths, poses, intrinsic, max_new_tokens):
        """One forward. Score the scene pool at layer L, cut, finish that same forward.

        There is no second pass. Layers after L, and the decoder, see only the
        kept tokens. L is qsel_layers; the kept set is the p5t cutoff (mass95
        by default in the eval command).
        """
        import time
        from transformers.cache_utils import DynamicCache

        layers = list(getattr(self, "qsel_layers", None) or [4])
        cut = max(layers)
        self._qsel_scores = None
        _, pos_ids, attn_mask, _, inputs_embeds, _, _ = self.prepare_inputs_labels_for_multimodal(
            inputs, position_ids, attention_mask, None, None, images, modalities,
            image_sizes=image_sizes, depths=depths, cam2world=poses, intrinsic=intrinsic,
        )
        if attn_mask is not None:
            real = int(attn_mask[0].sum())
            inputs_embeds = inputs_embeds[:, :real]
            if pos_ids is not None:
                pos_ids = pos_ids[:, :real]
        pos_map = self._last_visual_pos_map
        if pos_map is None:
            raise RuntimeError("p5t needs the visual position map")
        pos_map = pos_map[0, : inputs_embeds.shape[1]]
        device = inputs_embeds.device
        seqlen = inputs_embeds.shape[1]
        if pos_ids is None:
            pos_ids = torch.arange(seqlen, device=device).view(1, seqlen)

        is_vis = pos_map >= 0
        vis_pos = torch.where(is_vis)[0]
        if vis_pos.numel() == 0:
            raise RuntimeError("p5t found no visual tokens")
        last_vis = int(vis_pos.max())
        query_idx = torch.arange(last_vis + 1, seqlen, device=device)
        try:
            q_pos = self._sketch_question_positions(inputs)
            per_view = self._last_index_masks.sum(1).tolist()
            q_exp, _ = self._sketch_expand(inputs, q_pos, per_view)
            picked = torch.tensor(q_exp, device=device, dtype=torch.long)
            picked = picked[(picked > last_vis) & (picked < seqlen)]
            if picked.numel() > 0:
                query_idx = picked
        except RuntimeError:
            pass

        need = int(pos_ids.max()) + max_new_tokens + 8
        rotary = self.model.layers[0].self_attn.rotary_emb
        if need > rotary.max_seq_len_cached:
            for layer in self.model.layers:
                layer.self_attn.rotary_emb._set_cos_sin_cache(
                    need, device=device, dtype=rotary.cos_cached.dtype)

        acc = torch.zeros(seqlen, dtype=torch.float32, device=device)
        handles = []
        for li in layers:
            handles.append(self.model.layers[li].self_attn.register_forward_pre_hook(
                _make_probe_hook(li, query_idx, acc, is_last=False), with_kwargs=True))
        cache = DynamicCache()
        hidden = inputs_embeds
        try:
            for layer in self.model.layers[: cut + 1]:
                hidden = layer(
                    hidden, attention_mask=None, position_ids=pos_ids,
                    past_key_value=cache, use_cache=True,
                )[0]
        finally:
            for hd in handles:
                hd.remove()

        flat = pos_map[vis_pos]
        sc = acc[vis_pos] / len(layers)
        N = int(self._last_index_masks.shape[1])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        local = self._p5t_cut(sc, flat, N)
        if local.numel() == 0:
            local = torch.arange(sc.numel(), device=device)
        keep_vis = vis_pos[local]
        keep_other = torch.where(~is_vis)[0]
        keep = torch.sort(torch.cat([keep_vis, keep_other])).values
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._select_ms = (time.perf_counter() - t0) * 1000.0
        self._last_num_visual_tokens = int(keep_vis.numel())
        info = dict(getattr(self, "_content_info", None) or {})
        info["pool"] = int(vis_pos.numel())
        info["kept"] = int(keep_vis.numel())
        self._content_info = info

        hidden = hidden.index_select(1, keep)
        pos_ids = pos_ids.index_select(1, keep)
        for i in range(cut + 1):
            cache.key_cache[i] = cache.key_cache[i].index_select(-2, keep).contiguous()
            cache.value_cache[i] = cache.value_cache[i].index_select(-2, keep).contiguous()
        cache._seen_tokens = int(keep.numel())

        for layer in self.model.layers[cut + 1:]:
            hidden = layer(
                hidden, attention_mask=None, position_ids=pos_ids,
                past_key_value=cache, use_cache=True,
            )[0]
        hidden = self.model.norm(hidden)
        next_id = self.lm_head(hidden[:, -1, :]).argmax(-1)
        eos = self.config.eos_token_id
        eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
        pos_next = int(pos_ids[0, -1]) + 1
        generated = []
        for _ in range(max_new_tokens):
            generated.append(next_id)
            if int(next_id[0]) in eos_ids or len(generated) >= max_new_tokens:
                break
            emb = self.model.embed_tokens(next_id.view(1, 1))
            pos = torch.tensor([[pos_next]], device=device)
            step = emb
            for layer in self.model.layers:
                step = layer(
                    step, attention_mask=None, position_ids=pos,
                    past_key_value=cache, use_cache=True,
                )[0]
            step = self.model.norm(step)
            next_id = self.lm_head(step[:, -1, :]).argmax(-1)
            pos_next += 1
        return torch.stack(generated, dim=1), int(keep_vis.numel())

    @torch.no_grad()
    def _qrho_generate(self, inputs, position_ids, attention_mask, images, modalities, image_sizes, depths, poses, intrinsic, max_new_tokens):
        """Score every patch at layer L, keep the rho prefix, finish the same forward.

        The cutoff is the shortest prefix of above-median question attention
        that covers rho. There is no token count. Layers after L, and the
        decoder, only see the kept tokens. Their hidden state entering layer
        L+1 was computed while every patch was still present.
        """
        import time
        from transformers.cache_utils import DynamicCache
        from llava.model.content_prune import attention_excess, mass_keep

        layers = list(getattr(self, "qsel_layers", None) or [20])
        cut = max(layers)
        _, pos_ids, attn_mask, _, inputs_embeds, _, _ = self.prepare_inputs_labels_for_multimodal(
            inputs, position_ids, attention_mask, None, None, images, modalities,
            image_sizes=image_sizes, depths=depths, cam2world=poses, intrinsic=intrinsic,
        )
        if attn_mask is not None:
            real = int(attn_mask[0].sum())
            inputs_embeds = inputs_embeds[:, :real]
            if pos_ids is not None:
                pos_ids = pos_ids[:, :real]
        pos_map = self._last_visual_pos_map
        if pos_map is None:
            raise RuntimeError("qrho needs the visual position map")
        pos_map = pos_map[0, : inputs_embeds.shape[1]]
        device = inputs_embeds.device
        seqlen = inputs_embeds.shape[1]
        if pos_ids is None:
            pos_ids = torch.arange(seqlen, device=device).view(1, seqlen)

        is_vis = pos_map >= 0
        vis_pos = torch.where(is_vis)[0]
        if vis_pos.numel() == 0:
            raise RuntimeError("qrho found no visual tokens")
        last_vis = int(vis_pos.max())
        query_idx = torch.arange(last_vis + 1, seqlen, device=device)
        try:
            q_pos = self._sketch_question_positions(inputs)
            per_view = self._last_index_masks.sum(1).tolist()
            q_exp, _ = self._sketch_expand(inputs, q_pos, per_view)
            picked = torch.tensor(q_exp, device=device, dtype=torch.long)
            picked = picked[(picked > last_vis) & (picked < seqlen)]
            if picked.numel() > 0:
                query_idx = picked
        except RuntimeError:
            pass

        need = int(pos_ids.max()) + max_new_tokens + 8
        rotary = self.model.layers[0].self_attn.rotary_emb
        if need > rotary.max_seq_len_cached:
            for layer in self.model.layers:
                layer.self_attn.rotary_emb._set_cos_sin_cache(
                    need, device=device, dtype=rotary.cos_cached.dtype)

        acc = torch.zeros(seqlen, dtype=torch.float32, device=device)
        handles = []
        for li in layers:
            handles.append(self.model.layers[li].self_attn.register_forward_pre_hook(
                _make_probe_hook(li, query_idx, acc, is_last=False), with_kwargs=True))
        cache = DynamicCache()
        hidden = inputs_embeds
        try:
            for layer in self.model.layers[: cut + 1]:
                hidden = layer(
                    hidden, attention_mask=None, position_ids=pos_ids,
                    past_key_value=cache, use_cache=True,
                )[0]
        finally:
            for hd in handles:
                hd.remove()

        n_vis = int(self._last_index_masks.numel())
        scores = torch.zeros(n_vis, dtype=torch.float32, device=device)
        scores[pos_map[is_vis]] = acc[is_vis] / len(layers)
        rho = float(getattr(self, "rho", 0.9))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        kept_idx, k = mass_keep(attention_excess(scores), rho)
        chosen = torch.zeros(n_vis, dtype=torch.bool, device=device)
        chosen[kept_idx] = True
        keep_vis = vis_pos[chosen[pos_map[vis_pos]]]
        keep_other = torch.where(~is_vis)[0]
        keep = torch.sort(torch.cat([keep_vis, keep_other])).values
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._select_ms = (time.perf_counter() - t0) * 1000.0
        self._last_num_visual_tokens = int(k)
        self._content_info = {"kept": int(k), "rho": rho}

        hidden = hidden.index_select(1, keep)
        pos_ids = pos_ids.index_select(1, keep)
        for i in range(cut + 1):
            cache.key_cache[i] = cache.key_cache[i].index_select(-2, keep).contiguous()
            cache.value_cache[i] = cache.value_cache[i].index_select(-2, keep).contiguous()
        cache._seen_tokens = int(keep.numel())

        for layer in self.model.layers[cut + 1:]:
            hidden = layer(
                hidden, attention_mask=None, position_ids=pos_ids,
                past_key_value=cache, use_cache=True,
            )[0]
        hidden = self.model.norm(hidden)
        next_id = self.lm_head(hidden[:, -1, :]).argmax(-1)
        eos = self.config.eos_token_id
        eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
        pos_next = int(pos_ids[0, -1]) + 1
        generated = []
        for _ in range(max_new_tokens):
            generated.append(next_id)
            if int(next_id[0]) in eos_ids or len(generated) >= max_new_tokens:
                break
            emb = self.model.embed_tokens(next_id.view(1, 1))
            pos = torch.tensor([[pos_next]], device=device)
            step = emb
            for layer in self.model.layers:
                step = layer(
                    step, attention_mask=None, position_ids=pos,
                    past_key_value=cache, use_cache=True,
                )[0]
            step = self.model.norm(step)
            next_id = self.lm_head(step[:, -1, :]).argmax(-1)
            pos_next += 1
        return torch.stack(generated, dim=1), int(k)

    @torch.no_grad()
    def _p5c_generate(self, inputs, position_ids, attention_mask, images, modalities, image_sizes, depths, poses, intrinsic, max_new_tokens):
        """One forward. At layer L, keep components that match their view's reference.

        Lower-layer caches stay at the full sequence. Later layers, and the
        decoder, run only on the kept tokens and keep the original position ids.
        A component is kept when its strongest question attention is at least
        lambda_q times the question's mean attention to that view's register.
        If none qualify, every component is kept.
        """
        from transformers.cache_utils import DynamicCache

        cut = max(list(getattr(self, "qsel_layers", None) or [20]))
        _, pos_ids, attn_mask, _, inputs_embeds, _, _ = self.prepare_inputs_labels_for_multimodal(
            inputs, position_ids, attention_mask, None, None, images, modalities,
            image_sizes=image_sizes, depths=depths, cam2world=poses, intrinsic=intrinsic,
        )
        if attn_mask is not None:
            real = int(attn_mask[0].sum())
            inputs_embeds = inputs_embeds[:, :real]
            if pos_ids is not None:
                pos_ids = pos_ids[:, :real]
        pos_map = self._last_visual_pos_map
        if pos_map is None:
            raise RuntimeError("p5c needs the visual position map")
        pos_map = pos_map[0, : inputs_embeds.shape[1]]
        device = inputs_embeds.device
        seqlen = inputs_embeds.shape[1]
        if pos_ids is None:
            pos_ids = torch.arange(seqlen, device=device).view(1, seqlen)
        next_position = int(pos_ids[0, -1]) + 1

        is_comp = pos_map >= 0
        is_ref = pos_map == -2
        comp_pos = torch.where(is_comp)[0]
        ref_pos = torch.where(is_ref)[0]
        if comp_pos.numel() == 0 or ref_pos.numel() == 0:
            raise RuntimeError("p5c found no components or no reference tokens")
        last_vis = int(torch.maximum(comp_pos.max(), ref_pos.max()))
        query_idx = torch.arange(last_vis + 1, seqlen, device=device)
        try:
            q_pos = self._sketch_question_positions(inputs)
            per_view = (self._last_index_masks.sum(1) + 1).tolist()
            q_exp, _ = self._sketch_expand(inputs, q_pos, per_view)
            picked = torch.tensor(q_exp, device=device, dtype=torch.long)
            picked = picked[(picked > last_vis) & (picked < seqlen)]
            if picked.numel() > 0:
                query_idx = picked
        except RuntimeError:
            pass
        if query_idx.numel() == 0:
            query_idx = torch.arange(last_vis + 1, seqlen, device=device)

        need = max(next_position, int(pos_ids.max())) + max_new_tokens + 8
        rotary = self.model.layers[0].self_attn.rotary_emb
        if need > rotary.max_seq_len_cached:
            for layer in self.model.layers:
                layer.self_attn.rotary_emb._set_cos_sin_cache(
                    need, device=device, dtype=rotary.cos_cached.dtype)

        held = {}

        def hook(module, args, kwargs):
            h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            position_ids_h = kwargs.get("position_ids", None)
            bsz, n, _ = h.shape
            if position_ids_h is None:
                position_ids_h = torch.arange(n, device=h.device)[None]
            q = module.q_proj(h).view(bsz, n, module.num_heads, module.head_dim).transpose(1, 2)
            k = module.k_proj(h).view(bsz, n, module.num_key_value_heads, module.head_dim).transpose(1, 2)
            cos, sin = module.rotary_emb(k, seq_len=n)
            q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids_h)
            k = repeat_kv(k, module.num_key_value_groups)
            qq = q[:, :, query_idx].float()
            att = torch.matmul(qq, k.float().transpose(-1, -2)) / math.sqrt(module.head_dim)
            key_pos = torch.arange(n, device=h.device)
            causal = key_pos[None, :] > query_idx[:, None]
            att = att.masked_fill(causal[None, None], float("-inf")).softmax(-1)
            held["mq"] = att.mean(dim=1)[0]

        handle = self.model.layers[cut].self_attn.register_forward_pre_hook(hook, with_kwargs=True)
        cache = DynamicCache()
        hidden = inputs_embeds
        try:
            for layer in self.model.layers[: cut + 1]:
                hidden = layer(
                    hidden, attention_mask=None, position_ids=pos_ids,
                    past_key_value=cache, use_cache=True,
                )[0]
        finally:
            handle.remove()
        if "mq" not in held:
            raise RuntimeError("p5c did not read question attention")
        mq = held["mq"]
        n_patch = int(self._last_index_masks.shape[-1])
        s = mq.max(dim=0).values
        b_mean = mq.mean(dim=0)
        view = pos_map[comp_pos] // n_patch
        if int(view.max()) >= ref_pos.numel():
            raise RuntimeError("p5c is missing a reference for one of the views")
        lam_q = float(getattr(self, "lambda_q", 1.0))
        passed = s[comp_pos] >= lam_q * b_mean[ref_pos[view]]
        fallback = not bool(passed.any())
        if fallback:
            passed = torch.ones_like(passed)
            n_fb = int(getattr(self, "_p5c_fallbacks", 0)) + 1
            self._p5c_fallbacks = n_fb
            print(f"p5c: no component reached lambda_q times its view reference; keeping all components (fallback {n_fb})")
        drop = torch.zeros(seqlen, dtype=torch.bool, device=device)
        drop[comp_pos[~passed]] = True
        keep = torch.where(~drop)[0]
        n_image = int(comp_pos.numel())
        n_answer = int(passed.sum())
        self._p5c_n_image = n_image
        self._last_num_visual_tokens = n_answer
        info = dict(getattr(self, "_content_info", None) or {})
        info.update({"n_image": n_image, "n_answer": n_answer, "lambda_q": lam_q, "fallback": fallback})
        self._content_info = info

        hidden = hidden.index_select(1, keep)
        pos_ids = pos_ids.index_select(1, keep)
        for layer in self.model.layers[cut + 1:]:
            hidden = layer(
                hidden, attention_mask=None, position_ids=pos_ids,
                past_key_value=cache, use_cache=True,
            )[0]
        hidden = self.model.norm(hidden)
        next_id = self.lm_head(hidden[:, -1, :]).argmax(-1)
        eos = self.config.eos_token_id
        eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
        generated = []
        for _ in range(max_new_tokens):
            generated.append(next_id)
            if int(next_id[0]) in eos_ids or len(generated) >= max_new_tokens:
                break
            emb = self.model.embed_tokens(next_id.view(1, 1))
            pos = torch.tensor([[next_position]], device=device)
            step = emb
            for layer in self.model.layers:
                step = layer(
                    step, attention_mask=None, position_ids=pos,
                    past_key_value=cache, use_cache=True,
                )[0]
            step = self.model.norm(step)
            next_id = self.lm_head(step[:, -1, :]).argmax(-1)
            next_position += 1
        return torch.stack(generated, dim=1), n_answer

    @torch.no_grad()
    def _qsel_probe(self, inputs, position_ids, attention_mask, images, modalities, image_sizes, depths, poses, intrinsic):
        """
        [QSel] Build the full-token sequence, run the LLM up to the deepest
        requested layer and return, per global visual token, the attention
        it receives from the question (qsel_query="question": every text token
        after the last image; "last": only the final prompt token), averaged
        over heads and over the layers in `qsel_layers`.
        """
        layers = list(getattr(self, "qsel_layers", None) or [2])
        _, pos_ids, attn_mask, _, inputs_embeds, _, _ = self.prepare_inputs_labels_for_multimodal(
            inputs, position_ids, attention_mask, None, None, images, modalities,
            image_sizes=image_sizes, depths=depths, cam2world=poses, intrinsic=intrinsic,
        )
        pos_map = self._last_visual_pos_map
        if pos_map is None:
            raise RuntimeError("qsel probe: visual position map unavailable for this input layout")
        pos_map = pos_map[0]
        L = pos_map.shape[0]
        is_vis = pos_map >= 0
        last_vis = int(torch.where(is_vis)[0].max())
        if getattr(self, "token_method", "") == "qrho":
            # The tokens after the question are the chat template. They attend
            # broadly and flatten the average, so the mass cutoff keeps the tail.
            query_idx = torch.arange(last_vis + 1, L, device=pos_map.device)
            try:
                q_pos = self._sketch_question_positions(inputs)
                per_view = self._last_index_masks.sum(1).tolist()
                q_exp, _ = self._sketch_expand(inputs, q_pos, per_view)
                picked = torch.tensor(q_exp, device=pos_map.device, dtype=torch.long)
                picked = picked[(picked > last_vis) & (picked < L)]
                if picked.numel() > 0:
                    query_idx = picked
            except RuntimeError:
                pass
        elif getattr(self, "qsel_query", "question") == "last":
            query_idx = torch.tensor([L - 1], device=pos_map.device)
        else:
            query_idx = torch.arange(last_vis + 1, L, device=pos_map.device)

        idea = str(getattr(self, "p5t_idea", "") or "")
        reduce_mode = "mean"
        if idea in ("qmax", "qonlymax"):
            reduce_mode = "qmax"
        elif idea == "hmax":
            reduce_mode = "hmax"
        parts = None
        acc_s = None
        # Situation text and the question pull different patches. These ideas
        # read one or both spans. With no situation the query stays every text
        # token after the last image, which is the ScanQA probe.
        span_ideas = ("qonly", "qonlymax", "qonlyview", "situnion", "qover")
        if getattr(self, "token_method", "") == "p5t" and idea in span_ideas:
            try:
                q_idx = self._expanded_text_positions(inputs, getattr(self, "probe_question", None), last_vis, L)
                if idea in ("situnion", "qover"):
                    s_idx = self._expanded_text_positions(inputs, getattr(self, "probe_situation", None), last_vis, L)
                    if q_idx.numel() and s_idx.numel():
                        query_idx = torch.unique(torch.cat([s_idx, q_idx]))
                        parts = {
                            "q": torch.isin(query_idx, q_idx),
                            "s": torch.isin(query_idx, s_idx),
                        }
                        acc_s = torch.zeros(L, dtype=torch.float32, device=inputs_embeds.device)
                        parts["acc_s"] = acc_s
                elif q_idx.numel():
                    query_idx = q_idx
            except RuntimeError:
                parts = None
                acc_s = None

        acc = torch.zeros(L, dtype=torch.float32, device=inputs_embeds.device)
        handles = []
        modes = getattr(self, "head_aggs", None)
        single = getattr(self, "head_agg", "mean")
        if modes is None and single not in (None, "mean"):
            modes = [single]
        extras = None
        hook_layers = list(layers)
        if modes:
            primary = max(layers)
            layer_ids = []
            if "layerpaq" in modes:
                # HAP weights the layers inside a group by PAQ. The group stays
                # at or before the probe layer, so the forward does not go deeper.
                layer_ids = [i for i in (10, 15, primary) if 0 <= i < len(self.model.layers)]
                for i in layer_ids:
                    if i not in hook_layers:
                        hook_layers.append(i)
            extras = {
                "modes": list(modes), "primary": primary, "layer_ids": set(layer_ids),
                "vis": {}, "layer_maps": [], "layer_paq": [],
            }
        hook_layers = sorted(set(hook_layers))
        deepest = max(hook_layers)
        vis_idx = torch.where(is_vis)[0]
        for li in hook_layers:
            handles.append(self.model.layers[li].self_attn.register_forward_pre_hook(
                _make_probe_hook(
                    li, query_idx, acc, is_last=(li == deepest),
                    mean_layers=set(layers), vis_idx=vis_idx, extras=extras,
                    reduce_mode=reduce_mode, parts=parts,
                ), with_kwargs=True))
        try:
            self.model(inputs_embeds=inputs_embeds, attention_mask=attn_mask, position_ids=pos_ids, use_cache=False)
        except _ProbeDone:
            pass
        finally:
            for hd in handles:
                hd.remove()

        n_vis_total = int(self._last_index_masks.numel())
        scores = torch.zeros(n_vis_total, dtype=torch.float32, device=acc.device)
        scores[pos_map[is_vis]] = acc[is_vis] / len(layers)
        self._qsel_scores_b = None
        if acc_s is not None:
            scores_s = torch.zeros(n_vis_total, dtype=torch.float32, device=acc.device)
            scores_s[pos_map[is_vis]] = acc_s[is_vis] / len(layers)
            if idea == "qover":
                scores = scores / (scores_s + 1e-6)
            elif idea == "situnion":
                self._qsel_scores_b = scores_s
        # attention on each view's image_newline token: a per-view background level
        first_vis = int(torch.where(is_vis)[0].min())
        nl = torch.where(pos_map == -1)[0]
        nl = nl[(nl > first_vis) & (nl <= last_vis + 1)]
        n_views = int(self._last_index_masks.shape[0])
        self._qsel_newline_attn = (acc[nl] / len(layers)) if nl.numel() == n_views else None
        self._qsel_probe_info = {"seq_len": L, "n_query": int(query_idx.numel()), "layers": layers,
                                 "vis_mass": float(acc[is_vis].sum() / len(layers))}
        if extras is None:
            self._qsel_score_bank = None
            return scores
        if extras["layer_maps"]:
            stacked = torch.stack(extras["layer_maps"], 0)
            paq = torch.cat([p.reshape(-1) for p in extras["layer_paq"]])
            weights = _hap_weights(paq, 0.25)
            extras["vis"]["layerpaq"] = (weights[:, None, None] * stacked).sum(0).mean(0)
        bank = {"mean": scores}
        dest = pos_map[vis_idx]
        for name, vec in extras["vis"].items():
            alt = torch.zeros(n_vis_total, dtype=torch.float32, device=acc.device)
            alt[dest] = vec
            bank[name] = alt
        self._qsel_score_bank = bank
        return bank.get(getattr(self, "head_agg", "mean"), scores)

    def _sketch_question_positions(self, input_ids):
        """Indices, in the unexpanded prompt, of the question-content tokens."""
        ids = input_ids[0].tolist()
        last = max(i for i, t in enumerate(ids) if t == IMAGE_TOKEN_INDEX)
        suffix = ids[last + 1:]
        question = " ".join(getattr(self, "sketch_question", "").split())
        tokenizer = getattr(self, "sketch_tokenizer", None)
        if not question or tokenizer is None:
            raise RuntimeError("sketch needs sketch_question and sketch_tokenizer so the probe reads the question, not the chat suffix")

        def norm(text):
            return " ".join(text.split())

        end = None
        for k in range(1, len(suffix) + 1):
            cur = norm(tokenizer.decode(suffix[:k]))
            prev = norm(tokenizer.decode(suffix[:k - 1])) if k > 1 else ""
            if cur.startswith(question):
                end = k - 1 if prev.startswith(question) else k
                break
        if not end:
            raise RuntimeError("sketch could not locate the question tokens after the last image")
        self._sketch_question_text = tokenizer.decode(suffix[:end])
        return list(range(last + 1, last + 1 + end))

    def _locate_text_positions(self, input_ids, text):
        """Unexpanded indices of `text` wherever it sits after the last image.

        The sketch locator only matches a prefix. A situation is prepended to
        the question, so the question itself is not a prefix.
        """
        ids = input_ids[0].tolist()
        last = max(i for i, t in enumerate(ids) if t == IMAGE_TOKEN_INDEX)
        suffix = ids[last + 1:]
        want = " ".join(str(text).split())
        tokenizer = getattr(self, "sketch_tokenizer", None)
        if not want or tokenizer is None or not suffix:
            raise RuntimeError("probe span needs text and a tokenizer")

        def norm(piece):
            return " ".join(piece.split())

        end = None
        for k in range(1, len(suffix) + 1):
            if want in norm(tokenizer.decode(suffix[:k])):
                end = k
                break
        if not end:
            raise RuntimeError("probe span was not found after the last image")
        start = 0
        for s in range(end):
            if want in norm(tokenizer.decode(suffix[s:end])):
                start = s
            else:
                break
        if start >= end:
            raise RuntimeError("probe span was empty")
        return list(range(last + 1 + start, last + 1 + end))

    def _expanded_text_positions(self, input_ids, text, last_vis, length):
        """Expanded sequence positions of `text` after the last image."""
        if not text:
            raise RuntimeError("probe span text is empty")
        q_pos = self._locate_text_positions(input_ids, text)
        per_view = self._last_index_masks.sum(1).tolist()
        q_exp, _ = self._sketch_expand(input_ids, q_pos, per_view)
        if not q_exp:
            return torch.zeros(0, dtype=torch.long, device=self._last_index_masks.device)
        picked = torch.tensor(q_exp, device=self._last_index_masks.device, dtype=torch.long)
        return picked[(picked > last_vis) & (picked < length)]

    def _sketch_expand(self, input_ids, q_positions, per_view):
        """Map unexpanded token indices to positions in the multimodal sequence."""
        ids = input_ids[0].tolist()
        wanted = set(q_positions)
        add_newline = "unpad" in getattr(self.config, "mm_patch_merge_type", "flat")
        out, exp, view = [], 0, 0
        for i, tid in enumerate(ids):
            if tid == IMAGE_TOKEN_INDEX:
                exp += int(per_view[view]) + (1 if add_newline else 0)
                view += 1
            else:
                if i in wanted:
                    out.append(exp)
                exp += 1
        return out, exp

    @torch.no_grad()
    def _sketch_select(self, inputs, images, modalities, image_sizes, depths, poses, intrinsic):
        """
        Probe the CoVeR sketch (M anchors), turn that attention into group
        weights, then greedily fill the budget. The answer pass reuses the
        vision features. Scene geometry is reused across questions when
        sketch_scene_key stays the same.
        """
        import time
        images_cat = torch.cat([im.unsqueeze(0) if im.ndim == 3 else im for im in images], 0)
        key = getattr(self, "sketch_scene_key", None)
        sig = None if key is None else (key, int(getattr(self, "sketch_M", 384)),
                                         float(getattr(self, "sketch_eta", 0.5)), int(getattr(self, "sketch_r", 4)),
                                         float(getattr(self, "sketch_alpha", 0.5)), float(getattr(self, "sketch_sigma_min", 0.02)),
                                         tuple(images_cat.shape))
        cache = getattr(self, "_sketch_cache", None)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if cache is not None and sig is not None and cache["sig"] == sig:
            scene = cache["scene"]
            self._vt_cache = (tuple(images_cat.shape), scene["vt"])
            prep = 0.0
        else:
            scene = self.sketch_prepare(intrinsic, images_cat, 14, depths, poses)
            self._sketch_cache = {"sig": sig, "scene": scene}
            torch.cuda.synchronize()
            prep = time.perf_counter() - t0
        self._reuse_vt = True

        B, N = scene["vt"].shape[0], scene["vt"].shape[1]
        anchor_mask = torch.zeros(B * N, dtype=torch.bool, device=scene["anchor_global"].device)
        anchor_mask[scene["anchor_global"]] = True
        self._sketch_mask = anchor_mask.view(B, N)

        q_pos = self._sketch_question_positions(inputs)
        per_view = self._sketch_mask.sum(1).tolist()
        q_exp, exp_len = self._sketch_expand(inputs, q_pos, per_view)

        layer = int(getattr(self, "sketch_layer", 20))
        query_idx = torch.tensor(q_exp, device=scene["vt"].device)
        # one forward up to `layer`; the hook records question->position attention
        self._sketch_probe_acc = None
        _, pos_ids, attn_mask, _, inputs_embeds, _, _ = self.prepare_inputs_labels_for_multimodal(
            inputs, None, None, None, None, images, modalities,
            image_sizes=image_sizes, depths=depths, cam2world=poses, intrinsic=intrinsic,
        )
        pos_map = self._last_visual_pos_map[0]
        if pos_map.shape[0] != exp_len:
            raise RuntimeError(f"sketch sequence length {pos_map.shape[0]} != expanded prompt {exp_len}")
        acc = torch.zeros(pos_map.shape[0], dtype=torch.float32, device=inputs_embeds.device)
        hook = self.model.layers[layer].self_attn.register_forward_pre_hook(
            _make_probe_hook(layer, query_idx, acc, is_last=True), with_kwargs=True)
        try:
            self.model(inputs_embeds=inputs_embeds, attention_mask=attn_mask, position_ids=pos_ids, use_cache=False)
        except _ProbeDone:
            pass
        finally:
            hook.remove()

        is_vis = pos_map >= 0
        attn = torch.zeros(B * N, dtype=torch.float32, device=acc.device)
        attn[pos_map[is_vis]] = acc[is_vis]
        a = attn[scene["anchor_global"]]
        eps = float(getattr(self, "sketch_epsilon", 0.1))
        p = a / a.sum().clamp_min(1e-12)
        weights = (1.0 - eps) * p + eps / p.numel()

        torch.cuda.synchronize()
        t1 = time.perf_counter()
        K = int(self.get_visual_token_num())
        chosen = self.sketch_refine(scene, weights, K)
        torch.cuda.synchronize()
        select = time.perf_counter() - t1

        keep = torch.zeros(B * N, dtype=torch.bool, device=chosen.device)
        keep[chosen] = True
        self._sketch_mask = keep.view(B, N)
        self._reuse_vt = True
        self._sketch_timing = {"prep": prep, "select": select, "M": int(scene["anchor_global"].numel()),
                               "n_query": len(q_exp), "question": getattr(self, "_sketch_question_text", "")}
        self._sketch_weights = weights.detach()

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, inputs_embeds=None, **kwargs):
        images = kwargs.pop("images", None)
        image_sizes = kwargs.pop("image_sizes", None)
        # [C1] decode steps must continue from the last pre-pruning position.
        # A caller-supplied position_ids tensor is forwarded unsliced, so replace
        # it once the cache holds the prefill.
        if getattr(self, "_keep_orig_pos", False) and past_key_values is not None:
            if hasattr(past_key_values, "get_seq_length"):
                past_len = past_key_values.get_seq_length()
            else:
                past_len = past_key_values[0][0].shape[-2]
            # With inputs_embeds, input_ids holds every token sampled so far while
            # the cache already holds the prompt. Only the last token is new.
            if input_ids.shape[1] > past_len:
                new_len = input_ids.shape[1] - past_len
            else:
                new_len = 1
            start = int(self._orig_pos_next)
            nxt = torch.arange(start, start + new_len, device=input_ids.device)
            kwargs["position_ids"] = nxt.unsqueeze(0).expand(input_ids.shape[0], -1)
            self._orig_pos_next = start + new_len
        elif getattr(self, "_keep_orig_pos", False):
            pos = kwargs.get("position_ids", None)
            if pos is not None:
                self._orig_pos_next = int(pos.max()) + 1
        inputs = super().prepare_inputs_for_generation(input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs)
        if images is not None:
            inputs["images"] = images
        if image_sizes is not None:
            inputs["image_sizes"] = image_sizes
        return inputs


AutoConfig.register("llava_qwen", LlavaQwenConfig)
AutoModelForCausalLM.register(LlavaQwenConfig, LlavaQwenForCausalLM)
