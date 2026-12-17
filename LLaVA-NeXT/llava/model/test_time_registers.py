"""Test-time registers for a vision transformer that was trained without them.

This is the procedure in Jiang, Dravid, Efros, and Gandelsman, "Vision
Transformers Don't Need Trained Registers" (NeurIPS 2025). One extra token is
appended, initialized to zeros, which is the initialization that paper uses.
During the forward pass, each register neuron copies its maximum activation
onto that token and is set to zero everywhere else (their Algorithm 2). The
neuron list is found by their Algorithm 1: neurons whose activation is highest
on high-norm outlier patches. The list is computed once and then reused.
"""
import json
import os

import torch


_CACHE = os.path.join(os.path.dirname(__file__), "siglip_so400m_register_neurons.json")


def _encoder(tower):
    return tower.vision_tower.vision_model.encoder


def _shift_register_neurons(activations, neuron_ids):
    """Algorithm 2. activations is (batch, tokens, neurons), last token is the register."""
    if not neuron_ids:
        return activations
    out = activations.clone()
    idx = torch.tensor(neuron_ids, device=out.device, dtype=torch.long)
    peak = out[:, :, idx].amax(dim=1)
    out[:, :-1, idx] = 0
    out[:, -1, idx] = peak.to(dtype=out.dtype)
    return out


def _run_encoder(encoder, hidden, neurons_by_layer, keep_last_attn):
    """One encoder pass. neurons_by_layer maps a layer index to neuron ids."""
    last_attn = None
    layers = encoder.layers
    for li, layer in enumerate(layers):
        residual = hidden
        normed = layer.layer_norm1(hidden)
        attn_out, attn_weights = layer.self_attn(hidden_states=normed, output_attentions=True)
        hidden = residual + attn_out
        residual = hidden
        normed = layer.layer_norm2(hidden)
        mid = layer.mlp.fc1(normed)
        mid = layer.mlp.activation_fn(mid)
        if neurons_by_layer is not None and li in neurons_by_layer:
            mid = _shift_register_neurons(mid, neurons_by_layer[li])
        hidden = residual + layer.mlp.fc2(mid)
        if keep_last_attn and li == len(layers) - 1:
            last_attn = attn_weights
    return hidden, last_attn


def _group_neurons(pairs):
    grouped = {}
    for layer, neuron in pairs:
        grouped.setdefault(int(layer), []).append(int(neuron))
    return grouped


def _outlier_masks(norms):
    """norms (B, P) -> bool mask, mean+3*std within each image."""
    mu = norms.mean(dim=-1, keepdim=True)
    sd = norms.std(dim=-1, keepdim=True).clamp_min(1e-6)
    return norms > (mu + 3.0 * sd)


@torch.no_grad()
def _calibrate(tower, images):
    """Algorithm 1, then the smallest neuron count that moves the outlier onto the register."""
    encoder = _encoder(tower)
    vm = tower.vision_tower.vision_model
    pixel = images.to(device=tower.device, dtype=tower.dtype)
    hidden = vm.embeddings(pixel)
    n_layers = len(encoder.layers)
    max_ratio = []
    layer_norms = []
    for layer in encoder.layers:
        residual = hidden
        normed = layer.layer_norm1(hidden)
        attn_out, _ = layer.self_attn(hidden_states=normed, output_attentions=True)
        hidden = residual + attn_out
        residual = hidden
        normed = layer.layer_norm2(hidden)
        mid = layer.mlp.activation_fn(layer.mlp.fc1(normed))
        hidden = residual + layer.mlp.fc2(mid)
        norms = hidden.float().norm(dim=-1)
        layer_norms.append(norms)
        med = norms.median(dim=-1).values.clamp_min(1e-6)
        max_ratio.append(norms.max(dim=-1).values / med)

    ratios = torch.stack(max_ratio, 0)
    emerged = []
    for li in range(n_layers):
        mask = _outlier_masks(layer_norms[li])
        if float(mask.any(dim=-1).float().mean()) >= 0.5:
            emerged.append(li)
    top_layer = emerged[0] if emerged else int(torch.argmax(ratios.mean(dim=1)))
    outliers = _outlier_masks(layer_norms[top_layer])
    if not bool(outliers.any()):
        outliers = torch.zeros_like(outliers)
        outliers[torch.arange(outliers.shape[0], device=outliers.device), layer_norms[top_layer].argmax(dim=-1)] = True

    hidden = vm.embeddings(pixel)
    score = []
    for li, layer in enumerate(encoder.layers):
        residual = hidden
        normed = layer.layer_norm1(hidden)
        attn_out, _ = layer.self_attn(hidden_states=normed, output_attentions=True)
        hidden = residual + attn_out
        residual = hidden
        normed = layer.layer_norm2(hidden)
        mid = layer.mlp.activation_fn(layer.mlp.fc1(normed)).float()
        hidden = residual + layer.mlp.fc2(mid.to(hidden.dtype))
        if li > top_layer:
            continue
        pos = outliers
        count = pos.sum().clamp_min(1).float()
        acc = (mid * pos.unsqueeze(-1)).sum(dim=(0, 1)) / count
        score.append((li, acc))

    ranked = []
    for li, acc in score:
        for n in range(acc.numel()):
            ranked.append((float(acc[n]), li, n))
    ranked.sort(reverse=True)

    chosen = ranked[:10]
    best_pairs = [(li, n) for _, li, n in chosen]
    best_hit = -1.0
    for k in (10, 30, 100, 300):
        pairs = [(li, n) for _, li, n in ranked[:k]]
        patches, regs, _ = forward_with_test_time_register(tower, images, pairs)
        pnorm = patches.float().norm(dim=-1).max(dim=-1).values
        rnorm = regs.float().norm(dim=-1)
        hit = float((rnorm >= pnorm).float().mean())
        best_pairs = pairs
        best_hit = hit
        if hit >= 0.8:
            break
    return best_pairs, top_layer, best_hit


def register_calibration_failed(tower=None):
    """True when the saved calibration did not move the outlier onto the register.

    A failed calibration disables both the extra register token and the
    copy/zero neuron edit. No stand-in reference is substituted.
    """
    if tower is not None and getattr(tower, "_register_disabled", False):
        return True
    if not os.path.isfile(_CACHE):
        failed = True
    else:
        with open(_CACHE, "r", encoding="utf-8") as f:
            payload = json.load(f)
        hit = float(payload.get("outlier_absorbed", 0.0))
        failed = bool(payload.get("failed", False) or hit < 0.8 or not payload.get("neurons"))
    if tower is not None and failed:
        tower._register_disabled = True
        tower._register_neurons = None
    return failed


@torch.no_grad()
def replay_features(tower, images):
    """Encoder outputs with no register token and no neuron edit.

    This is the stock layer math, used only to check the original forward.
    """
    vm = tower.vision_tower.vision_model
    pixel = images.to(device=tower.device, dtype=tower.dtype)
    hidden = vm.embeddings(pixel)
    hidden, _ = _run_encoder(_encoder(tower), hidden, None, keep_last_attn=False)
    return hidden


@torch.no_grad()
def forward_with_test_time_register(tower, images, neurons):
    """Patch features, one register per image, and mean attention received.

    Refuses to run after a failed calibration. The original tower forward is
    the features used instead; this function is not a zero-token fallback.
    """
    if register_calibration_failed(tower) or not neurons:
        raise RuntimeError(
            "register calibration failed: register injection and activation edits are disabled"
        )
    vm = tower.vision_tower.vision_model
    pixel = images.to(device=tower.device, dtype=tower.dtype)
    hidden = vm.embeddings(pixel)
    register = hidden.new_zeros(hidden.shape[0], 1, hidden.shape[-1])
    hidden = torch.cat((hidden, register), dim=1)
    hidden, attn = _run_encoder(_encoder(tower), hidden, _group_neurons(neurons), keep_last_attn=True)
    if attn is None:
        raise RuntimeError("the vision encoder did not return attention")
    received = attn.float().mean(dim=(1, 2))
    hidden = hidden.to(images.dtype)
    return hidden[:, :-1], hidden[:, -1], received
