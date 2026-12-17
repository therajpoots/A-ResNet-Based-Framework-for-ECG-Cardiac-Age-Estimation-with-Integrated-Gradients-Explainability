"""Fixed, label-free arithmetic edits to ResNet-1D state dictionaries."""

import math
import torch
import torch.nn.functional as F


def conv_bn_pairs(state):
    for key, tensor in state.items():
        if tensor.ndim != 3 or not key.endswith(".weight"):
            continue
        module = key.removesuffix(".weight")
        if module.endswith("downsample.0"):
            bn = module.removesuffix(".0") + ".1"
        else:
            prefix, sep, conv = module.rpartition(".")
            bn = prefix + sep + conv.replace("conv", "bn")
        yield key, bn


def affine_map(state, key, bn):
    # All BatchNorm1d instances in utils/model.py use the default epsilon.
    scale = state[bn + ".weight"] / (state[bn + ".running_var"] + 1e-5).sqrt()
    offset = state[bn + ".bias"] - scale * state[bn + ".running_mean"]
    return state[key] * scale[:, None, None], offset, scale


@torch.inference_mode()
def make_edit(name, current, prior):
    """Construct a candidate using only the two serialized model states."""
    result = {k: v.clone() for k, v in current.items()}
    if name == "original":
        return result
    if name == "repair_head_signs":
        key = "fc.weight"
        changed_sign = current[key] * prior[key] < 0
        result[key][changed_sign] = torch.lerp(current[key][changed_sign], prior[key][changed_sign], 0.5)
        return result
    if name in ("blend_quarter", "blend_half"):
        share = 0.25 if name == "blend_quarter" else 0.5
        for key, value in result.items():
            if value.is_floating_point():
                value.lerp_(prior[key], share)
        return result

    if name not in ("cap_late_gain", "stabilize_late_filters", "blend_preserve_gain"):
        raise ValueError(name)
    for key, bn in conv_bn_pairs(current):
        if name != "blend_preserve_gain" and not key.startswith(("layer3.", "layer4.")):
            continue
        a, offset_a, scale = affine_map(current, key, bn)
        norms = a.flatten(1).norm(dim=1)
        if name == "cap_late_gain":
            lognorm = norms.clamp_min(1e-20).log()
            mid = lognorm.median()
            limit = (mid + 3 * 1.4826 * (lognorm - mid).abs().median()).exp()
            ids = torch.where(norms > limit)[0]
            result[key][ids] = current[key][ids] * (limit / norms[ids])[:, None, None]
            continue

        b, offset_b, _ = affine_map(prior, key, bn)
        if name == "stabilize_late_filters":
            agreement = F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1)
            ids = agreement.argsort(stable=True)[:math.ceil(0.10 * len(agreement))]
            share = 0.5
        else:
            ids = torch.arange(len(a))
            share = 0.25
        mixed = torch.lerp(a[ids], b[ids], share)
        if name == "blend_preserve_gain":
            target_norm = torch.lerp(norms[ids], b[ids].flatten(1).norm(dim=1), share)
            mixed *= (target_norm / mixed.flatten(1).norm(dim=1).clamp_min(1e-20))[:, None, None]
        # Encode the new affine map back into the original Conv1d/BatchNorm1d.
        # Both snapshots passed the finite-value and positive-variance audit.
        if torch.any(scale[ids].abs() < 1e-12):
            raise ValueError(f"Cannot represent the proposed edit with the existing BN scale in {bn}")
        result[key][ids] = mixed / scale[ids, None, None]
        new_offset = torch.lerp(offset_a[ids], offset_b[ids], share)
        result[bn + ".bias"][ids] = new_offset + scale[ids] * current[bn + ".running_mean"][ids]
    if name == "blend_preserve_gain":
        for key in ("fc.weight", "fc.bias"):
            result[key].lerp_(prior[key], 0.25)
    return result
