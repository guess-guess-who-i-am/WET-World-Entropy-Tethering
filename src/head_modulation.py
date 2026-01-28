from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch

from .model_utils import get_transformer_layers


class HeadModulator:
    def __init__(self, model):
        self.model = model
        self.scales: Optional[torch.Tensor] = None
        self.hooks = []

    def set_scales(self, scales: torch.Tensor):
        self.scales = scales

    def register(self):
        if self.hooks:
            return
        layers = get_transformer_layers(self.model)
        for layer_idx, layer in enumerate(layers):
            attn = getattr(layer, "self_attn", layer)

            def hook(module, _, output, layer_idx=layer_idx):
                if self.scales is None:
                    return output
                attn_output = output[0] if isinstance(output, tuple) else output
                original_shape = attn_output.shape
                reshaped = False
                if attn_output.dim() == 3:
                    num_heads = getattr(module, "num_heads", None)
                    head_dim = getattr(module, "head_dim", None)
                    if num_heads is None or head_dim is None:
                        return output
                    batch_size, seq_len, hidden = attn_output.shape
                    if hidden != num_heads * head_dim:
                        return output
                    attn_output = attn_output.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
                    reshaped = True
                if attn_output.dim() != 4:
                    return output
                scale = self.scales[layer_idx].to(attn_output.device).view(1, -1, 1, 1)
                attn_output = attn_output * scale
                if reshaped:
                    attn_output = attn_output.transpose(1, 2).contiguous().view(*original_shape)
                if isinstance(output, tuple):
                    return (attn_output,) + output[1:]
                return attn_output

            self.hooks.append(attn.register_forward_hook(hook))

    def clear(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


def load_head_importance(path: str) -> Tuple[list[str], np.ndarray]:
    data = np.load(path, allow_pickle=True)
    if "worlds" not in data or "importance" not in data:
        raise ValueError("Head importance npz missing required keys: worlds, importance")
    worlds = [str(w) for w in data["worlds"].tolist()]
    importance = data["importance"]
    return worlds, importance


def compute_head_scales(
    importance: torch.Tensor,
    alpha: float,
    top_k: int | None,
    min_scale: float,
    max_scale: float,
) -> torch.Tensor:
    if importance.dim() != 2:
        raise ValueError("Importance must be (num_layers, num_heads)")
    num_layers, num_heads = importance.shape
    scales = torch.ones_like(importance)
    alpha_val = float(alpha)
    if alpha_val <= 0:
        return scales
    for layer_idx in range(num_layers):
        layer_imp = importance[layer_idx]
        mean = layer_imp.mean()
        std = layer_imp.std(unbiased=False).clamp(min=1e-6)
        norm = (layer_imp - mean) / std
        positive = torch.clamp(norm, min=0.0)
        if top_k is not None and top_k > 0:
            k = min(top_k, num_heads)
            top_idx = torch.topk(positive, k=k).indices
        else:
            top_idx = torch.arange(num_heads, device=importance.device)
        scales[layer_idx, top_idx] = 1.0 + alpha_val * positive[top_idx]
    return torch.clamp(scales, min=min_scale, max=max_scale)
