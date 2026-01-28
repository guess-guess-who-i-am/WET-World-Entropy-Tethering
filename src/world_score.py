from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn as nn


class ScoreNet(nn.Module):
    def __init__(self, dim: int, num_worlds: int, hidden_dim: int = 512, time_dim: int = 32):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_dim),
            nn.ReLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.world_emb = nn.Embedding(num_worlds, time_dim)
        self.net = nn.Sequential(
            nn.Linear(dim + time_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, world_idx: torch.Tensor) -> torch.Tensor:
        t_embed = self.time_mlp(t)
        w_embed = self.world_emb(world_idx)
        cond = t_embed + w_embed
        return self.net(torch.cat([x, cond], dim=-1))


@dataclass
class ScoreCheckpoint:
    state_dict: Dict
    dim: int
    hidden_dim: int
    time_dim: int
    layer: int
    pos: str
    label_key: str
    sigma_min: float
    sigma_max: float
    mean: torch.Tensor
    scale: torch.Tensor
    world_to_idx: Dict[str, int]


def save_score_checkpoint(path, model: ScoreNet, meta: ScoreCheckpoint):
    payload = {
        "state_dict": model.state_dict(),
        "dim": meta.dim,
        "hidden_dim": meta.hidden_dim,
        "time_dim": meta.time_dim,
        "layer": meta.layer,
        "pos": meta.pos,
        "label_key": meta.label_key,
        "sigma_min": meta.sigma_min,
        "sigma_max": meta.sigma_max,
        "mean": meta.mean,
        "scale": meta.scale,
        "world_to_idx": meta.world_to_idx,
    }
    torch.save(payload, path)


def load_score_checkpoint(path, device: torch.device) -> ScoreCheckpoint:
    payload = torch.load(path, map_location=device)
    return ScoreCheckpoint(
        state_dict=payload["state_dict"],
        dim=int(payload["dim"]),
        hidden_dim=int(payload["hidden_dim"]),
        time_dim=int(payload["time_dim"]),
        layer=int(payload["layer"]),
        pos=str(payload["pos"]),
        label_key=str(payload["label_key"]),
        sigma_min=float(payload["sigma_min"]),
        sigma_max=float(payload["sigma_max"]),
        mean=payload["mean"].to(device),
        scale=payload["scale"].to(device),
        world_to_idx={str(k): int(v) for k, v in payload["world_to_idx"].items()},
    )


def build_score_model(ckpt: ScoreCheckpoint) -> ScoreNet:
    model = ScoreNet(
        dim=ckpt.dim,
        num_worlds=len(ckpt.world_to_idx),
        hidden_dim=ckpt.hidden_dim,
        time_dim=ckpt.time_dim,
    )
    model.load_state_dict(ckpt.state_dict)
    return model


def normalize_hidden(x: torch.Tensor, mean: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    mean = mean.to(x.device)
    scale = scale.to(x.device)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    return (x - mean) / scale


def score_predict(
    model: ScoreNet,
    x: torch.Tensor,
    t: torch.Tensor,
    world_idx: torch.Tensor,
    mean: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    x_norm = normalize_hidden(x, mean, scale)
    return model(x_norm, t, world_idx)
