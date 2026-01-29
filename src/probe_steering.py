from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch


@dataclass
class ProbeSteerer:
    W: torch.Tensor
    b: torch.Tensor
    mean: torch.Tensor
    scale: torch.Tensor
    classes: List[str]
    layer: int
    entropy_tau: float

    @classmethod
    def from_payload(cls, payload: Dict, device: torch.device) -> "ProbeSteerer":
        return cls(
            W=payload["W"].to(device),
            b=payload["b"].to(device),
            mean=payload["mean"].to(device),
            scale=payload["scale"].to(device),
            classes=[str(c) for c in payload["classes"]],
            layer=int(payload["layer"]),
            entropy_tau=float(payload.get("entropy_tau", 0.0)),
        )

    def predict_proba(self, hidden: torch.Tensor) -> torch.Tensor:
        device = hidden.device
        mean = self.mean.to(device)
        scale = self.scale.to(device)
        W = self.W.to(device)
        b = self.b.to(device)

        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        x_norm = (hidden - mean) / scale
        logits = x_norm @ W.t() + b
        return torch.softmax(logits, dim=-1)


def load_probe(path) -> Dict:
    return torch.load(path, map_location="cpu")


__all__ = ["ProbeSteerer", "load_probe"]
