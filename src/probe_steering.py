from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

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

    @property
    def label_to_index(self) -> Dict[str, int]:
        return {label: idx for idx, label in enumerate(self.classes)}

    def compute_delta(
        self,
        hidden: torch.Tensor,
        target_idx: int,
        alpha_k: float,
        entropy_tau: float | None = None,
        alpha_eta: float = 1e-6,
    ) -> torch.Tensor:
        device = hidden.device
        mean = self.mean.to(device)
        scale = self.scale.to(device)
        W = self.W.to(device)
        b = self.b.to(device)

        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        x_norm = (hidden - mean) / scale
        logits = x_norm @ W.t() + b
        probs = torch.softmax(logits, dim=-1)
        probs = torch.clamp(probs, 1e-8, 1.0)
        entropy = -(probs * torch.log(probs)).sum(dim=-1)
        tau = self.entropy_tau if entropy_tau is None else entropy_tau
        num_classes = probs.size(-1)
        denom = float(torch.log(torch.tensor(float(num_classes)))) - tau + alpha_eta
        alpha = alpha_k * torch.clamp((entropy - tau) / max(denom, 1e-8), min=0.0, max=1.0)
        w_mean = probs @ W
        grad = (W[target_idx] - w_mean) / scale
        # cache for logging (assumes batch size 1 in our usage)
        try:
            self.last_entropy = entropy.detach().mean().item()
            self.last_alpha = alpha.detach().mean().item()
            self.last_tau = tau
            # store full prob vector for the last token (first element)
            self.last_probs = probs.detach().float().cpu()
        except Exception:
            self.last_entropy = None
            self.last_alpha = None
            self.last_tau = tau
            self.last_probs = None
        return grad * alpha.unsqueeze(-1)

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
