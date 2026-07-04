"""MLP used by both the data-driven model and the PINN (identical capacity)."""
from __future__ import annotations

import torch
import torch.nn as nn

import config as cfg


class MLP(nn.Module):
    """A simple fully connected network with tanh activations.

    Input: scalar time t. Output: scalar position x(t). The architecture is
    identical for both methods, so any difference in convergence speed comes
    from the *loss function* only.
    """

    def __init__(self, hidden: tuple[int, ...] = cfg.HIDDEN, activation: str = cfg.ACTIVATION):
        super().__init__()
        act = {"tanh": nn.Tanh, "gelu": nn.GELU, "relu": nn.ReLU}[activation]
        layers: list[nn.Module] = []
        last = 1
        for h in hidden:
            layers.append(nn.Linear(last, h))
            layers.append(act())
            last = h
        layers.append(nn.Linear(last, 1))
        self.net = nn.Sequential(*layers)
        self._init()

    def _init(self) -> None:
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.to(cfg.DEVICE)
        if t.dim() == 1:
            t = t.unsqueeze(1)
        return self.net(t).squeeze(-1)


def make_model(seed: int = cfg.SEED) -> MLP:
    torch.manual_seed(seed)
    return MLP().to(cfg.DEVICE)
