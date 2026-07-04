"""Exact solution of the under-damped spring-mass-damper system and helpers.

ODE (per unit mass):   x'' + 2*zeta*wn*x' + wn**2 * x = 0

Closed-form solution for initial conditions x(0)=x0, x'(0)=v0 (0 < zeta < 1):

    x(t) = exp(-zeta*wn*t) * [ x0*cos(wd*t) + (v0 + zeta*wn*x0)/wd * sin(wd*t) ]

where wd = wn*sqrt(1 - zeta**2) is the damped natural frequency.
"""
from __future__ import annotations

import numpy as np
import torch

import config as cfg


def damped_frequency(wn: float = cfg.WN, zeta: float = cfg.ZETA) -> float:
    return wn * np.sqrt(1.0 - zeta ** 2)


def exact_solution(
    t: np.ndarray | torch.Tensor,
    x0: float = cfg.X0,
    v0: float = cfg.V0,
    wn: float = cfg.WN,
    zeta: float = cfg.ZETA,
) -> np.ndarray:
    is_torch = isinstance(t, torch.Tensor)
    t_np = t.detach().cpu().numpy() if is_torch else np.asarray(t, dtype=float)
    wd = damped_frequency(wn, zeta)
    envelope = np.exp(-zeta * wn * t_np)
    x = envelope * (x0 * np.cos(wd * t_np) + (v0 + zeta * wn * x0) / wd * np.sin(wd * t_np))
    return x


def ode_residual(model: torch.nn.Module, t: torch.Tensor) -> torch.Tensor:
    """Evaluate the ODE residual r = x'' + 2*zeta*wn*x' + wn**2 * x using autograd.

    A zero residual means the network output satisfies Newton's second law for
    the damped oscillator at every supplied collocation point.
    """
    t = t.clone().detach().to(cfg.DEVICE).requires_grad_(True)
    x = model(t)
    ones = torch.ones_like(x)
    x_t = torch.autograd.grad(x, t, grad_outputs=ones, create_graph=True)[0]
    x_tt = torch.autograd.grad(x_t, t, grad_outputs=ones, create_graph=True)[0]
    return x_tt + 2.0 * cfg.ZETA * cfg.WN * x_t + (cfg.WN ** 2) * x
