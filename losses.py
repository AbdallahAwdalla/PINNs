"""Loss functions for the data-driven and the physics-informed models."""
from __future__ import annotations

import numpy as np
import torch

import config as cfg
from physics import ode_residual


def _to_tensor(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(cfg.DEVICE)


def data_driven_loss(t_obs: np.ndarray, x_obs: np.ndarray):
    """Pure regression: MSE between network output and observed data points."""
    t_t = _to_tensor(t_obs)
    x_t = _to_tensor(x_obs)
    criterion = torch.nn.MSELoss()

    def loss(model: torch.nn.Module) -> torch.Tensor:
        pred = model(t_t)
        return criterion(pred, x_t)

    return loss


def pinn_loss(t_obs: np.ndarray, x_obs: np.ndarray, t_colloc: np.ndarray):
    """Physics-informed loss = data MSE + lambda * mean squared ODE residual.

    The data term anchors the solution to observations (and the initial
    condition); the physics term forces the network to satisfy Newton's law at
    many collocation points across the whole domain, not just where data exist.
    """
    t_t = _to_tensor(t_obs)
    x_t = _to_tensor(x_obs)
    t_c = _to_tensor(t_colloc)
    criterion = torch.nn.MSELoss()

    def loss(model: torch.nn.Module) -> torch.Tensor:
        pred = model(t_t)
        data_term = criterion(pred, x_t)

        residual = ode_residual(model, t_c)
        physics_term = torch.mean(residual ** 2)

        return cfg.DATA_WEIGHT_PINN * data_term + cfg.PHYSICS_WEIGHT * physics_term

    return loss
