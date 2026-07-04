"""Generate the (shared) observation dataset and the PINN collocation grid."""
from __future__ import annotations

import numpy as np
import torch

import config as cfg
from physics import exact_solution


def make_seed(seed: int = cfg.SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def observation_points(seed: int = cfg.SEED) -> tuple[np.ndarray, np.ndarray]:
    """Sparse, slightly noisy observations (identical for both models)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, cfg.T_END, cfg.N_DATA)
    x_clean = exact_solution(t)
    x_noisy = x_clean + rng.normal(scale=cfg.NOISE_STD, size=t.shape)
    x_noisy[0] = cfg.X0          # enforce exact initial position
    return t, x_noisy


def collocation_points(seed: int = cfg.SEED + 1) -> np.ndarray:
    """Times at which the PINN enforces the physics residual."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.0, cfg.T_END, size=cfg.N_COLLOC)
    t = np.sort(t)
    return t


def dense_grid(n: int = cfg.DENSE_N) -> np.ndarray:
    return np.linspace(0.0, cfg.T_END, n)
