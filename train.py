"""Training engine shared by both methods. Captures dense-grid snapshots for GIFs."""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np
import torch

import config as cfg
from physics import exact_solution


LossFn = Callable[[torch.nn.Module], torch.Tensor]


def _to_tensor(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.asarray(arr, dtype=np.float32))


def train(
    model: torch.nn.Module,
    loss_fn: LossFn,
    iterations: int,
    snapshot_at: tuple[int, ...] = cfg.SNAPSHOT_AT,
    dense_grid: np.ndarray | None = None,
    lr: float = cfg.LR,
    lr_milestones: tuple[int, ...] = cfg.LR_DECAY_MILESTONES,
    lr_gamma: float = cfg.LR_DECAY_GAMMA,
    eval_every: int = cfg.EVAL_EVERY,
) -> dict:
    """Run an Adam optimization loop with step LR decay at given milestones.

    For speed the dense-grid error is evaluated only every `eval_every`
    iterations (and at every requested snapshot iteration); the exact solution
    snapshot is always captured at the iterations in `snapshot_at`.

    Returns a dict with:
      - 'snapshots': {iteration -> predicted x on the dense grid}
      - 'loss_history': per-iteration total loss
      - 'error_history': relative L2 error sampled every `eval_every` iters
      - 'error_iters': the iteration index corresponding to each error sample
      - 'dense_grid': the evaluation grid
      - 'exact': the exact solution on the dense grid
    """
    if dense_grid is None:
        dense_grid = np.linspace(0.0, cfg.T_END, cfg.DENSE_N)
    exact = exact_solution(dense_grid)
    norm_exact = float(np.linalg.norm(exact)) + 1e-12

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=list(lr_milestones), gamma=lr_gamma)
    t_dense = _to_tensor(dense_grid).to(cfg.DEVICE)

    snapshot_set = set(snapshot_at)
    snapshots: Dict[int, np.ndarray] = {}
    loss_hist = np.empty(iterations, dtype=np.float64)
    err_hist: list[float] = []
    err_iters: list[int] = []

    def _eval(remember_err: bool, remember_iter: int | None) -> float:
        model.eval()
        with torch.no_grad():
            pred = model(t_dense).detach().cpu().numpy()
        rel_err = float(np.linalg.norm(pred - exact) / norm_exact)
        if remember_err:
            err_hist.append(rel_err)
            err_iters.append(remember_iter if remember_iter is not None else 0)
        return rel_err, pred

    model.eval()
    with torch.no_grad():
        snapshots[0] = model(t_dense).detach().cpu().numpy()
    err_hist.append(float(np.linalg.norm(snapshots[0] - exact) / norm_exact))
    err_iters.append(0)

    for it in range(1, iterations + 1):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model)
        loss.backward()
        opt.step()
        scheduler.step()

        loss_hist[it - 1] = float(loss.detach().cpu())

        want_snapshot = it in snapshot_set
        want_err = (it % eval_every == 0) or (it == iterations) or want_snapshot
        if want_err:
            rel_err, pred = _eval(remember_err=want_err, remember_iter=it)
            if want_snapshot:
                snapshots[it] = pred.copy()
        else:
            model.eval()

    return {
        "snapshots": snapshots,
        "loss_history": loss_hist,
        "error_history": np.asarray(err_hist, dtype=np.float64),
        "error_iters": np.asarray(err_iters, dtype=np.int64),
        "dense_grid": dense_grid,
        "exact": exact,
    }


def iterations_to_threshold(
    error_history: np.ndarray,
    error_iters: np.ndarray,
    threshold: float = cfg.ERROR_TARGET,
    sustained_window: int = 3,
) -> int | None:
    """First iteration at which the model dips below threshold sustainably.

    `error_history` is sampled at the iterations given in `error_iters`, so the
    returned value is mapped back to an actual iteration count.
    """
    below = error_history <= threshold
    if not below.any():
        return None
    # require that a window of consecutive samples stays below threshold
    for idx in range(len(below)):
        if below[idx] and all(below[idx: idx + sustained_window]):
            return int(error_iters[idx])
    return int(error_iters[int(np.argmax(below))])
