"""Render side-by-side and individual GIFs showing the fit evolving over time."""
from __future__ import annotations

import io
from pathlib import Path

import imageio.v2 as imageio
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as cfg


def _save_gif(frames: list[np.ndarray], out_path: Path, duration: float, latch: float) -> None:
    """Save frames as a looping GIF with monotonically increasing iterations,
    holding the final (converged) frame for an extra `latch` seconds before
    looping back to the start.

    Pillow is used directly because imageio's high-level ``mimsave`` normalises
    per-frame durations and deduplicates identical frames, which silently
    removes the latch. We duplicate the converged frame and save with
    ``optimize=False`` so the long effective duration is preserved.
    """
    if not frames:
        raise ValueError("Cannot save an empty GIF.")

    base_ms = max(20, int(round(duration * 1000)))         # sensible floor
    latch_ms = int(round(latch * 1000))
    latch_copies = max(1, int(round(latch_ms / base_ms)))  # duplicate final frame

    # forward progression only, then linger on the converged frame before looping
    loop_arrays = frames + [frames[-1]] * latch_copies
    durations = [base_ms] * len(loop_arrays)

    pil_frames = [Image.fromarray(arr) for arr in loop_arrays]
    pil_frames[0].save(
        str(out_path),
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0,
        optimize=False,
    )


def _style_ax(ax, title: str) -> None:
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("time  t  [s]")
    ax.set_ylabel("displacement  x(t)")
    ax.set_xlim(0.0, cfg.T_END)
    ymin, ymax = -1.15, 1.15
    ax.set_ylim(ymin, ymax)
    ax.grid(True, alpha=0.3)


def _frame_arrays(
    data_result: dict,
    pinn_result: dict,
    t_obs: np.ndarray,
    x_obs: np.ndarray,
) -> list[np.ndarray]:
    """Render every shared snapshot into an RGB side-by-side PNG (in memory)."""
    grid = data_result["dense_grid"]
    exact = data_result["exact"]
    common_iters = sorted(set(data_result["snapshots"]) & set(pinn_result["snapshots"]))

    frames: list[np.ndarray] = []
    for it in common_iters:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, result, title in (
            (axes[0], data_result, f"Data-driven  (iter {it})"),
            (axes[1], pinn_result, f"PINN  (iter {it})"),
        ):
            ax.plot(grid, exact, "k--", lw=1.4, label="exact solution", alpha=0.8)
            ax.scatter(t_obs, x_obs, c="red", s=28, zorder=5, label="observations")
            ax.plot(grid, result["snapshots"][it], "C0", lw=2.0, label="NN prediction")
            _style_ax(ax, title)
            ax.legend(loc="upper right", fontsize=8)

        err_d = float(np.linalg.norm(data_result["snapshots"][it] - exact) / (np.linalg.norm(exact) + 1e-12))
        err_p = float(np.linalg.norm(pinn_result["snapshots"][it] - exact) / (np.linalg.norm(exact) + 1e-12))
        fig.suptitle(
            f"Under-damped oscillator  |  rel-L2 error   "
            f"data-driven={err_d:.3e}    PINN={err_p:.3e}",
            fontsize=11,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=90)
        plt.close(fig)
        buf.seek(0)
        frames.append(imageio.imread(buf))
    return frames


def write_comparison_gif(
    data_result: dict,
    pinn_result: dict,
    t_obs: np.ndarray,
    x_obs: np.ndarray,
    out_path: str | Path,
    duration: float = cfg.GIF_FRAME_DURATION,
    latch: float = cfg.GIF_LATCH_SECONDS,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = _frame_arrays(data_result, pinn_result, t_obs, x_obs)
    _save_gif(frames, out_path, duration, latch)
    return out_path


def write_single_gif(
    result: dict,
    t_obs: np.ndarray,
    x_obs: np.ndarray,
    out_path: str | Path,
    label: str = "model",
    duration: float = cfg.GIF_FRAME_DURATION,
    latch: float = cfg.GIF_LATCH_SECONDS,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid = result["dense_grid"]
    exact = result["exact"]
    iters = sorted(result["snapshots"])
    frames = []
    for it in iters:
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        ax.plot(grid, exact, "k--", lw=1.4, label="exact solution", alpha=0.8)
        ax.scatter(t_obs, x_obs, c="red", s=28, zorder=5, label="observations")
        ax.plot(grid, result["snapshots"][it], "C0", lw=2.0, label="NN prediction")
        err = float(np.linalg.norm(result["snapshots"][it] - exact) / (np.linalg.norm(exact) + 1e-12))
        _style_ax(ax, f"{label}  (iter {it}, rel-L2={err:.2e})")
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=90)
        plt.close(fig)
        buf.seek(0)
        frames.append(imageio.imread(buf))
    _save_gif(frames, out_path, duration, latch)
    return out_path
