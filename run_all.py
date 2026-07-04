"""End-to-end driver: train both models, render GIFs, and emit an analysis report.

Run:    python run_all.py
Outputs land in ./results (gifs + a convergence PNG + a summary txt).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import config as cfg
from data import collocation_points, dense_grid, make_seed, observation_points
from losses import data_driven_loss, pinn_loss
from make_gif import write_comparison_gif, write_single_gif
from model import make_model
from physics import exact_solution
from train import iterations_to_threshold, train

RESULTS = Path(__file__).parent / "results"


def _plot_convergence(data_result: dict, pinn_result: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.semilogy(data_result["error_iters"], data_result["error_history"], label="data-driven (MSE only)", lw=1.6)
    ax.semilogy(pinn_result["error_iters"], pinn_result["error_history"], label="PINN (MSE + physics)", lw=1.6)
    ax.axhline(cfg.ERROR_TARGET, color="k", ls=":", label=f"target = {cfg.ERROR_TARGET:.0e}")
    ax.set_xlabel("iteration")
    ax.set_ylabel("relative L2 error vs exact solution")
    ax.set_title("Convergence: why PINNs need far fewer iterations")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def _write_report(
    report: dict,
    out: Path,
) -> None:
    data_iters_str = "never reached" if report["data_iters"] is None else str(report["data_iters"])
    pinn_iters_str = "never reached" if report["pinn_iters"] is None else str(report["pinn_iters"])
    lines = [
        "PINN vs Data-driven comparison  (under-damped spring-mass-damper)",
        "=" * 64,
        f"System:   x'' + 2*zeta*wn*x' + wn^2*x = 0   |  wn={cfg.WN:.4f} rad/s,  zeta={cfg.ZETA}",
        f"Horizon:  t in [0, {cfg.T_END}] s   |  observations: {cfg.N_DATA} (noise std={cfg.NOISE_STD})",
        f"Collocation points (PINN only): {cfg.N_COLLOC}",
        f"Network:  MLP{cfg.HIDDEN} with {cfg.ACTIVATION}   |  optimizer: Adam (lr={cfg.LR})",
        "",
        "Results (relative L2 error on a dense grid vs exact solution):",
        f"  data-driven final error : {report['data_final_error']:.3e}",
        f"  PINN          final error : {report['pinn_final_error']:.3e}",
        "",
        f"Iterations to reach error < {cfg.ERROR_TARGET:.0e} (sustained):",
        f"  data-driven : {data_iters_str}",
        f"  PINN        : {pinn_iters_str}",
    ]
    if report["data_iters"] and report["pinn_iters"]:
        speedup = report["data_iters"] / report["pinn_iters"]
        lines.append(f"  speed-up    : {speedup:.1f}x fewer iterations for the PINN")
    lines += [
        "",
        "Why does the data-driven model need many more iterations (and often never converges)?",
        "  * With only a handful of noisy samples the MSE loss has no gradient signal",
        "    *between* the data points, so the network is free to drift / overfit there.",
        "  * The PINN adds the ODE residual r = x'' + 2*zeta*wn*x' + wn^2*x enforced at",
        "    hundreds of collocation points. This physics term supplies gradient everywhere",
        "    on the domain, pulling the function toward the true manifold of solutions",
        "    immediately, so far fewer iterations are needed to match the exact curve.",
    ]
    out.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    make_seed(cfg.SEED)
    RESULTS.mkdir(parents=True, exist_ok=True)

    t_obs, x_obs = observation_points()
    t_colloc = collocation_points()
    grid = dense_grid()
    exact = exact_solution(grid)

    np.save(RESULTS / "obs_t.npy", t_obs)
    np.save(RESULTS / "obs_x.npy", x_obs)
    np.save(RESULTS / "exact_grid.npy", grid)
    np.save(RESULTS / "exact_x.npy", exact)

    print(f"[info] device = {cfg.DEVICE}")
    print(f"[info] training data-driven model ({cfg.ITERATIONS} iters)...")
    data_model = make_model(cfg.SEED)
    data_result = train(
        data_model,
        data_driven_loss(t_obs, x_obs),
        iterations=cfg.ITERATIONS,
        dense_grid=grid,
    )

    print(f"[info] training PINN ({cfg.ITERATIONS} iters)...")
    pinn_model = make_model(cfg.SEED)
    pinn_result = train(
        pinn_model,
        pinn_loss(t_obs, x_obs, t_colloc),
        iterations=cfg.ITERATIONS,
        dense_grid=grid,
    )

    data_iters = iterations_to_threshold(data_result["error_history"], data_result["error_iters"])
    pinn_iters = iterations_to_threshold(pinn_result["error_history"], pinn_result["error_iters"])

    report = {
        "data_final_error": float(data_result["error_history"][-1]),
        "pinn_final_error": float(pinn_result["error_history"][-1]),
        "data_iters": data_iters,
        "pinn_iters": pinn_iters,
    }
    print("[info] report:", report)

    np.savez(RESULTS / "histories.npz",
             data_err=data_result["error_history"], data_it=data_result["error_iters"],
             pinn_err=pinn_result["error_history"], pinn_it=pinn_result["error_iters"])

    print("[info] rendering GIFs...")
    write_single_gif(data_result, t_obs, x_obs, RESULTS / "fit_datadriven.gif", label="data-driven")
    write_single_gif(pinn_result, t_obs, x_obs, RESULTS / "fit_pinn.gif", label="PINN")
    write_comparison_gif(data_result, pinn_result, t_obs, x_obs, RESULTS / "comparison.gif")

    _plot_convergence(data_result, pinn_result, RESULTS / "convergence.png")
    _write_report(report, RESULTS / "report.txt")

    print(f"[done] outputs written to: {RESULTS.resolve()}")
    for p in sorted(RESULTS.iterdir()):
        print("   -", p.name)


if __name__ == "__main__":
    main()
