# PINN vs Data-Driven — Under-damped Spring-Mass-Damper

This project compares two ways to fit a neural network to the response of an
**under-damped spring-mass-damper** system and shows, visually and numerically,
why a **Physics-Informed Neural Network (PINN)** needs **far fewer iterations**
than a plain data-driven network trained only with a mean-squared-error loss.

The governing equation (per unit mass):

```
x''(t) + 2*zeta*wn*x'(t) + wn^2 * x(t) = 0     with 0 < zeta < 1  (under-damped)
```

The closed-form solution used as ground truth is an exponentially-decaying
oscillation. See `physics.py`.

---

## What it does

1. Generates a small set of **sparse, slightly noisy observations** (the same
   12 points are given to both models).
2. Trains two **identical** networks (same width, depth, optimizer, learning
   rate) — the *only* difference is the loss function:
   * **Data-driven**: `L = MSE(network(t_obs), x_obs)`
   * **PINN**: `L = MSE(network(t_obs), x_obs) + mean( ODE_residual ^2 )` where
     the residual is evaluated at 400 collocation points via `torch.autograd`.
3. Saves dense-grid snapshots at fixed iterations and renders GIFs:
   * `results/fit_datadriven.gif`
   * `results/fit_pinn.gif`
   * `results/comparison.gif` (side-by-side)
4. Plots the convergence curves (`results/convergence.png`) and writes a short
   summary (`results/report.txt`) including **iterations-to-threshold** and the
   resulting speed-up factor.

---

## Why does the data-driven model need many more iterations?

* With only a handful of samples the MSE loss has **no gradient signal between
  the data points**, so the network is free to drift or over-fit there. It only
  learns the oscillation where it has direct supervision, which is slow.
* The PINN adds the **ODE residual** enforced at hundreds of collocation points
  across the whole time domain. This physics term supplies a gradient
  *everywhere*, pulling the function onto the manifold of solutions of Newton's
  law immediately. The network therefore matches the exact curve in many fewer
  iterations and generalizes far better between the noisy samples.

---

## Run

```bash
pip install -r requirements.txt
python run_all.py
```

All outputs are written to `./results/`. Edit `config.py` to change the system
parameters, the number of observations, the network size, the iteration budget,
and the snapshot schedule.

---

## File map

| File | Purpose |
|------|---------|
| `config.py`   | All hyper-parameters and system constants |
| `physics.py`  | Exact solution + autograd ODE residual helper |
| `data.py`     | Observation, collocation and dense-grid sampling |
| `model.py`    | The shared MLP (identical for both methods) |
| `losses.py`   | Data-driven loss and PINN loss builders |
| `train.py`    | Adam training loop with snapshot capture + threshold metric |
| `make_gif.py` | Side-by-side and single-model GIF rendering |
| `run_all.py`  | End-to-end driver (run this) |
