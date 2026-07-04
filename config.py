"""Global configuration for the PINN vs data-driven comparison project."""
from __future__ import annotations

import torch

SEED: int = 0

# ---- Under-damped spring-mass-damper ODE:  x'' + 2*zeta*wn*x' + wn**2 * x = 0 ----
WN: float = 2.0 * 3.141592653589793 * 0.5   # natural frequency [rad/s]  (period = 2 s)
ZETA: float = 0.08                          # damping ratio (<1 => under-damped)
T_END: float = 8.0                          # simulation horizon [s]

# Initial conditions
X0: float = 1.0
V0: float = 0.0

# ---- Data sampling ----
N_DATA: int = 12        # sparse, noisy observations (same for both models)
N_COLLOC: int = 400     # collocation points where the ODE is enforced (PINN only)
NOISE_STD: float = 0.03

# ---- Network ----
HIDDEN = (40, 40, 40, 40)
ACTIVATION = "tanh"

# ---- Training ----
LR: float = 5e-3
LR_DECAY_MILESTONES = (5000, 7000)
LR_DECAY_GAMMA: float = 0.3
ITERATIONS: int = 8000       # identical budget for both methods
EVAL_EVERY: int = 25         # sample the dense-grid error curve every N iters
PHYSICS_WEIGHT: float = 1.0
DATA_WEIGHT_PINN: float = 2.0  # balance data vs physics term for the PINN

SNAPSHOT_AT = (0, 50, 200, 500, 1000, 2000, 3500, 5000, 6500, 7500, 8000)
GIF_LATCH_SECONDS: float = 3.0   # hold the final converged frame this long before looping
GIF_FRAME_DURATION: float = 0.25  # seconds per frame (higher frame rate = smoother GIF)

DENSE_N: int = 400             # dense grid used to evaluate generalization error
ERROR_TARGET: float = 8e-2     # rel-L2 threshold used to count "iterations to converge"

# ---- Device ----
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(SEED)
