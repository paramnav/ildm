"""
Ozone manifold model used in WP1.

We use a 3-species atmospheric chemistry state x = (O, O2, O3).
The fast species O follows a photostationary equilibrium from

    O3 --J--> O2 + O
    O + O2 --k1--> O3
    O + O3 --k3--> 2 O2

Setting fast balance dO/dt = 0 gives

    O_eq(O2, O3) = J * O3 / (k1 * O2 + k3 * O3).

A 2D chart v = (O3, O2) maps to the 3D manifold through

    Psi_O3(v) = (O_eq(O2, O3), O2, O3).
"""

from __future__ import annotations

import numpy as np


J_PHOTO = 1.2
K1 = 0.9
K3 = 0.35


def o_equilibrium(o3: np.ndarray | float, o2: np.ndarray | float) -> np.ndarray:
    """Photostationary approximation of atomic oxygen concentration O."""
    o3_arr = np.asarray(o3, dtype=np.float64)
    o2_arr = np.asarray(o2, dtype=np.float64)
    denom = K1 * o2_arr + K3 * o3_arr + 1e-12
    return J_PHOTO * o3_arr / denom


def psi_ozone(v: np.ndarray) -> np.ndarray:
    """
    Chart map Psi_O3: R^2 -> R^3.

    Parameters
    ----------
    v : array-like, shape (2,) or (N, 2)
        Coordinates (O3, O2).

    Returns
    -------
    y : ndarray, shape (3,) or (N, 3)
        State (O_eq(O2,O3), O2, O3) on the slow manifold.
    """
    arr = np.atleast_2d(np.asarray(v, dtype=np.float64))
    o3 = arr[:, 0]
    o2 = arr[:, 1]
    o = o_equilibrium(o3, o2)
    y = np.column_stack([o, o2, o3])
    if np.asarray(v).ndim == 1:
        return y[0]
    return y


def generate_ozone_training_data(
    n_samples: int,
    o3_range: tuple[float, float] = (0.02, 2.5),
    o2_range: tuple[float, float] = (0.5, 5.0),
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate coordinate samples v=(O3,O2) and manifold targets Psi_O3(v)."""
    rng = np.random.default_rng(seed)
    o3 = rng.uniform(o3_range[0], o3_range[1], size=(n_samples, 1))
    o2 = rng.uniform(o2_range[0], o2_range[1], size=(n_samples, 1))
    v = np.concatenate([o3, o2], axis=1).astype(np.float32)
    y = psi_ozone(v).astype(np.float32)
    return v, y


def ozone_rhs_fast_slow(t: float, state: np.ndarray, epsilon: float = 2e-3) -> np.ndarray:
    """
    Fast-slow ODE in x=(O,O2,O3), included for diagnostics/trajectory generation.

    dO/dt  = (J*O3 - k1*O*O2 - k3*O*O3) / epsilon
    dO3/dt = k1*O*O2 - J*O3 - k3*O*O3
    dO2/dt = -k1*O*O2 + J*O3 + 2*k3*O*O3
    """
    o, o2, o3 = state
    reaction_balance = J_PHOTO * o3 - K1 * o * o2 - K3 * o * o3
    do = reaction_balance / epsilon
    do3 = K1 * o * o2 - J_PHOTO * o3 - K3 * o * o3
    do2 = -K1 * o * o2 + J_PHOTO * o3 + 2.0 * K3 * o * o3
    return np.array([do, do2, do3], dtype=np.float64)
