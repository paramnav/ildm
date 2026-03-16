"""
Michaelis-Menten manifold model used in WP1.

We use a 3-species representation x = (S, C, P):
- S: substrate
- C: enzyme-substrate complex (fast variable)
- P: product

With E_total constant and Michaelis constant K_M,
the quasi-steady relation is

    C_eq(S) = E_total * S / (K_M + S).

A 2D chart v = (S, P) maps to the 3D manifold through

    Psi_MM(S, P) = (S, C_eq(S), P).
"""

from __future__ import annotations

import numpy as np


E_TOTAL = 1.0
K_M = 0.4
K_CAT = 1.0
K1 = 2.5
K_MINUS1 = K1 * K_M - K_CAT


def c_equilibrium(s: np.ndarray | float, e_total: float = E_TOTAL, k_m: float = K_M) -> np.ndarray:
    """Quasi-steady concentration of complex C as a function of substrate S."""
    s_arr = np.asarray(s, dtype=np.float64)
    return e_total * s_arr / (k_m + s_arr + 1e-12)


def psi_michaelis_menten(v: np.ndarray, e_total: float = E_TOTAL, k_m: float = K_M) -> np.ndarray:
    """
    Chart map Psi_MM: R^2 -> R^3.

    Parameters
    ----------
    v : array-like, shape (2,) or (N, 2)
        Coordinates (S, P).

    Returns
    -------
    y : ndarray, shape (3,) or (N, 3)
        State (S, C_eq(S), P) on the slow manifold.
    """
    arr = np.atleast_2d(np.asarray(v, dtype=np.float64))
    s = arr[:, 0]
    p = arr[:, 1]
    c = c_equilibrium(s, e_total=e_total, k_m=k_m)
    y = np.column_stack([s, c, p])
    if np.asarray(v).ndim == 1:
        return y[0]
    return y


def generate_mm_training_data(
    n_samples: int,
    s_range: tuple[float, float] = (0.0, 3.0),
    p_range: tuple[float, float] = (0.0, 3.0),
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate coordinate samples v=(S,P) and manifold targets Psi_MM(v)."""
    rng = np.random.default_rng(seed)
    s = rng.uniform(s_range[0], s_range[1], size=(n_samples, 1))
    p = rng.uniform(p_range[0], p_range[1], size=(n_samples, 1))
    v = np.concatenate([s, p], axis=1).astype(np.float32)
    y = psi_michaelis_menten(v).astype(np.float32)
    return v, y


def mm_rhs_fast_slow(t: float, state: np.ndarray, epsilon: float = 5e-3) -> np.ndarray:
    """
    Fast-slow ODE in x=(S,C,P), included for diagnostics/trajectory generation.

    dS/dt = -k_cat * C
    dP/dt =  k_cat * C
    dC/dt = (k1*(E_total - C)*S - (k_minus1 + k_cat)*C) / epsilon
    """
    s, c, p = state
    ds = -K_CAT * c
    dp = K_CAT * c
    dc = (K1 * (E_TOTAL - c) * s - (K_MINUS1 + K_CAT) * c) / epsilon
    return np.array([ds, dc, dp], dtype=np.float64)
