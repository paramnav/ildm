"""
ILDM chemistry example: fast/slow reaction dynamics and neural network manifold learning

Concept (same as torus):
  - MANIFOLD = slow process. In chemistry: quasi-steady-state / equilibrium surface
    where the slow reactions (or flow) govern evolution.
  - OFF-MANIFOLD = fast process. Concentrations quickly relax onto the manifold
    (fast reactions, or fast time scale).

  So: point outside manifold --> reaches manifold very quickly (fast).
      Once on manifold --> evolution is slow (slow dynamics on the manifold).

This example uses a toy 3-species "reaction" in R^3 with a 2D slow manifold:
  - State (u, v, w). Slow manifold: w = phi(u,v) = u*v (2D surface in 3D).
  - Fast:  w relaxes to u*v (like fast equilibrium A <-> B).
  - Slow:  (u,v) evolve (e.g. decay); motion on the manifold.

Neural network: learns the map from low dimension (u,v) to high dimension (u,v,w)
on the manifold, i.e. Psi: (u,v) -> (u, v, phi(u,v)).
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import ode
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Chemistry-like fast/slow system (analytical)
# ---------------------------------------------------------------------------

# Slow manifold: w = phi(u, v). Two "slow" species u,v; one "fast" species w
# that is slaved to u,v (quasi-steady-state).
def phi_manifold(u, v):
    """Manifold: w = u*v (2D surface in 3D)."""
    return u * v

def Psi_analytical(xi):
    """Map from low-dim (u,v) to high-dim on manifold: (u,v) -> (u, v, u*v)."""
    u, v = xi[0], xi[1]
    return np.array([u, v, phi_manifold(u, v)])

def projection_analytical(state):
    """Project state (u,v,w) onto manifold: (u,v,w) -> (u, v, u*v)."""
    u, v, w = state[0], state[1], state[2]
    return np.array([u, v, phi_manifold(u, v)])

def dPsi_analytical(xi):
    """Jacobian of Psi w.r.t. (u,v): 3x2 matrix."""
    u, v = xi[0], xi[1]
    # d/du (u,v,uv) = (1,0,v), d/dv = (0,1,u)
    return np.array([[1., 0.], [0., 1.], [v, u]])

# Slow vector field in (u,v): e.g. du/dt = -u, dv/dt = -v (decay)
omega_slow = np.array([-1.0, -0.5])  # slow evolution rates for (u,v)

def slow_rhs(xi):
    """Slow dynamics in low-dim: d(u,v)/dt."""
    return omega_slow * xi  # [-u, -0.5*v]

def DerivativePsiVector_analytical(pr):
    """Derivative of Psi times slow velocity: tangent vector on manifold in R^3."""
    A = dPsi_analytical(pr[:2])
    v_slow = slow_rhs(pr[:2])
    return A @ v_slow  # 3x2 @ 2x1 -> 3

# Full ODE: fast (pull to manifold) + slow (move on manifold)
# d/dt state = slow_vector(projection(state)) + gamma * (projection(state) - state)
# Same structure as ildm.py: F = DerivativePsiVector(pr) + gamma*(pr - state)
gamma_fast = 1e2  # strength of fast relaxation to manifold

def F_chemistry(t, state):
    pr = projection_analytical(state)
    slow_part = DerivativePsiVector_analytical(pr)
    fast_part = gamma_fast * (pr - state)
    return slow_part + fast_part


# ---------------------------------------------------------------------------
# 2. Integrate and show: off-manifold --> fast to manifold --> slow on manifold
# ---------------------------------------------------------------------------

def run_trajectory(y0, t_end=5.0, dt=1e-3, out_file=None):
    """Integrate ILDM ODE from y0; return t, states, and distances to manifold."""
    r = ode(F_chemistry).set_integrator("vode", method="bdf")
    r.set_initial_value(y0, 0.0)
    t_list, states, dist_list = [], [], []
    while r.successful() and r.t < t_end:
        t_list.append(r.t)
        state = np.array(r.y)
        states.append(state.copy())
        pr = projection_analytical(state)
        dist_list.append(np.linalg.norm(state - pr))
        r.integrate(r.t + dt)
    states = np.array(states)
    t_list = np.array(t_list)
    dist_list = np.array(dist_list)
    if out_file:
        np.savetxt(out_file, np.column_stack([t_list, states]), header="t u v w")
    return t_list, states, dist_list


# ---------------------------------------------------------------------------
# 3. Neural network (PyTorch): learn Psi (low -> high) from data
# ---------------------------------------------------------------------------

def train_nn_manifold(n_samples=5000, epochs=200, save_path=None):
    """Train a small PyTorch NN to approximate Psi: (u,v) -> (u, v, u*v)."""
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
    except ImportError:
        print("PyTorch not installed; skipping NN training. Install with: pip install torch")
        return None

    # Training data: random (u,v) in [-2,2], target (u, v, u*v)
    np.random.seed(42)
    torch.manual_seed(42)
    xi = np.random.uniform(-2, 2, (n_samples, 2)).astype(np.float32)
    y = np.column_stack([xi[:, 0], xi[:, 1], xi[:, 0] * xi[:, 1]]).astype(np.float32)

    class PsiNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(2, 32),
                nn.ReLU(),
                nn.Linear(32, 32),
                nn.ReLU(),
                nn.Linear(32, 3),
            )

        def forward(self, x):
            return self.net(x)

    model = PsiNet()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    x_t = torch.from_numpy(xi)
    y_t = torch.from_numpy(y)
    dataset = torch.utils.data.TensorDataset(x_t, y_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)

    model.train()
    for epoch in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_path)
    return model


def Psi_nn(model, xi):
    """NN prediction of Psi(xi). xi can be (2,) or (n,2). model is PyTorch."""
    import torch
    xi = np.atleast_2d(xi).astype(np.float32)
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(xi)).numpy()
    return out.reshape(-1, 3)


# ---------------------------------------------------------------------------
# 4. Plot: fast collapse to manifold, then slow evolution
# ---------------------------------------------------------------------------

def main():
    print("ILDM chemistry example: fast (collapse to manifold) + slow (evolution on manifold)")
    print("Manifold: w = u*v (2D surface in 3D). Same idea as torus = slow manifold.\n")

    # Initial condition OFF the manifold (like a point outside the torus)
    # (u,v,w) with w != u*v so it must relax quickly to the manifold
    y0_off = np.array([1.5, 1.0, -0.5])  # w=-0.5, but on manifold w = 1.5*1 = 1.5
    dist0 = np.linalg.norm(y0_off - projection_analytical(y0_off))
    print(f"Initial state off manifold: {y0_off}, distance to manifold = {dist0:.4f}")

    t, states, dist = run_trajectory(y0_off, t_end=4.0, dt=2e-4)
    print(f"After t={t[-1]:.2f}: distance to manifold = {dist[-1]:.2e} (should be small)")
    print("(Fast dynamics pull state onto manifold; then slow dynamics along it.)\n")

    # Plot 1: distance to manifold vs time (fast then slow)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.semilogy(t, dist + 1e-12, "b-", lw=2)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Distance to manifold")
    ax.set_title("Fast phase: state reaches manifold quickly")
    ax.grid(True, alpha=0.3)

    # Plot 2: trajectory in 3D (and manifold)
    u, v = np.meshgrid(np.linspace(-0.5, 1.5, 15), np.linspace(-0.5, 1.0, 12))
    w_manifold = phi_manifold(u, v)
    ax3d = fig.add_subplot(1, 2, 2, projection="3d")
    ax3d.plot_surface(u, v, w_manifold, alpha=0.3, color="gray")
    ax3d.plot(states[:, 0], states[:, 1], states[:, 2], "b-", lw=2, label="Trajectory")
    ax3d.scatter(*y0_off, color="red", s=80, label="Initial (off manifold)")
    ax3d.scatter(*states[-1], color="green", s=80, label="Final (on manifold)")
    ax3d.set_xlabel("$u$")
    ax3d.set_ylabel("$v$")
    ax3d.set_zlabel("$w$")
    ax3d.set_title("Trajectory: fast to manifold, then slow on it")
    ax3d.legend()
    plt.tight_layout()
    out_plot = Path(__file__).parent / "ildm_chemistry_trajectory.png"
    plt.savefig(out_plot, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved trajectory plot: {out_plot}\n")

    # Optional: train NN (PyTorch) and compare
    save_path = Path(__file__).parent / "ILDM_models" / "chemistry_manifold_psi.pt"
    print("Training NN (PyTorch) to learn manifold map Psi: (u,v) -> (u, v, u*v) ...")
    model = train_nn_manifold(n_samples=3000, epochs=150, save_path=save_path)
    if model is not None:
        test_xi = np.array([[1.0, 0.5], [0.2, -0.3]])
        pred = Psi_nn(model, test_xi)
        true = np.array([Psi_analytical(pt) for pt in test_xi])
        err = np.linalg.norm(pred - true, axis=1)
        print(f"NN vs analytical Psi at 2 points: max error = {err.max():.2e}")
        print(f"Saved NN model: {save_path}")
        print("\nYes: neural networks can learn the mapping from lower dimension to higher dimension (on the manifold).")
        print("In chemistry: slow manifold = where slow reactions live; fast = relaxation onto it.")

    return t, states, dist


if __name__ == "__main__":
    main()
