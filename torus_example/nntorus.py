"""
Train a PyTorch DNN to approximate DerivativePsiTorus: R^3 (point on torus) -> 3x2 Jacobian (flattened 6).
Data: sample points on the torus (via PsiTorus) and targets from analytic DerivativePsiTorus.
Saves state_dict to ILDM_models/derivative_psi_torus_net.pt for use in ildm_nn.py.
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim

from torus_example.projectiontorus import PsiTorus, DerivativePsiTorus
from ildm_core.ildm_torch_models import build_derivative_psi_torus_model

# ---------------------------------------------------------------------------
# Data generation (match original: points on torus -> derivative targets)
# ---------------------------------------------------------------------------
np.random.seed(42)
torch.manual_seed(42)

nx = 10000  # number of samples
# Sample in parameter space [0, 2*pi)^2, then map to torus
xi = np.random.uniform(0.0, 1.0, (3, nx)) * 2.0 * np.pi
# xi has 3 rows but we use 2 params; take first two rows for (v1,v2)
xi_2 = xi[:2, :]  # (2, nx)

# Points on torus: x_data shape (nx, 3)
y_list = [np.array(PsiTorus(xi_2[:, i])) for i in range(nx)]
x_data = np.stack(y_list, axis=0).astype(np.float32)  # (nx, 3)

# Targets: DerivativePsiTorus returns (3,2), flatten to (6,)
t0 = np.array(DerivativePsiTorus(x_data[0])).flatten()
t_list = [t0]
for i in range(1, x_data.shape[0]):
    t_list.append(np.array(DerivativePsiTorus(x_data[i])).flatten())
y_data = np.stack(t_list, axis=0).astype(np.float32)  # (nx, 6)

# ---------------------------------------------------------------------------
# PyTorch dataset and dataloader
# ---------------------------------------------------------------------------
dataset = torch.utils.data.TensorDataset(
    torch.from_numpy(x_data),
    torch.from_numpy(y_data),
)
batch_size = 500
loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

# ---------------------------------------------------------------------------
# Model, loss, optimizer
# ---------------------------------------------------------------------------
model = build_derivative_psi_torus_model()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# Optional: reduce LR on plateau (like original Keras)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.8, patience=50, min_lr=1e-6
)

# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
n_epochs = 5000
best_loss = float("inf")
for epoch in range(n_epochs):
    model.train()
    running_loss = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * xb.size(0)
    mean_loss = running_loss / len(dataset)
    scheduler.step(mean_loss)
    if (epoch + 1) % 200 == 0:
        print(f"Epoch {epoch+1}/{n_epochs}, loss={mean_loss:.4e}")
    if mean_loss < best_loss:
        best_loss = mean_loss

# ---------------------------------------------------------------------------
# Save model
# ---------------------------------------------------------------------------
out_dir = Path("ILDM_models")
out_dir.mkdir(exist_ok=True)
model_path = out_dir / "derivative_psi_torus_net.pt"
torch.save(model.state_dict(), model_path)
print(f"Saved PyTorch torus derivative model to {model_path}")

# ---------------------------------------------------------------------------
# Quick validation: predicted vs analytic on a test set
# ---------------------------------------------------------------------------
n_test = max(100, nx // 100)
idx = np.random.choice(nx, size=n_test, replace=False)
x_test = x_data[idx]
y_orig = y_data[idx]

model.eval()
with torch.no_grad():
    y_pred = model(torch.from_numpy(x_test)).numpy()

fig, axs = plt.subplots(3, 2, dpi=150)
for i in range(3):
    for j in range(2):
        k = i * 2 + j
        axs[i, j].scatter(y_orig[:, k], y_pred[:, k], s=0.5, alpha=0.7)
        axs[i, j].plot([y_orig[:, k].min(), y_orig[:, k].max()], [y_orig[:, k].min(), y_orig[:, k].max()], "r-", lw=0.5)
        axs[i, j].set_xlabel("analytic")
        axs[i, j].set_ylabel("NN")
axs[0, 0].set_title("DerivativePsiTorus: NN vs analytic (flattened 3x2)")
plt.tight_layout()
plt.savefig("ILDM_models/torus_nn_vs_analytic.png", dpi=120, bbox_inches="tight")
plt.close()
print("Validation plot saved to ILDM_models/torus_nn_vs_analytic.png")
