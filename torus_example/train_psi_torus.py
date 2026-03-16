"""
WP1: Train a PyTorch DNN to approximate PsiTorus: R^2 (v1,v2) -> R^3 (x,y,z).
Saves state_dict to ILDM_models/psi_torus_net.pt.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from torus_example.projectiontorus import PsiTorus
from ildm_core.ildm_torch_models import build_psi_torus_model


def main():
    np.random.seed(42)
    torch.manual_seed(42)

    # -----------------------------------------------------------------------
    # Data: sample torus coordinates v=(v1,v2) in [0, 2*pi)^2 and map to R^3
    # -----------------------------------------------------------------------
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_samples', type=int, default=20000, help='Number of data points to train on')
    parser.add_argument('--max_epochs', type=int, default=800, help='Maximum number of training epochs')
    parser.add_argument('--val_loss_threshold', type=float, default=1e-4, help='Early stopping validation loss threshold')
    args = parser.parse_args()

    n_samples = args.n_samples
    v = np.random.uniform(0.0, 2.0 * np.pi, size=(n_samples, 2)).astype(np.float32)
    y = np.stack([np.array(PsiTorus(v[i])) for i in range(n_samples)], axis=0).astype(np.float32)

    # train/val split
    n_train = int(0.9 * n_samples)
    idx = np.random.permutation(n_samples)
    train_idx, val_idx = idx[:n_train], idx[n_train:]

    x_train, y_train = v[train_idx], y[train_idx]
    x_val, y_val = v[val_idx], y[val_idx]

    train_ds = torch.utils.data.TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    val_x = torch.from_numpy(x_val)
    val_y = torch.from_numpy(y_val)

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=256, shuffle=True)

    # -----------------------------------------------------------------------
    # Model/optimizer
    # -----------------------------------------------------------------------
    model = build_psi_torus_model()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.8, patience=30, min_lr=1e-6
    )

    # -----------------------------------------------------------------------
    # Train
    # -----------------------------------------------------------------------
    max_epochs = args.max_epochs
    val_loss_threshold = args.val_loss_threshold
    best_val = float("inf")
    train_hist, val_hist = [], []

    for epoch in range(max_epochs):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * xb.size(0)

        train_loss = running / len(train_ds)

        model.eval()
        with torch.no_grad():
            val_pred = model(val_x)
            val_loss = criterion(val_pred, val_y).item()

        scheduler.step(val_loss)
        train_hist.append(train_loss)
        val_hist.append(val_loss)

        if val_loss < best_val:
            best_val = val_loss

        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch + 1}/{max_epochs} train={train_loss:.4e} val={val_loss:.4e}")

        if val_loss <= val_loss_threshold:
            print(f"Early stopping at epoch {epoch + 1}: val_loss {val_loss:.4e} <= threshold {val_loss_threshold:.4e}")
            break

    # Always print best validation loss at the end
    print(f"Best val MSE: {best_val:.4e}")

    # -----------------------------------------------------------------------
    # Save model and diagnostics
    # -----------------------------------------------------------------------
    out_dir = Path("ILDM_models")
    out_dir.mkdir(exist_ok=True)
    fig_dir = Path("figures")
    fig_dir.mkdir(exist_ok=True)

    model_path = out_dir / "psi_torus_net.pt"
    torch.save(model.state_dict(), model_path)
    print(f"Saved model: {model_path}")
    print(f"Best val MSE: {best_val:.4e}")

    plt.figure(dpi=140)
    plt.plot(train_hist, label="train")
    plt.plot(val_hist, label="val")
    plt.yscale("log")
    plt.xlabel("epoch")
    plt.ylabel("MSE")
    plt.legend()
    plt.tight_layout()
    loss_plot = fig_dir / "psi_torus_training_curve.png"
    plt.savefig(loss_plot, dpi=140)
    plt.close()
    print(f"Saved plot: {loss_plot}")

    # Quick parity check on validation set
    with torch.no_grad():
        y_hat = model(val_x).numpy()
    fig, axs = plt.subplots(1, 3, figsize=(10, 3), dpi=140)
    labels = ["x", "y", "z"]
    for k in range(3):
        axs[k].scatter(y_val[:, k], y_hat[:, k], s=1.0, alpha=0.5)
        mn = min(y_val[:, k].min(), y_hat[:, k].min())
        mx = max(y_val[:, k].max(), y_hat[:, k].max())
        axs[k].plot([mn, mx], [mn, mx], "r-", lw=0.8)
        axs[k].set_xlabel(f"true {labels[k]}")
        axs[k].set_ylabel(f"pred {labels[k]}")
    plt.tight_layout()
    parity_plot = fig_dir / "psi_torus_parity.png"
    plt.savefig(parity_plot, dpi=140)
    plt.close()
    print(f"Saved plot: {parity_plot}")

    # 3D scatter plots: actual vs predicted torus
    from mpl_toolkits.mplot3d import Axes3D
    fig = plt.figure(figsize=(12, 6), dpi=140)
    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122, projection='3d')
    ax1.scatter(y_val[:,0], y_val[:,1], y_val[:,2], s=1.0, alpha=0.5, c='b')
    ax1.set_title('Actual Torus (Validation)')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_zlabel('z')
    ax2.scatter(y_hat[:,0], y_hat[:,1], y_hat[:,2], s=1.0, alpha=0.5, c='g')
    ax2.set_title('NN Predicted Torus (Validation)')
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_zlabel('z')
    plt.tight_layout()
    torus_3d_plot = fig_dir / "psi_torus_3d_comparison.png"
    plt.savefig(torus_3d_plot, dpi=140)
    plt.close()
    print(f"Saved plot: {torus_3d_plot}")


if __name__ == "__main__":
    main()
