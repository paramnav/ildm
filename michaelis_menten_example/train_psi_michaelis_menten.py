"""
Train a PyTorch DNN to approximate the Michaelis-Menten manifold chart
Psi_MM: (S, P) -> (S, C_eq(S), P).
"""

from __future__ import annotations

import argparse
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

from ildm_core.ildm_torch_models import build_psi_michaelis_menten_model
from michaelis_menten_example.projection_michaelis_menten import generate_mm_training_data


def train_once(
    n_samples: int,
    max_epochs: int,
    val_loss_threshold: float,
    batch_size: int,
    learning_rate: float,
    seed: int,
):
    np.random.seed(seed)
    torch.manual_seed(seed)

    x, y = generate_mm_training_data(n_samples=n_samples, seed=seed)

    n_train = int(0.9 * n_samples)
    idx = np.random.permutation(n_samples)
    train_idx, val_idx = idx[:n_train], idx[n_train:]

    x_train, y_train = x[train_idx], y[train_idx]
    x_val, y_val = x[val_idx], y[val_idx]

    train_ds = torch.utils.data.TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    val_x = torch.from_numpy(x_val)
    val_y = torch.from_numpy(y_val)

    model = build_psi_michaelis_menten_model()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.8, patience=20, min_lr=1e-6
    )

    train_hist, val_hist = [], []
    best_val = float("inf")
    best_epoch = 0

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
            best_epoch = epoch + 1

        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch + 1}/{max_epochs} train={train_loss:.4e} val={val_loss:.4e}")

        if val_loss <= val_loss_threshold:
            print(
                f"Early stopping at epoch {epoch + 1}: val_loss {val_loss:.4e} <= threshold {val_loss_threshold:.4e}"
            )
            break

    with torch.no_grad():
        y_hat = model(val_x).numpy()

    mae = float(np.mean(np.abs(y_hat - y_val)))
    rmse = float(np.sqrt(np.mean((y_hat - y_val) ** 2)))

    return {
        "model": model,
        "x_val": x_val,
        "y_val": y_val,
        "y_hat": y_hat,
        "train_hist": train_hist,
        "val_hist": val_hist,
        "best_val": float(best_val),
        "best_epoch": int(best_epoch),
        "mae": mae,
        "rmse": rmse,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_samples", type=int, default=10000)
    parser.add_argument("--max_epochs", type=int, default=600)
    parser.add_argument("--val_loss_threshold", type=float, default=5e-5)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = train_once(
        n_samples=args.n_samples,
        max_epochs=args.max_epochs,
        val_loss_threshold=args.val_loss_threshold,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )

    out_dir = ROOT / "ILDM_models"
    fig_dir = ROOT / "figures"
    out_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    model_path = out_dir / "psi_michaelis_menten_net.pt"
    torch.save(result["model"].state_dict(), model_path)

    plt.figure(dpi=140)
    plt.plot(result["train_hist"], label="train")
    plt.plot(result["val_hist"], label="val")
    plt.yscale("log")
    plt.xlabel("epoch")
    plt.ylabel("MSE")
    plt.legend()
    plt.tight_layout()
    curve_path = fig_dir / "psi_michaelis_menten_training_curve.png"
    plt.savefig(curve_path, dpi=140)
    plt.close()

    fig, axs = plt.subplots(1, 3, figsize=(10, 3), dpi=140)
    labels = ["S", "C", "P"]
    for k in range(3):
        axs[k].scatter(result["y_val"][:, k], result["y_hat"][:, k], s=1.2, alpha=0.5)
        mn = min(result["y_val"][:, k].min(), result["y_hat"][:, k].min())
        mx = max(result["y_val"][:, k].max(), result["y_hat"][:, k].max())
        axs[k].plot([mn, mx], [mn, mx], "r-", lw=0.8)
        axs[k].set_xlabel(f"true {labels[k]}")
        axs[k].set_ylabel(f"pred {labels[k]}")
    plt.tight_layout()
    parity_path = fig_dir / "psi_michaelis_menten_parity.png"
    plt.savefig(parity_path, dpi=140)
    plt.close()

    print(f"Saved model: {model_path}")
    print(f"Saved plot: {curve_path}")
    print(f"Saved plot: {parity_path}")
    print(f"Best val MSE: {result['best_val']:.4e} at epoch {result['best_epoch']}")
    print(f"Validation MAE: {result['mae']:.4e}")
    print(f"Validation RMSE: {result['rmse']:.4e}")


if __name__ == "__main__":
    main()
