"""
Run systematic experiments on PsiTorus training:
1. Train/test split effect
2. Number of training points
3. Model architecture (layers and widths)

Saves results to figures/psi_torus_experiments_*.png
"""

from pathlib import Path
import sys
import json

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from torus_example.projectiontorus import PsiTorus

# Torus parameters (from projectiontorus)
R1, R2 = 2.0, 0.5


def psi_torus_batch(v):
    """Vectorized PsiTorus: (N,2) -> (N,3). Much faster than per-point Python loop."""
    v1, v2 = v[:, 0], v[:, 1]
    d = R1 + R2 * np.cos(v2)
    return np.column_stack([
        d * np.cos(v1),
        d * np.sin(v1),
        R2 * np.sin(v2),
    ]).astype(np.float32)


def build_psi_torus_model_flexible(hidden_widths):
    """
    Build PsiTorusNet with configurable hidden layers.
    hidden_widths: list of int, e.g. [64, 128, 64] for 3 hidden layers.
    Architecture: 2 -> hidden[0] -> hidden[1] -> ... -> 3
    """
    class PsiTorusNetFlex(nn.Module):
        def __init__(self, widths):
            super().__init__()
            layers = []
            in_dim = 2
            for w in widths:
                layers.append(nn.Linear(in_dim, w))
                layers.append(nn.Tanh())
                in_dim = w
            layers.append(nn.Linear(in_dim, 3))
            self.net = nn.Sequential(*layers)
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        def forward(self, x):
            return self.net(x)

    return PsiTorusNetFlex(hidden_widths)


def run_single_training(
    n_samples,
    train_split,
    hidden_widths,
    max_epochs=1000,
    val_loss_threshold=1e-4,
    seed=42,
):
    """
    Run one training configuration. Returns dict with best_val_loss, epochs, train_hist, val_hist.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    v = np.random.uniform(0.0, 2.0 * np.pi, size=(n_samples, 2)).astype(np.float32)
    y = psi_torus_batch(v)

    n_train = int(train_split * n_samples)
    idx = np.random.permutation(n_samples)
    train_idx, val_idx = idx[:n_train], idx[n_train:]

    x_train, y_train = v[train_idx], y[train_idx]
    x_val, y_val = v[val_idx], y[val_idx]

    train_ds = torch.utils.data.TensorDataset(
        torch.from_numpy(x_train), torch.from_numpy(y_train)
    )
    val_x = torch.from_numpy(x_val)
    val_y = torch.from_numpy(y_val)

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=256, shuffle=True)

    model = build_psi_torus_model_flexible(hidden_widths)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.8, patience=30, min_lr=1e-6
    )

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

        if val_loss <= val_loss_threshold:
            break

    return {
        "best_val_loss": best_val,
        "epochs": len(train_hist),
        "train_hist": train_hist,
        "val_hist": val_hist,
        "n_train": n_train,
        "n_val": len(val_idx),
        "model": model,
        "hidden_widths": hidden_widths,
    }


def experiment_train_split(max_epochs=200, save_models=False, gen_pdf=False):
    """Vary train/test split (0.5, 0.7, 0.8, 0.9, 0.95). Fixed n_samples=10000, default arch."""
    print("\n=== Experiment 1: Train/Test Split ===")
    n_samples = 10000
    hidden_widths = [64, 128, 64]  # default
    splits = [0.5, 0.7, 0.9] if max_epochs < 100 else [0.5, 0.7, 0.9, 0.95]

    model_dir = ROOT / "ILDM_models"
    fig_dir = ROOT / "figures"
    model_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    results = []
    for split in splits:
        print(f"  split={split}")
        r = run_single_training(n_samples, split, hidden_widths, max_epochs=max_epochs)
        r["split"] = split
        if save_models:
            fname = f"psi_torus_split{int(split*100)}_n{n_samples}.pt"
            torch.save(r["model"].state_dict(), model_dir / fname)
            print(f"    saved {fname}")
            if gen_pdf:
                from torus_example.generate_torus_dat_pdf import generate_dat_and_pdf
                out_base = fig_dir / f"toruswithnn_split{int(split*100)}_n{n_samples}"
                generate_dat_and_pdf(model_dir / fname, str(out_base), hidden_widths, work_dir=ROOT)
        results.append(r)

    return results


def experiment_n_samples(max_epochs=200, save_models=False, gen_pdf=False):
    """Vary number of training points. Fixed split=0.9, default arch."""
    print("\n=== Experiment 2: Number of Training Points ===")
    train_split = 0.9
    hidden_widths = [64, 128, 64]
    n_samples_list = [1000, 5000, 10000] if max_epochs < 100 else [1000, 5000, 10000, 20000]

    model_dir = ROOT / "ILDM_models"
    fig_dir = ROOT / "figures"
    model_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    results = []
    for n in n_samples_list:
        print(f"  n_samples={n}")
        r = run_single_training(n, train_split, hidden_widths, max_epochs=max_epochs)
        r["n_samples"] = n
        if save_models:
            fname = f"psi_torus_split90_n{n}.pt"
            torch.save(r["model"].state_dict(), model_dir / fname)
            print(f"    saved {fname}")
            if gen_pdf:
                from torus_example.generate_torus_dat_pdf import generate_dat_and_pdf
                out_base = fig_dir / f"toruswithnn_split90_n{n}"
                generate_dat_and_pdf(model_dir / fname, str(out_base), hidden_widths, work_dir=ROOT)
        results.append(r)

    return results


def experiment_architecture(max_epochs=200):
    """Vary model architecture. Fixed n_samples=10000, split=0.9."""
    print("\n=== Experiment 3: Model Architecture ===")
    n_samples = 10000
    train_split = 0.9
    # Small architectures from [2,2] upward, then medium/large
    architectures = [
        ([2, 2], "2L-2"),
        ([2, 4], "2L-2-4"),
        ([4, 4], "2L-4"),
        ([4, 8], "2L-4-8"),
        ([8, 8], "2L-8"),
        ([8, 16], "2L-8-16"),
        ([16, 16], "2L-16"),
        ([32, 32], "2L-32"),
        ([64, 128, 64], "3L-64-128-64"),
        ([128, 128, 64], "3L-128-128-64"),
        ([64, 128, 128, 64], "4L"),
    ]
    if max_epochs < 100:
        # Quick mode: subset of architectures
        architectures = [
            ([2, 2], "2L-2"),
            ([4, 8], "2L-4-8"),
            ([16, 16], "2L-16"),
            ([64, 128, 64], "3L-64-128-64"),
        ]

    results = []
    for widths, label in architectures:
        print(f"  {label}")
        r = run_single_training(n_samples, train_split, widths, max_epochs=max_epochs)
        r["arch"] = label
        r["hidden_widths"] = widths
        results.append(r)

    return results


def plot_experiments(results_split, results_n_samples, results_arch, out_dir):
    """Create summary plots for all three experiments."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), dpi=140)

    # 1. Train split
    ax = axes[0]
    splits = [r["split"] for r in results_split]
    best_vals = [r["best_val_loss"] for r in results_split]
    ax.bar(range(len(splits)), best_vals, color="steelblue", edgecolor="black")
    ax.set_xticks(range(len(splits)))
    ax.set_xticklabels([f"{s:.0%}" for s in splits])
    ax.set_xlabel("Train fraction")
    ax.set_ylabel("Best validation MSE")
    ax.set_yscale("log")
    ax.set_title("Effect of Train/Test Split\n(n=10000, arch: 64-128-64)")

    # 2. N samples
    ax = axes[1]
    ns = [r["n_samples"] for r in results_n_samples]
    best_vals = [r["best_val_loss"] for r in results_n_samples]
    ax.bar(range(len(ns)), best_vals, color="forestgreen", alpha=0.8, edgecolor="black")
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels([f"{n}" for n in ns])
    ax.set_xlabel("Number of training points")
    ax.set_ylabel("Best validation MSE")
    ax.set_yscale("log")
    ax.set_title("Effect of Training Set Size\n(split=0.9, arch: 64-128-64)")

    # 3. Architecture
    ax = axes[2]
    arch_labels = [r["arch"] for r in results_arch]
    best_vals = [r["best_val_loss"] for r in results_arch]
    x_pos = range(len(arch_labels))
    ax.bar(x_pos, best_vals, color="coral", alpha=0.8, edgecolor="black")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(arch_labels, rotation=15, ha="right")
    ax.set_xlabel("Architecture")
    ax.set_ylabel("Best validation MSE")
    ax.set_yscale("log")
    ax.set_title("Effect of Model Architecture\n(n=10000, split=0.9)")

    plt.tight_layout()
    out_path = out_dir / "psi_torus_experiments_summary.png"
    plt.savefig(out_path, dpi=140)
    plt.close()
    print(f"Saved: {out_path}")

    # Training curves for each experiment type
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), dpi=140)

    for ax, results, title, xkey, xlabel in [
        (
            axes[0],
            results_split,
            "Training Curves: Train/Test Split",
            "split",
            "Split",
        ),
        (
            axes[1],
            results_n_samples,
            "Training Curves: N Training Points",
            "n_samples",
            "N samples",
        ),
        (
            axes[2],
            results_arch,
            "Training Curves: Architecture",
            "arch",
            "Architecture",
        ),
    ]:
        for r in results:
            label = f'{r[xkey]}' if isinstance(r[xkey], (int, float)) else str(r[xkey])
            ax.plot(r["val_hist"], label=label, alpha=0.8)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation MSE")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.legend(fontsize=8)

    plt.tight_layout()
    out_path = out_dir / "psi_torus_experiments_curves.png"
    plt.savefig(out_path, dpi=140)
    plt.close()
    print(f"Saved: {out_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Fewer epochs (50) and configs for fast test")
    parser.add_argument("--pdf", action="store_true", help="Save models and generate .dat + PDF for each config (split, n_samples)")
    args = parser.parse_args()

    fig_dir = ROOT / "figures"
    fig_dir.mkdir(exist_ok=True)

    max_epochs = 1000  # early stop when val_loss <= 1e-4
    save_and_pdf = args.pdf

    results_split = experiment_train_split(max_epochs=max_epochs, save_models=save_and_pdf, gen_pdf=save_and_pdf)
    results_n_samples = experiment_n_samples(max_epochs=max_epochs, save_models=save_and_pdf, gen_pdf=save_and_pdf)
    results_arch = experiment_architecture(max_epochs=max_epochs)

    # Convert to serializable format for JSON
    def sanitize(r):
        out = {k: v for k, v in r.items() if k not in ("train_hist", "val_hist", "model")}
        out["best_val_loss"] = float(out["best_val_loss"])
        if "hidden_widths" in out:
            out["hidden_widths"] = list(out["hidden_widths"])
        return out

    results_data = {
        "train_split": [sanitize(r) for r in results_split],
        "n_samples": [sanitize(r) for r in results_n_samples],
        "architecture": [sanitize(r) for r in results_arch],
    }
    with open(fig_dir / "psi_torus_experiments_results.json", "w") as f:
        json.dump(results_data, f, indent=2)
    print(f"\nSaved results: {fig_dir}/psi_torus_experiments_results.json")

    plot_experiments(results_split, results_n_samples, results_arch, fig_dir)
    print("\nDone.")


if __name__ == "__main__":
    main()
