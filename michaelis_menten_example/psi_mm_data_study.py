"""
Study validation error and required epochs versus training-set size
for the Michaelis-Menten manifold network.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from michaelis_menten_example.train_psi_michaelis_menten import train_once


def main():
    sample_sizes = [500, 1000, 3000, 5000, 10000, 20000]
    max_epochs = 1200
    val_loss_threshold = 5e-5

    records = []
    for n_samples in sample_sizes:
        print(f"Running Michaelis-Menten study for n_samples={n_samples}")
        out = train_once(
            n_samples=n_samples,
            max_epochs=max_epochs,
            val_loss_threshold=val_loss_threshold,
            batch_size=256,
            learning_rate=1e-3,
            seed=42,
        )
        rec = {
            "n_samples": n_samples,
            "best_val_mse": out["best_val"],
            "best_epoch": out["best_epoch"],
            "mae": out["mae"],
            "rmse": out["rmse"],
        }
        records.append(rec)
        print(rec)

    out_dir = ROOT / "output" / "mm_data_study"
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "psi_mm_data_study_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=140)
    ax.plot([r["n_samples"] for r in records], [r["best_val_mse"] for r in records], marker="o")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of training points")
    ax.set_ylabel("Best validation MSE")
    ax.set_title("Michaelis-Menten: Validation Loss vs Training Points")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "psi_mm_loss_vs_samples.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=140)
    ax.plot([r["n_samples"] for r in records], [r["best_epoch"] for r in records], marker="o")
    ax.set_xscale("log")
    ax.set_xlabel("Number of training points")
    ax.set_ylabel("Epochs to best validation MSE")
    ax.set_title("Michaelis-Menten: Epochs Needed vs Training Points")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "psi_mm_epochs_vs_samples.png", dpi=140)
    plt.close(fig)

    print(f"Saved study results: {json_path}")


if __name__ == "__main__":
    main()
