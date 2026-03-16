"""
Plot results for Experiment 1: Train/Test Split.
Reads from figures/psi_torus_experiments_results.json.
"""

from pathlib import Path
import json

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
RESULTS_FILE = FIG_DIR / "psi_torus_experiments_results.json"


def main():
    if not RESULTS_FILE.exists():
        print(f"Error: {RESULTS_FILE} not found. Run run_psi_torus_experiments.py first.")
        return

    with open(RESULTS_FILE) as f:
        data = json.load(f)

    results = data["train_split"]
    splits = [r["split"] for r in results]
    best_vals = [r["best_val_loss"] for r in results]
    epochs = [r["epochs"] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=140)

    # Bar chart: best validation MSE vs train fraction
    ax = axes[0]
    ax.bar(range(len(splits)), best_vals, color="steelblue", edgecolor="black")
    ax.set_xticks(range(len(splits)))
    ax.set_xticklabels([f"{s:.0%}" for s in splits])
    ax.set_xlabel("Train fraction")
    ax.set_ylabel("Best validation MSE")
    ax.set_yscale("log")
    ax.set_title("Effect of Train/Test Split on Validation MSE\n(n=10000, arch: 64-128-64)")

    # Bar chart: epochs to converge vs train fraction
    ax = axes[1]
    ax.bar(range(len(splits)), epochs, color="teal", alpha=0.8, edgecolor="black")
    ax.set_xticks(range(len(splits)))
    ax.set_xticklabels([f"{s:.0%}" for s in splits])
    ax.set_xlabel("Train fraction")
    ax.set_ylabel("Epochs (until early stop)")
    ax.set_title("Epochs to Convergence by Train Fraction")

    plt.tight_layout()
    out_path = FIG_DIR / "psi_torus_experiment_1_train_split.png"
    plt.savefig(out_path, dpi=140)
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
