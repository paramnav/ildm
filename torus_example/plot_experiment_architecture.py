"""
Plot results for Experiment 3: Model Architecture (layers and widths).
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

    results = data["architecture"]
    arch_labels = [r["arch"] for r in results]
    best_vals = [r["best_val_loss"] for r in results]
    epochs = [r["epochs"] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=140)

    # Bar chart: best validation MSE vs architecture
    ax = axes[0]
    x_pos = range(len(arch_labels))
    ax.bar(x_pos, best_vals, color="coral", alpha=0.8, edgecolor="black")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(arch_labels, rotation=25, ha="right")
    ax.set_xlabel("Architecture")
    ax.set_ylabel("Best validation MSE")
    ax.set_yscale("log")
    ax.set_title("Effect of Model Architecture on Validation MSE\n(n=10000, split=0.9)")

    # Bar chart: epochs to converge vs architecture
    ax = axes[1]
    ax.bar(x_pos, epochs, color="darkorange", alpha=0.8, edgecolor="black")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(arch_labels, rotation=25, ha="right")
    ax.set_xlabel("Architecture")
    ax.set_ylabel("Epochs (until early stop)")
    ax.set_title("Epochs to Convergence by Architecture")

    plt.tight_layout()
    out_path = FIG_DIR / "psi_torus_experiment_3_architecture.png"
    plt.savefig(out_path, dpi=140)
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
