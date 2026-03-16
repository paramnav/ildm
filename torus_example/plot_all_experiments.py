"""
Run all three experiment plotting scripts.
Reads from figures/psi_torus_experiments_results.json and produces
figures/psi_torus_experiment_1_train_split.png
figures/psi_torus_experiment_2_n_samples.png
figures/psi_torus_experiment_3_architecture.png
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

from plot_experiment_train_split import main as plot_train_split
from plot_experiment_n_samples import main as plot_n_samples
from plot_experiment_architecture import main as plot_architecture


if __name__ == "__main__":
    plot_train_split()
    plot_n_samples()
    plot_architecture()
    print("\nAll experiment plots saved to figures/")
