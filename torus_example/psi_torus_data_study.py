import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Values to test
sample_sizes = [500, 1000, 2000, 5000, 10000, 20000]
max_epochs = 1000
val_loss_threshold = 1e-4
val_losses = []
epochs_to_threshold = []

THIS_DIR = Path(__file__).resolve().parent
ILDM_ROOT = THIS_DIR.parent
TRAIN_SCRIPT = THIS_DIR / "train_psi_torus.py"
FIG_DIR = ILDM_ROOT / "figures"
OUT_DIR = ILDM_ROOT / "output" / "torus_data_study"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


for n in sample_sizes:
    print(f"Training with n_samples={n}")
    result = subprocess.run([
        sys.executable,
        str(TRAIN_SCRIPT),
        "--n_samples", str(n),
        "--max_epochs", str(max_epochs),
        "--val_loss_threshold", str(val_loss_threshold)
    ], capture_output=True, text=True, cwd=str(ILDM_ROOT))

    if result.returncode != 0:
        print(f"Run failed for n_samples={n} with code {result.returncode}")
        print(result.stderr.strip())

    # Extract best val loss and early-stop epoch from output (stdout + stderr)
    combined = f"{result.stdout}\n{result.stderr}"
    lines = combined.split("\n")
    best_val = None
    stop_epoch = max_epochs
    for line in lines:
        if "Best val MSE:" in line:
            try:
                best_val = float(line.split(":", 1)[-1].strip())
            except Exception:
                best_val = None
        if "Early stopping at epoch" in line:
            m = re.search(r"epoch\s+(\d+)", line)
            if m:
                stop_epoch = int(m.group(1))

    if best_val is None or best_val <= 0:
        print(f"Warning: No valid best_val_loss for n_samples={n}")

    val_losses.append(best_val)
    epochs_to_threshold.append(stop_epoch)
    print(f"n_samples={n}, best_val_loss={best_val}, epochs_ran={stop_epoch}")

# Plot results

# Filter out None or invalid values for plotting
plot_x = [n for n, v in zip(sample_sizes, val_losses) if v is not None and v > 0]
plot_y = [v for v in val_losses if v is not None and v > 0]
if plot_x and plot_y:
    plt.figure(dpi=140)
    plt.plot(plot_x, plot_y, marker='o')
    plt.xlabel('Number of training points')
    plt.ylabel('Best validation MSE')
    plt.title('Validation Loss vs Training Points')
    plt.xscale('log')
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'psi_torus_data_study.png', dpi=140)
    plt.close()
else:
    print("No valid data to plot.")

plot_x2 = [n for n, v in zip(sample_sizes, val_losses) if v is not None and v > 0]
plot_e2 = [e for e, v in zip(epochs_to_threshold, val_losses) if v is not None and v > 0]
if plot_x2 and plot_e2:
    plt.figure(dpi=140)
    plt.plot(plot_x2, plot_e2, marker='o')
    plt.xlabel('Number of training points')
    plt.ylabel('Epochs run')
    plt.title('Epochs Needed vs Training Points')
    plt.xscale('log')
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'psi_torus_epochs_vs_points.png', dpi=140)
    plt.close()

# Print summary
for n, loss in zip(sample_sizes, val_losses):
    print(f"n_samples={n}: best_val_loss={loss}")

min_points = None
for n, loss in zip(sample_sizes, val_losses):
    if loss is not None and loss <= val_loss_threshold:
        min_points = n
        break
if min_points:
    print(f"Minimum points needed for val_loss <= {val_loss_threshold}: {min_points}")
else:
    print("No run reached the threshold.")

rows = []
for n, loss, ep in zip(sample_sizes, val_losses, epochs_to_threshold):
    rows.append({"n_samples": n, "best_val_mse": loss, "epochs_ran": ep})

with open(OUT_DIR / "psi_torus_data_study_results.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "max_epochs": max_epochs,
            "val_loss_threshold": val_loss_threshold,
            "minimum_points_for_threshold": min_points,
            "results": rows,
        },
        f,
        indent=2,
    )

with open(OUT_DIR / "psi_torus_data_study_results.csv", "w", encoding="utf-8") as f:
    f.write("n_samples,best_val_mse,epochs_ran\n")
    for row in rows:
        f.write(f"{row['n_samples']},{row['best_val_mse']},{row['epochs_ran']}\n")
