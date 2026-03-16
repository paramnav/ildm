"""
Generate .dat files and PDFs for torus NN models (like toruswithnn.pdf).
Uses the same trajectory as torus.py: ODE dy/dt=w in (v1,v2) space.
Maps (v1,v2) through PsiTorusNet to get (x,y,z), writes t,x,y,z for gnuplot.

Usage:
  python generate_torus_dat_pdf.py --model ILDM_models/psi_torus_net.pt --output figures/toruswithnn
  python generate_torus_dat_pdf.py  # uses defaults

Or run for multiple configs from run_psi_torus_experiments (models must be saved first).
"""

from pathlib import Path
import sys
import subprocess
import argparse

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import from same package (run from ildm: python torus_example/generate_torus_dat_pdf.py)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_psi_torus_experiments import build_psi_torus_model_flexible


def generate_torus_trajectory(t1=1e3, dt=0.1, seed=42):
    """Generate (t, v1, v2) trajectory via ODE dy/dt = w, same as torus.py."""
    from scipy.integrate import ode
    np.random.seed(seed)
    w = np.array([0.1, 0.53], dtype=np.float64)

    def myw(t, state):
        return w

    def jac(t, state):
        return [[0.0, 0.0], [0.0, 0.0]]

    r = ode(myw, jac).set_integrator("vode", method="bdf", with_jacobian=True)
    r.set_initial_value([0.0, 0.0], 0.0)
    traj = []
    while r.successful() and r.t < t1:
        traj.append((r.t, float(r.y[0]), float(r.y[1])))
        r.integrate(r.t + dt)
    return np.array(traj)


def generate_full_torus_grid(n1=80, n2=80):
    """Dense (v1,v2) grid over [0, 2*pi)^2 covering the entire torus surface."""
    v1 = np.linspace(0, 2 * np.pi, n1, dtype=np.float32)
    v2 = np.linspace(0, 2 * np.pi, n2, dtype=np.float32)
    v1g, v2g = np.meshgrid(v1, v2, indexing="ij")
    v_flat = np.column_stack([v1g.ravel(), v2g.ravel()])
    return v_flat, n1, n2


def generate_dat_and_pdf(model_path, output_base, hidden_widths=None, work_dir=None, model=None, full_torus=True, n_grid=120):
    """
    Generate (t,v1,v2) trajectory, apply NN -> (x,y,z), write .dat, run gnuplot, convert to PDF.

    Parameters
    ----------
    model_path : Path or str, path to .pt file (used if model is None)
    output_base : Path or str, base name for .dat, .gnu, .eps, .pdf (no extension)
    hidden_widths : list, optional. Default [64,128,64] for standard PsiTorusNet.
    work_dir : Path, where to write files. Default ROOT.
    model : torch nn.Module, optional. If provided, use this instead of loading from model_path.
    """
    work_dir = Path(work_dir or ROOT)
    model_path = Path(model_path)
    output_base = Path(output_base)
    if output_base.is_absolute():
        out_name = output_base.stem or output_base.name
        out_dir = output_base.parent
    else:
        base = Path(output_base)
        out_name = base.stem if base.suffix else base.name
        out_dir = work_dir / (base.parent if base.parent != Path(".") else Path("figures"))

    out_dir.mkdir(parents=True, exist_ok=True)
    dat_path = out_dir / f"{out_name}.dat"
    eps_path = out_dir / f"{out_name}.eps"
    pdf_path = out_dir / f"{out_name}.pdf"
    gnu_path = out_dir / f"{out_name}.gnu"

    if hidden_widths is None:
        hidden_widths = [64, 128, 64]
    if model is not None:
        model = model.eval()
    else:
        model = build_psi_torus_model_flexible(hidden_widths)
        state = torch.load(model_path, map_location="cpu")
        model.load_state_dict(state)
        model.eval()

    if full_torus:
        v_flat, n1, n2 = generate_full_torus_grid(n_grid, n_grid)
        v = torch.from_numpy(v_flat)
        with torch.no_grad():
            xyz = model(v).numpy()
        # Write dat in gnuplot surface format: x y z per line, blank line between v2-sweeps
        with open(dat_path, "w") as f:
            for j in range(n2):
                for i in range(n1):
                    idx = j * n1 + i
                    f.write("%g %g %g\n" % (xyz[idx, 0], xyz[idx, 1], xyz[idx, 2]))
                f.write("\n")
    else:
        traj = generate_torus_trajectory()
        v = torch.from_numpy(traj[:, 1:3].astype(np.float32))
        with torch.no_grad():
            xyz = model(v).numpy()
        with open(dat_path, "w") as f:
            for i in range(len(traj)):
                f.write("%g %g %g %g\n" % (traj[i, 0], xyz[i, 0], xyz[i, 1], xyz[i, 2]))

    # Write gnuplot script
    splot_using = "1:2:3" if full_torus else "2:3:4"
    gnu_content = f"""set terminal postscript eps enhanced color font 'Helvetica,14'
set output '{eps_path.name}'
r1 = 2
r2 = 0.5
set size 1.2, 1.2
set zrange [-1:1]
splot '{dat_path.name}' using {splot_using} with lines lw 0.5 title "NN torus"
"""
    with open(gnu_path, "w") as f:
        f.write(gnu_content)

    # Run gnuplot if available; else use matplotlib to generate PDF
    try:
        subprocess.run(["gnuplot", gnu_path.name], cwd=out_dir, check=True, capture_output=True)
        if eps_path.exists():
            try:
                subprocess.run(["ps2pdf", str(eps_path), str(pdf_path)], check=True, capture_output=True)
            except FileNotFoundError:
                pass
    except FileNotFoundError:
        # Fallback: matplotlib 3D plot -> PDF (xyz already computed above)
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection="3d")
        if full_torus:
            X = xyz[:, 0].reshape(n2, n1)
            Y = xyz[:, 1].reshape(n2, n1)
            Z = xyz[:, 2].reshape(n2, n1)
            ax.plot_surface(X, Y, Z, rstride=1, cstride=1, alpha=0.9, color="steelblue")
        else:
            ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], lw=1.5)
        ax.set_zlim(-1, 1)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_title("NN torus")
        plt.tight_layout()
        plt.savefig(pdf_path, dpi=150)
        plt.close()
        print(f"  (gnuplot not found, used matplotlib)")

    print(f"  dat: {dat_path}")
    if eps_path.exists():
        print(f"  eps: {eps_path}")
    if pdf_path.exists():
        print(f"  pdf: {pdf_path}")
    return dat_path, eps_path, pdf_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(ROOT / "ILDM_models" / "psi_torus_net.pt"), help="Model .pt path")
    parser.add_argument("--output", default="figures/toruswithnn", help="Output base (no ext)")
    parser.add_argument("--widths", type=str, default="64,128,64", help="Hidden widths comma-sep")
    parser.add_argument("--ngrid", type=int, default=120, help="Grid points per dimension for full torus (default 120)")
    args = parser.parse_args()

    hidden_widths = [int(x) for x in args.widths.split(",")]
    generate_dat_and_pdf(args.model, args.output, hidden_widths=hidden_widths, n_grid=args.ngrid)


if __name__ == "__main__":
    main()
