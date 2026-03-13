"""
Shared PyTorch models for ILDM (torus and related).
Torus: DerivativePsiTorusNet approximates the 3x2 Jacobian of Psi at points on the torus (R^3 -> flattened 6).
"""
import numpy as np
from pathlib import Path
import torch
import torch.nn as nn


class DerivativePsiTorusNet(nn.Module):
    """
    MLP that maps a point on the torus (3D) to the flattened 3x2 Jacobian of Psi (6 values).
    Architecture matches original Keras: 3 -> 64 (sigmoid) -> 128 (sigmoid) -> 64 (sigmoid) -> 6 (linear).
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 64),
            nn.Sigmoid(),
            nn.Linear(64, 128),
            nn.Sigmoid(),
            nn.Linear(128, 64),
            nn.Sigmoid(),
            nn.Linear(64, 6),
        )
        # He-like init for linear layers (sigmoid)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="linear")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_derivative_psi_torus_model() -> DerivativePsiTorusNet:
    """Build an untrained DerivativePsiTorusNet."""
    return DerivativePsiTorusNet()


def load_derivative_psi_torus_model(model_path: Path) -> DerivativePsiTorusNet:
    """Load DerivativePsiTorusNet from a .pt state_dict file."""
    model = DerivativePsiTorusNet()
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Torus derivative model not found: {path}. Run nntorus.py first to train and save it."
        )
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def derivative_psi_torus_nn(pr: np.ndarray, model: DerivativePsiTorusNet) -> np.ndarray:
    """
    Evaluate the NN approximation of DerivativePsi (3x2 Jacobian) at point(s) on the torus.

    Parameters
    ----------
    pr : array of shape (3,) or (N, 3), points on the torus in R^3
    model : trained DerivativePsiTorusNet

    Returns
    -------
    A : array of shape (3, 2) or (N, 3, 2), Jacobian dPsi/d(v1,v2)
    """
    x = np.atleast_2d(np.asarray(pr, dtype=np.float32))
    with torch.no_grad():
        t = torch.from_numpy(x)
        y = model(t)
    y_np = y.numpy().reshape(-1, 3, 2)
    if np.asarray(pr).ndim == 1:
        return y_np[0]
    return y_np
