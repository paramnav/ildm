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


class PsiTorusNet(nn.Module):
    """
    MLP that maps torus coordinates (v1,v2) to a point on the torus in R^3.
    Architecture: 2 -> 64 (tanh) -> 128 (tanh) -> 64 (tanh) -> 3 (linear).
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.Tanh(),
            nn.Linear(64, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 3),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PsiMichaelisMentenNet(nn.Module):
    """
    MLP for Michaelis-Menten manifold chart:
    (S, P) -> (S, C_eq(S), P).
    Architecture: 2 -> 64 -> 128 -> 64 -> 3.
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.Tanh(),
            nn.Linear(64, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 3),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PsiOzoneNet(nn.Module):
    """
    MLP for ozone manifold chart:
    (O3, O2) -> (O, O2, O3).
    Architecture: 2 -> 128 -> 128 -> 64 -> 3.
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 3),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_derivative_psi_torus_model() -> DerivativePsiTorusNet:
    """Build an untrained DerivativePsiTorusNet."""
    return DerivativePsiTorusNet()


def build_psi_torus_model() -> PsiTorusNet:
    """Build an untrained PsiTorusNet."""
    return PsiTorusNet()


def build_psi_michaelis_menten_model() -> PsiMichaelisMentenNet:
    """Build an untrained PsiMichaelisMentenNet."""
    return PsiMichaelisMentenNet()


def build_psi_ozone_model() -> PsiOzoneNet:
    """Build an untrained PsiOzoneNet."""
    return PsiOzoneNet()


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


def load_psi_torus_model(model_path: Path) -> PsiTorusNet:
    """Load PsiTorusNet from a .pt state_dict file."""
    model = PsiTorusNet()
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Torus Psi model not found: {path}. Run train_psi_torus.py first to train and save it."
        )
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def load_psi_michaelis_menten_model(model_path: Path) -> PsiMichaelisMentenNet:
    """Load PsiMichaelisMentenNet from a .pt state_dict file."""
    model = PsiMichaelisMentenNet()
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Michaelis-Menten Psi model not found: {path}. Run train_psi_michaelis_menten.py first."
        )
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def load_psi_ozone_model(model_path: Path) -> PsiOzoneNet:
    """Load PsiOzoneNet from a .pt state_dict file."""
    model = PsiOzoneNet()
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Ozone Psi model not found: {path}. Run train_psi_ozone.py first."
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


def psi_torus_nn(v: np.ndarray, model: PsiTorusNet) -> np.ndarray:
    """
    Evaluate the NN approximation of Psi on torus coordinates.

    Parameters
    ----------
    v : array of shape (2,) or (N, 2)
    model : trained PsiTorusNet

    Returns
    -------
    y : array of shape (3,) or (N, 3)
    """
    x = np.atleast_2d(np.asarray(v, dtype=np.float32))
    with torch.no_grad():
        t = torch.from_numpy(x)
        y = model(t)
    y_np = y.numpy()
    if np.asarray(v).ndim == 1:
        return y_np[0]
    return y_np


def psi_michaelis_menten_nn(v: np.ndarray, model: PsiMichaelisMentenNet) -> np.ndarray:
    """Evaluate PsiMichaelisMentenNet for one or many 2D inputs."""
    x = np.atleast_2d(np.asarray(v, dtype=np.float32))
    with torch.no_grad():
        t = torch.from_numpy(x)
        y = model(t)
    y_np = y.numpy()
    if np.asarray(v).ndim == 1:
        return y_np[0]
    return y_np


def psi_ozone_nn(v: np.ndarray, model: PsiOzoneNet) -> np.ndarray:
    """Evaluate PsiOzoneNet for one or many 2D inputs."""
    x = np.atleast_2d(np.asarray(v, dtype=np.float32))
    with torch.no_grad():
        t = torch.from_numpy(x)
        y = model(t)
    y_np = y.numpy()
    if np.asarray(v).ndim == 1:
        return y_np[0]
    return y_np
