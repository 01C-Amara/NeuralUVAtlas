"""SIREN network for UV reparameterization.

Implements Sec 3.3 (Network Architecture) of the paper.
SIREN with periodic sinusoidal activations and custom initialization.
"""

import math

import torch
import torch.nn as nn


class SirenLayer(nn.Module):
    """Single SIREN layer: sin(omega_0 * (Wx + b))."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        omega_0: float = 30.0,
        is_first: bool = False,
        is_last: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.omega_0 = omega_0
        self.is_first = is_first
        self.is_last = is_last

        self.linear = nn.Linear(in_features, out_features)
        self._init_weights()

    def _init_weights(self):
        """Custom initialization per Sitzmann et al. (2020).

        First layer: U(-1/n, 1/n) where n = input dimension.
        Subsequent layers: U(-sqrt(6/d)/omega_0, sqrt(6/d)/omega_0).
        """
        with torch.no_grad():
            if self.is_first:
                bound = 1.0 / self.in_features
            else:
                bound = math.sqrt(6.0 / self.in_features) / self.omega_0
            self.linear.weight.uniform_(-bound, bound)
            # Bias: same distribution
            if self.linear.bias is not None:
                self.linear.bias.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_last:
            return self.linear(x)
        return torch.sin(self.omega_0 * self.linear(x))


class SIREN(nn.Module):
    """SIREN network mapping per-vertex features to 2D UV coordinates.

    Architecture (Eq. 3-5 in paper):
        h^(0) = x_i
        h^(l) = sin(omega_0 * W^(l) h^(l-1) + b^(l)),  l = 1..L-1
        phi_theta(x_i) = W^(L) h^(L-1) + b^(L)

    Args:
        in_features: Input dimension (3 + k for spatial + spectral).
        hidden_dim: Hidden layer width.
        out_features: Output dimension (2 for UV coordinates).
        num_layers: Total number of layers L (including output).
        omega_0: Frequency scaling factor.
    """

    def __init__(
        self,
        in_features: int = 19,
        hidden_dim: int = 256,
        out_features: int = 2,
        num_layers: int = 5,
        omega_0: float = 30.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.out_features = out_features
        self.num_layers = num_layers
        self.omega_0 = omega_0

        layers = []

        # First hidden layer
        layers.append(SirenLayer(
            in_features, hidden_dim, omega_0=omega_0, is_first=True
        ))

        # Intermediate hidden layers
        for _ in range(num_layers - 2):
            layers.append(SirenLayer(
                hidden_dim, hidden_dim, omega_0=omega_0
            ))

        # Output layer (linear, no sin activation)
        layers.append(SirenLayer(
            hidden_dim, out_features, omega_0=omega_0, is_last=True
        ))

        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: map vertex features to UV coordinates.

        Args:
            x: (n, in_features) per-vertex feature vectors.

        Returns:
            uv: (n, 2) predicted UV coordinates.
        """
        for layer in self.layers:
            x = layer(x)
        return x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
