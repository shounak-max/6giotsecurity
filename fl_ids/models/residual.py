"""
Residual Tabular Neural Architecture for Federated 6G Edge Intrusion Detection.
"""

from typing import Dict
import numpy as np
import torch
import torch.nn as nn


class _TabularResidualBlock(nn.Module):
    """Pre-LayerNorm residual block tailored for non-IID tabular federated training."""

    def __init__(self, hidden_dim: int, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.drop2 = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm(x)
        h = self.fc1(h)
        h = self.act(h)
        h = self.drop1(h)
        h = self.fc2(h)
        h = self.drop2(h)
        return residual + h


class EdgeResidualIDSNet(nn.Module):
    """
    Compact residual network for 6G edge flow classification.

    Uses LayerNorm (avoiding BatchNorm running-statistic drift under non-IID FL)
    and residual skip connections to improve rare-attack feature separation.
    """

    def __init__(
        self,
        input_dim: int = 40,
        num_classes: int = 10,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        num_blocks: int = 2,
    ):
        super().__init__()
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {num_blocks}")

        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.num_blocks = int(num_blocks)

        self.input_proj = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [_TabularResidualBlock(self.hidden_dim, dropout=self.dropout) for _ in range(self.num_blocks)]
        )
        self.final_norm = nn.LayerNorm(self.hidden_dim)
        self.classifier = nn.Linear(self.hidden_dim, self.num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts normalized penultimate residual representation."""
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        return self.final_norm(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(x)
        return self.classifier(features)

    def get_weights_dict(self) -> Dict[str, np.ndarray]:
        """Returns model state dict as a dictionary of numpy arrays."""
        return {k: v.detach().cpu().numpy().copy() for k, v in self.state_dict().items()}

    def set_weights_dict(self, weights: Dict[str, np.ndarray]) -> None:
        """Loads weights from a dictionary of numpy arrays."""
        ref_state = self.state_dict()
        state_dict = {}
        for k, v in weights.items():
            tensor = torch.from_numpy(np.array(v, copy=True))
            if k in ref_state:
                tensor = tensor.to(device=ref_state[k].device, dtype=ref_state[k].dtype)
            state_dict[k] = tensor
        self.load_state_dict(state_dict)

    def get_flattened_params(self) -> np.ndarray:
        """Returns all trainable model parameters as a 1D numpy array."""
        params = [p.detach().cpu().numpy().flatten() for p in self.parameters()]
        return np.concatenate(params)
