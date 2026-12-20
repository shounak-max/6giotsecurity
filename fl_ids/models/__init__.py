"""Neural network architectures and calibration modules for edge intrusion detection."""

from typing import Any
import torch.nn as nn

from fl_ids.models.mlp import EdgeIDSMLP
from fl_ids.models.residual import EdgeResidualIDSNet
from fl_ids.models.calibration import TemperatureScaler


def build_ids_model(
    model_type: str = "mlp",
    input_dim: int = 40,
    num_classes: int = 10,
    **kwargs: Any,
) -> nn.Module:
    """
    Factory for edge IDS architectures supporting 'mlp' and 'residual_mlp'.
    """
    kind = str(model_type).strip().lower()
    if kind == "mlp":
        return EdgeIDSMLP(input_dim=input_dim, num_classes=num_classes, **kwargs)
    if kind == "residual_mlp":
        res_kwargs = dict(kwargs)
        if "hidden_dims" in res_kwargs and "hidden_dim" not in res_kwargs:
            h_dims = res_kwargs.pop("hidden_dims")
            if isinstance(h_dims, (list, tuple)) and len(h_dims) > 0:
                res_kwargs["hidden_dim"] = int(h_dims[0])
        res_kwargs.pop("use_batchnorm", None)
        return EdgeResidualIDSNet(input_dim=input_dim, num_classes=num_classes, **res_kwargs)
    raise ValueError(f"Unsupported model_type '{model_type}'. Expected 'mlp' or 'residual_mlp'.")


__all__ = [
    "EdgeIDSMLP",
    "EdgeResidualIDSNet",
    "TemperatureScaler",
    "build_ids_model",
]
