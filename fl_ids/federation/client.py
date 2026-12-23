"""
Federated Client Representation.
Manages local dataset, local training, optional poisoning, and sketch compression.
"""

from typing import Any, Dict, Optional, Tuple
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from fl_ids.attacks.base import BaseAttack
from fl_ids.defense.compression import SketchCompressor
from fl_ids.federation.registry import create_model


def _infer_num_classes(
    global_weights: Dict[str, np.ndarray],
    explicit_num_classes: Optional[int] = None,
) -> int:
    """Infers output class count from global model weights or explicit configuration."""
    if explicit_num_classes is not None:
        return int(explicit_num_classes)
    for preferred_key in ("classifier.bias", "head.bias", "fc_out.bias", "out.bias"):
        if preferred_key in global_weights and global_weights[preferred_key].ndim == 1:
            return int(global_weights[preferred_key].shape[0])
    bias_keys = [
        k for k, v in global_weights.items()
        if k.endswith(".bias") and isinstance(v, np.ndarray) and v.ndim == 1
    ]
    if bias_keys:
        return int(global_weights[bias_keys[-1]].shape[0])
    return 10


class FederatedClient:
    """Simulates a 6G edge device / client node in the FL-IDS system."""

    def __init__(
        self,
        client_id: int,
        X_train: np.ndarray,
        y_train: np.ndarray,
        batch_size: int = 32,
        local_epochs: int = 2,
        learning_rate: float = 0.005,
        attack: Optional[BaseAttack] = None,
        compressor: Optional[SketchCompressor] = None,
        device: str = "cpu",
        model_type: str = "mlp",
        model_kwargs: Optional[Dict[str, Any]] = None,
        num_classes: Optional[int] = None,
    ):
        self.client_id = client_id
        self.batch_size = batch_size
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.attack = attack
        self.compressor = compressor
        self.device = torch.device(device)
        self.model_type = model_type
        self.model_kwargs = dict(model_kwargs or {})
        self.num_classes = num_classes

        # Keep an immutable local baseline. Several simulated attacks select
        # their poisoned rows from ``current_round``; applying them only here
        # would silently freeze that selection at round zero.
        self._clean_X_train = np.asarray(X_train).copy()
        self._clean_y_train = np.asarray(y_train).copy()
        self._refresh_training_data()

        self.num_samples = len(self.X_train)

    def _refresh_training_data(self) -> None:
        """Rebuild this round's local data from the unmodified client partition."""
        if self.attack is None:
            self.X_train = self._clean_X_train.copy()
            self.y_train = self._clean_y_train.copy()
        else:
            self.X_train, self.y_train = self.attack.poison_data(
                self._clean_X_train,
                self._clean_y_train,
                self.client_id,
            )
        self.num_samples = len(self.X_train)

    def train(
        self,
        global_weights: Dict[str, np.ndarray],
        round_idx: Optional[int] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """
        Executes local SGD training on client's partition.
        Returns:
            updated_weights: Dictionary of numpy weights (poisoned/compressed if configured).
            telemetry: Dict of local training metrics.
        """
        if round_idx is not None and self.attack is not None and hasattr(self.attack, "set_round"):
            self.attack.set_round(int(round_idx))
        if self.attack is not None:
            self._refresh_training_data()

        if len(self.X_train) == 0:
            return copy.deepcopy(global_weights), {
                "client_id": self.client_id,
                "num_samples": 0,
                "loss": 0.0,
                "samples": 0,
                "avg_loss": 0.0,
                "is_malicious": self.attack is not None,
                "model_type": self.model_type,
                "payload_bytes": 0,
            }

        # Instantiate model and load current global weights
        input_dim = self.X_train.shape[1]
        num_classes = _infer_num_classes(global_weights, self.num_classes)
        model = create_model(
            model_type=self.model_type,
            input_dim=input_dim,
            num_classes=num_classes,
            **self.model_kwargs,
        ).to(self.device)
        model.set_weights_dict(global_weights)
        model.train()

        # Build local DataLoader
        tensor_x = torch.tensor(self.X_train, dtype=torch.float32)
        tensor_y = torch.tensor(self.y_train, dtype=torch.long)
        dataset = TensorDataset(tensor_x, tensor_y)
        drop_last = (len(dataset) > self.batch_size and len(dataset) % self.batch_size == 1)
        dataloader = DataLoader(dataset, batch_size=min(self.batch_size, max(1, len(dataset))), shuffle=True, drop_last=drop_last)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)

        total_loss = 0.0
        n_batches = 0
        for _ in range(self.local_epochs):
            for batch_x, batch_y in dataloader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad()
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                n_batches += 1

        local_weights = model.get_weights_dict()

        # Apply model-poisoning attack if configured
        if self.attack is not None:
            final_weights = self.attack.poison_update(local_weights, global_weights, self.client_id)
        else:
            final_weights = local_weights

        payload_bytes = sum(
            int(v.nbytes)
            for v in final_weights.values()
            if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.floating)
        )

        telemetry: Dict[str, Any] = {
            "client_id": self.client_id,
            "num_samples": self.num_samples,
            "avg_loss": float(total_loss / max(1, n_batches)),
            "is_malicious": self.attack is not None,
            "model_type": self.model_type,
            "payload_bytes": payload_bytes,
        }

        # Apply sketch compression if configured
        if self.compressor is not None:
            # Flatten delta, compress, and reconstruct genuine sparsified/quantized weights
            float_keys = [
                k for k in global_weights.keys()
                if np.issubdtype(np.asarray(global_weights[k]).dtype, np.floating)
            ]
            if float_keys:
                flat_delta = np.concatenate([
                    (final_weights[k] - global_weights[k]).reshape(-1)
                    for k in float_keys
                ])
                comp_vals, comp_meta = self.compressor.compress_vector(flat_delta)
                sparse_delta = self.compressor.decompress_vector(comp_vals, comp_meta)

                reconstructed_weights: Dict[str, np.ndarray] = {}
                offset = 0
                for k, g_arr in global_weights.items():
                    g_np = np.asarray(g_arr)
                    if np.issubdtype(g_np.dtype, np.floating):
                        size = int(g_np.size)
                        delta_k = sparse_delta[offset : offset + size].reshape(g_np.shape)
                        reconstructed_weights[k] = (
                            g_np.astype(np.float64) + delta_k.astype(np.float64)
                        ).astype(g_np.dtype)
                        offset += size
                    else:
                        reconstructed_weights[k] = np.asarray(final_weights.get(k, g_np)).copy()
                final_weights = reconstructed_weights

                telemetry["compression"] = comp_meta
                if isinstance(comp_meta, dict) and "compressed_bytes" in comp_meta:
                    telemetry["payload_bytes"] = int(comp_meta["compressed_bytes"])
                else:
                    ratio = float(comp_meta.get("compression_ratio", 1.0)) if isinstance(comp_meta, dict) else 1.0
                    telemetry["payload_bytes"] = max(1, int(round(payload_bytes * ratio)))

        return final_weights, telemetry
