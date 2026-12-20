"""
Base class and shared vectorized tensor utilities for federated poisoning attacks.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
import numpy as np


def sanitize_array(arr: np.ndarray) -> np.ndarray:
    """Replaces NaN/Inf in floating arrays while preserving original dtype."""
    out = np.asarray(arr)
    if np.issubdtype(out.dtype, np.floating):
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(out.dtype, copy=False)
    return out.copy()


def flatten_floating_deltas(
    weights: Dict[str, np.ndarray],
    global_weights: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, List[str]]:
    """
    Flattens (weights[k] - global_weights[k]) across all floating-point parameters.

    Non-floating tensors (e.g., BatchNorm num_batches_tracked) are excluded from the
    continuous delta vector and preserved verbatim during reconstruction.
    """
    float_keys: List[str] = []
    parts: List[np.ndarray] = []
    for k, g_val in global_weights.items():
        if k not in weights:
            continue
        if np.issubdtype(g_val.dtype, np.floating):
            w_clean = sanitize_array(weights[k]).astype(np.float64, copy=False)
            g_clean = sanitize_array(g_val).astype(np.float64, copy=False)
            float_keys.append(k)
            parts.append((w_clean - g_clean).ravel())
    if not parts:
        return np.zeros(0, dtype=np.float64), float_keys
    return np.concatenate(parts), float_keys


def reconstruct_from_delta(
    flat_delta: np.ndarray,
    global_weights: Dict[str, np.ndarray],
    float_keys: List[str],
    reference_weights: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """
    Reconstructs a parameter state dictionary from a flattened floating-point delta.
    Non-floating tensors are copied from reference_weights (or global_weights).
    """
    reconstructed: Dict[str, np.ndarray] = {}
    ref = reference_weights if reference_weights is not None else global_weights
    float_key_set = set(float_keys)
    offset = 0

    for k, g_val in global_weights.items():
        if k in float_key_set:
            size = int(g_val.size)
            delta_slice = flat_delta[offset : offset + size].reshape(g_val.shape)
            g_clean = sanitize_array(g_val).astype(np.float64, copy=False)
            updated = g_clean + np.nan_to_num(delta_slice, nan=0.0, posinf=0.0, neginf=0.0)
            reconstructed[k] = updated.astype(g_val.dtype)
            offset += size
        else:
            src = ref[k] if k in ref else g_val
            reconstructed[k] = np.array(src, copy=True)

    return reconstructed


def cosine_similarity_vec(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    """Computes numerically guarded cosine similarity in [-1.0, 1.0]."""
    if a.size == 0 or b.size == 0:
        return 0.0
    a_clean = np.nan_to_num(a.astype(np.float64, copy=False).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    b_clean = np.nan_to_num(b.astype(np.float64, copy=False).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    norm_a = float(np.linalg.norm(a_clean))
    norm_b = float(np.linalg.norm(b_clean))
    if norm_a <= eps or norm_b <= eps:
        return 0.0
    cos_val = float(np.dot(a_clean, b_clean) / (norm_a * norm_b))
    return float(np.clip(cos_val, -1.0, 1.0))


class BaseAttack(ABC):
    """Abstract base class for data and model poisoning attacks in FL-IDS."""

    def __init__(self, name: str, malicious_fraction: float = 0.2):
        self.name = name
        self.malicious_fraction = malicious_fraction
        self.current_round: int = 0

    def set_round(self, round_idx: int) -> None:
        """Sets the current federation round index for stateful or scheduled attacks."""
        self.current_round = int(round_idx)

    def supports_cohort_poisoning(self) -> bool:
        """Returns True if this attack coordinates across malicious and benign cohort updates."""
        return False

    @abstractmethod
    def poison_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        client_id: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Optionally poisons local training data before model update."""
        return X, y

    @abstractmethod
    def poison_update(
        self,
        local_weights: Dict[str, np.ndarray],
        global_weights: Dict[str, np.ndarray],
        client_id: int,
    ) -> Dict[str, np.ndarray]:
        """Poisons the computed weight update/gradient before sending to server."""
        return local_weights

    def poison_cohort(
        self,
        malicious_updates: Dict[int, Dict[str, np.ndarray]],
        benign_updates: Dict[int, Dict[str, np.ndarray]],
        global_weights: Dict[str, np.ndarray],
        round_idx: int,
    ) -> Dict[int, Dict[str, np.ndarray]]:
        """
        Coordinates poisoning across malicious clients with optional observation of
        benign cohort updates. Default delegates per-client to poison_update.
        """
        self.set_round(round_idx)
        return {
            cid: self.poison_update(local_w, global_weights, cid)
            for cid, local_w in malicious_updates.items()
        }
