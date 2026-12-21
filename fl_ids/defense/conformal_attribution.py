"""Input-gradient concentration scores and conformal calibration utilities."""

import copy
import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from fl_ids.defense.base import BaseAggregator


_NULL_SCORE_CACHE: Dict[str, np.ndarray] = {}

def compute_gini(values: Sequence[float]) -> float:
    """Return the Gini concentration coefficient for finite non-negative values."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("Gini input must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError("Gini input must contain only finite values")
    if np.any(array < 0):
        raise ValueError("Gini input must be non-negative")
    if array.size == 0 or float(array.sum()) == 0.0:
        return 0.0

    ordered = np.sort(array)
    count = ordered.size
    ranks = np.arange(1, count + 1, dtype=np.float64)
    return float(
        (2.0 * np.dot(ranks, ordered) / (count * ordered.sum()))
        - ((count + 1.0) / count)
    )


def normalized_input_gradient_attribution(
    model: nn.Module,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    class_id: int,
    batch_size: int = 256,
    device: str = "cpu",
) -> np.ndarray:
    """Compute normalized absolute input gradients of a class-vs-rest margin."""
    X = np.asarray(X_cal, dtype=np.float32)
    y = np.asarray(y_cal, dtype=np.int64).reshape(-1)
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("X_cal must be 2-D and aligned with y_cal")
    if not np.all(np.isfinite(X)):
        raise ValueError("X_cal must contain only finite values")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    selected = X[y != int(class_id)]
    if len(selected) == 0:
        raise ValueError(f"No non-target calibration samples for class {class_id}")

    model = model.to(torch.device(device))
    model.eval()
    attribution_sum = np.zeros(X.shape[1], dtype=np.float64)

    for start in range(0, len(selected), batch_size):
        batch_x = torch.as_tensor(
            selected[start : start + batch_size],
            dtype=torch.float32,
            device=device,
        ).requires_grad_(True)
        logits = model(batch_x)
        if logits.ndim != 2 or class_id < 0 or class_id >= logits.shape[1]:
            raise ValueError("class_id must index a model output class")

        other_logits = logits.clone()
        other_logits[:, class_id] = -torch.inf
        margins = logits[:, class_id] - torch.logsumexp(other_logits, dim=1)
        gradients = torch.autograd.grad(margins.sum(), batch_x)[0]
        attribution_sum += gradients.detach().abs().sum(dim=0).cpu().numpy()

    attribution = attribution_sum / len(selected)
    total = float(attribution.sum())
    if total > 0.0:
        attribution /= total
    return attribution


def class_conditional_gini(
    model: nn.Module,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    num_classes: int,
    batch_size: int = 256,
    device: str = "cpu",
) -> Dict[int, float]:
    """Compute one attribution-concentration score per target class."""
    if num_classes <= 1:
        raise ValueError("num_classes must be greater than one")
    return {
        class_id: compute_gini(
            normalized_input_gradient_attribution(
                model,
                X_cal,
                y_cal,
                class_id,
                batch_size=batch_size,
                device=device,
            )
        )
        for class_id in range(num_classes)
    }


def conformal_upper_tail_p_values(
    null_scores: np.ndarray,
    observed_scores: np.ndarray,
) -> np.ndarray:
    """Compute conservative class-wise upper-tail conformal p-values."""
    null = np.asarray(null_scores, dtype=np.float64)
    observed = np.asarray(observed_scores, dtype=np.float64)
    if null.ndim != 2 or observed.ndim != 1 or null.shape[1] != observed.size:
        raise ValueError("Expected null_scores[M, C] and observed_scores[C]")
    if null.shape[0] == 0:
        raise ValueError("At least one null score is required")
    if not np.all(np.isfinite(null)) or not np.all(np.isfinite(observed)):
        raise ValueError("Conformal scores must be finite")
    return (1.0 + np.sum(null >= observed[None, :], axis=0)) / (null.shape[0] + 1.0)


def holm_stepdown(p_values: Sequence[float], alpha: float) -> np.ndarray:
    """Apply Holm's family-wise error correction to a vector of p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or p.size == 0:
        raise ValueError("p_values must be a non-empty one-dimensional sequence")
    if not np.all(np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("p_values must be finite values in [0, 1]")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between zero and one")

    order = np.argsort(p)
    rejected = np.zeros(p.size, dtype=bool)
    for rank, index in enumerate(order):
        threshold = alpha / (p.size - rank)
        if p[index] > threshold:
            break
        rejected[index] = True
    return rejected


def minimum_null_models(alpha: float, num_hypotheses: int) -> int:
    """Return the minimum calibration size that permits any Holm rejection."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between zero and one")
    if num_hypotheses <= 0:
        raise ValueError("num_hypotheses must be positive")
    return math.ceil(num_hypotheses / alpha) - 1


class ConformalAttributionGate(BaseAggregator):
    """Reject updates with class-wise attribution scores outside a simulated null."""

    def __init__(
        self,
        alpha: float = 0.05,
        null_model_count: int = 320,
        random_seed: int = 0,
    ) -> None:
        super().__init__(name="ConformalAttributionGate")
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be between zero and one")
        if null_model_count <= 0:
            raise ValueError("null_model_count must be positive")
        self.alpha = float(alpha)
        self.null_model_count = int(null_model_count)
        self.random_seed = int(random_seed)
        self.current_round = 0

    def update_round(self, round_idx: int) -> None:
        self.current_round = int(round_idx)

    @staticmethod
    def _split_root(
        X_root: np.ndarray,
        y_root: np.ndarray,
        random_seed: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if X_root.ndim != 2 or len(X_root) != len(y_root):
            raise ValueError("server_root_data must contain aligned 2-D features and labels")
        if len(X_root) < 2:
            raise ValueError("CAG requires at least two clean server-root samples")
        order = np.random.RandomState(random_seed).permutation(len(X_root))
        fit_size = max(1, min(len(X_root) - 1, len(X_root) // 2))
        fit_indices, cal_indices = order[:fit_size], order[fit_size:]
        return (
            X_root[fit_indices],
            y_root[fit_indices],
            X_root[cal_indices],
            y_root[cal_indices],
        )

    @staticmethod
    def _cache_key(
        X_fit: np.ndarray,
        y_fit: np.ndarray,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
        global_weights: Dict[str, np.ndarray],
        model_type: str,
        model_kwargs: Dict[str, Any],
        sample_sizes: Sequence[int],
        num_classes: int,
        alpha: float,
        null_model_count: int,
        random_seed: int,
        round_idx: int,
    ) -> str:
        digest = hashlib.sha256()
        for array in (X_fit, y_fit, X_cal, y_cal):
            contiguous = np.ascontiguousarray(array)
            digest.update(str(contiguous.shape).encode("ascii"))
            digest.update(contiguous.dtype.str.encode("ascii"))
            digest.update(contiguous.view(np.uint8))
        for key in sorted(global_weights):
            value = np.ascontiguousarray(global_weights[key])
            digest.update(key.encode("utf-8"))
            digest.update(str(value.shape).encode("ascii"))
            digest.update(value.dtype.str.encode("ascii"))
            digest.update(value.view(np.uint8))
        digest.update(
            json.dumps(
                {
                    "model_type": model_type,
                    "model_kwargs": model_kwargs,
                    "sample_sizes": list(sample_sizes),
                    "num_classes": num_classes,
                    "alpha": alpha,
                    "null_model_count": null_model_count,
                    "random_seed": random_seed,
                    "round_idx": round_idx,
                },
                sort_keys=True,
                default=str,
            ).encode("utf-8")
        )
        return digest.hexdigest()

    @staticmethod
    def _sample_null_shard(
        X_fit: np.ndarray,
        y_fit: np.ndarray,
        sample_size: int,
        rare_class_ids: Sequence[int],
        rng: np.random.RandomState,
        null_index: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        classes = np.unique(y_fit)
        if classes.size == 0:
            raise ValueError("D_fit contains no samples for null-update simulation")
        if classes.size == 1:
            class_indices = np.flatnonzero(y_fit == classes[0])
            indices = rng.choice(
                class_indices, size=max(1, int(sample_size)), replace=True
            )
            return X_fit[indices], y_fit[indices]
        rare_present = np.asarray(
            [class_id for class_id in rare_class_ids if class_id in set(classes.tolist())],
            dtype=np.int64,
        )
        concentration = float(rng.choice([0.1, 0.3, 1.0]))

        if null_index % 3 == 1 and rare_present.size:
            omitted = int(rng.choice(rare_present))
            allowed = classes[classes != omitted]
            probabilities = rng.dirichlet(
                np.full(allowed.size, concentration, dtype=np.float64)
            )
            class_probabilities = {int(c): float(p) for c, p in zip(allowed, probabilities)}
            class_probabilities[omitted] = 0.0
        else:
            probabilities = rng.dirichlet(
                np.full(classes.size, concentration, dtype=np.float64)
            )
            class_probabilities = {
                int(c): float(p) for c, p in zip(classes, probabilities)
            }
            if null_index % 3 == 2 and rare_present.size:
                isolated = int(rng.choice(rare_present))
                isolated_probability = float(rng.uniform(0.5, 0.8))
                remaining = [
                    int(c) for c in classes if int(c) != isolated
                ]
                remaining_mass = sum(class_probabilities[c] for c in remaining)
                for class_id in remaining:
                    class_probabilities[class_id] = (
                        class_probabilities[class_id]
                        / max(remaining_mass, 1e-12)
                        * (1.0 - isolated_probability)
                    )
                class_probabilities[isolated] = isolated_probability

        class_prob_array = np.asarray(
            [class_probabilities[int(c)] for c in classes], dtype=np.float64
        )
        class_prob_array /= class_prob_array.sum()
        sampled_labels = rng.choice(
            classes, size=max(1, int(sample_size)), replace=True, p=class_prob_array
        )
        sampled_indices: List[int] = []
        for class_id in sampled_labels:
            class_indices = np.flatnonzero(y_fit == class_id)
            sampled_indices.append(int(rng.choice(class_indices)))
        indices = np.asarray(sampled_indices, dtype=np.int64)
        return X_fit[indices], y_fit[indices]

    def _generate_null_scores(
        self,
        X_fit: np.ndarray,
        y_fit: np.ndarray,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
        global_weights: Dict[str, np.ndarray],
        server_model: nn.Module,
        model_type: str,
        model_kwargs: Dict[str, Any],
        sample_sizes: Sequence[int],
        num_classes: int,
        rare_class_ids: Sequence[int],
        device: str,
        random_seed: int,
        round_idx: int,
    ) -> Tuple[np.ndarray, bool]:
        key = self._cache_key(
            X_fit,
            y_fit,
            X_cal,
            y_cal,
            global_weights,
            model_type,
            model_kwargs,
            sample_sizes,
            num_classes,
            self.alpha,
            self.null_model_count,
            random_seed,
            round_idx,
        )
        cached = _NULL_SCORE_CACHE.get(key)
        if cached is not None:
            return cached, True

        from fl_ids.federation.client import FederatedClient

        null_scores = np.zeros(
            (self.null_model_count, num_classes), dtype=np.float64
        )
        for null_index in range(self.null_model_count):
            model_rng = np.random.RandomState(
                random_seed + 7919 * (null_index + 1)
            )
            sample_size = int(model_rng.choice(sample_sizes))
            X_shard, y_shard = self._sample_null_shard(
                X_fit,
                y_fit,
                sample_size,
                rare_class_ids,
                model_rng,
                null_index,
            )
            local_client = FederatedClient(
                client_id=null_index,
                X_train=X_shard,
                y_train=y_shard,
                batch_size=(16 if null_index % 2 == 0 else 32),
                local_epochs=(1 if null_index % 2 == 0 else 2),
                learning_rate=(0.003 if null_index % 3 == 0 else 0.005),
                device=device,
                model_type=model_type,
                model_kwargs=model_kwargs,
                num_classes=num_classes,
            )
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(random_seed + 104729 * (null_index + 1))
                null_weights, _ = local_client.train(
                    global_weights, round_idx=round_idx
                )
            server_model.set_weights_dict(null_weights)
            class_scores = class_conditional_gini(
                server_model,
                X_cal,
                y_cal,
                num_classes=num_classes,
                device=device,
            )
            null_scores[null_index] = [
                class_scores[class_id] for class_id in range(num_classes)
            ]

        _NULL_SCORE_CACHE[key] = null_scores
        return null_scores, False

    def aggregate(
        self,
        client_updates: Dict[int, Dict[str, np.ndarray]],
        global_weights: Dict[str, np.ndarray],
        client_sample_counts: Optional[Dict[int, int]] = None,
        server_root_grad: Optional[Dict[str, np.ndarray]] = None,
        server_root_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        server_model: Optional[nn.Module] = None,
        model_type: str = "mlp",
        model_kwargs: Optional[Dict[str, Any]] = None,
        num_classes: Optional[int] = None,
        rare_class_ids: Optional[Sequence[int]] = None,
        round_idx: Optional[int] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Calibrate client attribution scores, reject outliers, then clip admitted deltas."""
        del server_root_grad
        if not client_updates:
            return copy.deepcopy(global_weights), {
                "accepted_clients": [],
                "rejected_clients": [],
                "flagged_clients": [],
                "num_accepted": 0,
                "anomaly_scores": {},
                "trust_scores": {},
                "cag": {"reason": "no available client updates"},
            }
        if server_root_data is None or server_model is None:
            raise ValueError("CAG requires clean server_root_data and server_model")
        if num_classes is None or num_classes <= 1:
            raise ValueError("CAG requires num_classes greater than one")
        if self.null_model_count < minimum_null_models(
            self.alpha, num_classes
        ):
            raise ValueError(
                f"null_model_count={self.null_model_count} cannot resolve Holm "
                f"rejection for {num_classes} classes at alpha={self.alpha}; "
                f"at least {minimum_null_models(self.alpha, num_classes)} are required"
            )

        X_root = np.asarray(server_root_data[0], dtype=np.float32)
        y_root = np.asarray(server_root_data[1], dtype=np.int64).reshape(-1)
        if not np.all(np.isfinite(X_root)):
            raise ValueError("server_root_data features must be finite")
        round_value = self.current_round if round_idx is None else int(round_idx)
        calibration_seed = self.random_seed + 1000003 * round_value
        X_fit, y_fit, X_cal, y_cal = self._split_root(
            X_root, y_root, calibration_seed
        )
        sample_sizes = [
            int(value)
            for value in (client_sample_counts or {}).values()
            if int(value) > 0
        ]
        if not sample_sizes:
            sample_sizes = [max(1, len(X_fit))]
        model_kwargs_value = dict(model_kwargs or {})
        try:
            device = str(next(server_model.parameters()).device)
        except StopIteration as exc:
            raise ValueError("server_model must contain at least one parameter") from exc

        null_scores, cache_hit = self._generate_null_scores(
            X_fit,
            y_fit,
            X_cal,
            y_cal,
            global_weights,
            server_model,
            model_type,
            model_kwargs_value,
            sample_sizes,
            num_classes,
            list(rare_class_ids or []),
            device,
            calibration_seed,
            round_value,
        )
        score_model = copy.deepcopy(server_model)
        decisions: Dict[int, Dict[str, Any]] = {}
        accepted: List[int] = []
        rejected: List[int] = []
        anomaly_scores: Dict[int, float] = {}
        trust_scores: Dict[int, float] = {}

        for client_id in sorted(client_updates):
            client_weights = client_updates[client_id]
            score_model.set_weights_dict(client_weights)
            class_scores_map = class_conditional_gini(
                score_model,
                X_cal,
                y_cal,
                num_classes=num_classes,
                device=device,
            )
            class_scores = np.asarray(
                [class_scores_map[class_id] for class_id in range(num_classes)],
                dtype=np.float64,
            )
            p_values = conformal_upper_tail_p_values(null_scores, class_scores)
            class_rejected = holm_stepdown(p_values, self.alpha)
            is_rejected = bool(np.any(class_rejected))
            client_key = int(client_id)
            (rejected if is_rejected else accepted).append(client_key)
            anomaly = float(1.0 - np.min(p_values))
            anomaly_scores[client_key] = anomaly
            trust_scores[client_key] = float(np.min(p_values))
            decisions[client_key] = {
                "gini_by_class": class_scores.tolist(),
                "p_values_by_class": p_values.tolist(),
                "rejected_classes": np.flatnonzero(class_rejected).astype(int).tolist(),
                "anomaly_score": anomaly,
            }

        aggregated = {
            key: np.asarray(value).copy() for key, value in global_weights.items()
        }
        clipping_norm = 0.0
        if accepted:
            float_keys = [
                key
                for key, value in global_weights.items()
                if np.issubdtype(np.asarray(value).dtype, np.floating)
            ]
            deltas: Dict[int, Dict[str, np.ndarray]] = {}
            norms: List[float] = []
            for client_id in accepted:
                client_weights = client_updates[client_id]
                delta: Dict[str, np.ndarray] = {}
                for key in float_keys:
                    if key not in client_weights:
                        raise ValueError(f"Client {client_id} is missing weight {key!r}")
                    client_value = np.asarray(client_weights[key])
                    global_value = np.asarray(global_weights[key])
                    if client_value.shape != global_value.shape:
                        raise ValueError(
                            f"Client {client_id} weight {key!r} has a mismatched shape"
                        )
                    if not np.all(np.isfinite(client_value)):
                        raise ValueError(f"Client {client_id} weight {key!r} is non-finite")
                    delta[key] = client_value.astype(np.float64) - global_value.astype(
                        np.float64
                    )
                deltas[client_id] = delta
                norms.append(
                    float(np.sqrt(sum(np.sum(value * value) for value in delta.values())))
                )

            clipping_norm = float(np.median(norms))
            weights = {
                client_id: float((client_sample_counts or {}).get(client_id, 1))
                for client_id in accepted
            }
            total_weight = sum(weights.values())
            if total_weight <= 0:
                weights = {client_id: 1.0 for client_id in accepted}
                total_weight = float(len(accepted))
            for key in float_keys:
                aggregate_delta = np.zeros_like(
                    np.asarray(global_weights[key]), dtype=np.float64
                )
                for client_id, norm in zip(accepted, norms):
                    delta = deltas[client_id][key]
                    scale = min(1.0, clipping_norm / norm) if norm > 0 else 1.0
                    aggregate_delta += (
                        weights[client_id] / total_weight
                    ) * scale * delta
                aggregated[key] = (
                    np.asarray(global_weights[key], dtype=np.float64) + aggregate_delta
                ).astype(np.asarray(global_weights[key]).dtype)

        return aggregated, {
            "accepted_clients": accepted,
            "rejected_clients": rejected,
            "flagged_clients": rejected,
            "num_accepted": len(accepted),
            "anomaly_scores": anomaly_scores,
            "trust_scores": trust_scores,
            "diagnostics": decisions,
            "cag": {
                "alpha": self.alpha,
                "null_model_count": self.null_model_count,
                "null_cache_hit": cache_hit,
                "d_fit_samples": len(X_fit),
                "d_cal_samples": len(X_cal),
                "clipping_norm_median": clipping_norm,
                "aggregation": "sample-weighted mean of median-norm-clipped admitted deltas",
            },
        }
