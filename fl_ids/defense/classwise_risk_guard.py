"""Class-wise clean-root risk guard for robust federated aggregation."""

from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from fl_ids.defense.base import BaseAggregator
from fl_ids.defense.facs_fl import FaCSFL


class ClasswiseRiskGuard(BaseAggregator):
    """Backtrack a robust aggregate until no represented class regresses on root data."""

    _STEP_SCALES = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.0)

    def __init__(
        self,
        base_aggregator: Optional[BaseAggregator] = None,
        max_class_loss_increase: float = 0.0,
    ) -> None:
        super().__init__(name="Classwise Risk Guard")
        if not np.isfinite(max_class_loss_increase) or max_class_loss_increase < 0.0:
            raise ValueError("max_class_loss_increase must be finite and non-negative")
        self.base_aggregator = base_aggregator or FaCSFL()
        self.max_class_loss_increase = float(max_class_loss_increase)

    def update_round(self, round_idx: int) -> None:
        if hasattr(self.base_aggregator, "update_round"):
            self.base_aggregator.update_round(round_idx)

    def reset_state(self) -> None:
        if hasattr(self.base_aggregator, "reset_state"):
            self.base_aggregator.reset_state()

    @staticmethod
    def _per_class_losses(
        weights: Dict[str, np.ndarray],
        X_root: np.ndarray,
        y_root: np.ndarray,
        forward_fn: Callable[[Dict[str, np.ndarray], np.ndarray], np.ndarray],
    ) -> Dict[int, float]:
        logits = np.asarray(forward_fn(weights, X_root), dtype=np.float64)
        if logits.ndim != 2 or logits.shape[0] != len(y_root):
            raise ValueError("forward_fn must return one logit row per root sample")
        if not np.all(np.isfinite(logits)):
            raise ValueError("root logits must be finite")
        if np.any(y_root < 0) or np.any(y_root >= logits.shape[1]):
            raise ValueError("root labels must index the model output classes")

        row_max = np.max(logits, axis=1)
        log_normalizer = row_max + np.log(
            np.exp(logits - row_max[:, None]).sum(axis=1)
        )
        losses = log_normalizer - logits[np.arange(len(y_root)), y_root]
        return {
            int(class_id): float(np.mean(losses[y_root == class_id]))
            for class_id in np.unique(y_root)
        }

    @staticmethod
    def _scaled_weights(
        global_weights: Dict[str, np.ndarray],
        candidate_weights: Dict[str, np.ndarray],
        scale: float,
    ) -> Dict[str, np.ndarray]:
        if set(candidate_weights) != set(global_weights):
            raise ValueError("base aggregator returned a different weight-key set")
        result: Dict[str, np.ndarray] = {}
        for key, global_value in global_weights.items():
            global_array = np.asarray(global_value)
            candidate_array = np.asarray(candidate_weights[key])
            if candidate_array.shape != global_array.shape:
                raise ValueError(f"base aggregator returned a mismatched shape for {key!r}")
            if np.issubdtype(global_array.dtype, np.floating):
                if not np.all(np.isfinite(candidate_array)):
                    raise ValueError(f"base aggregator returned non-finite weights for {key!r}")
                blended = global_array.astype(np.float64) + scale * (
                    candidate_array.astype(np.float64) - global_array.astype(np.float64)
                )
                result[key] = blended.astype(global_array.dtype)
            else:
                result[key] = (
                    candidate_array.copy() if scale > 0.0 else global_array.copy()
                )
        return result

    def aggregate(
        self,
        client_updates: Dict[int, Dict[str, np.ndarray]],
        global_weights: Dict[str, np.ndarray],
        client_sample_counts: Optional[Dict[int, int]] = None,
        server_root_grad: Optional[Dict[str, np.ndarray]] = None,
        server_root_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        class_conditional_grads: Optional[Dict[int, np.ndarray]] = None,
        round_idx: Optional[int] = None,
        forward_fn: Optional[
            Callable[[Dict[str, np.ndarray], np.ndarray], np.ndarray]
        ] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Apply FaCS-FL, then enforce an empirical per-class clean-root loss guard."""
        candidate_weights, metadata = self.base_aggregator.aggregate(
            client_updates=client_updates,
            global_weights=global_weights,
            client_sample_counts=client_sample_counts,
            server_root_grad=server_root_grad,
            server_root_data=server_root_data,
            class_conditional_grads=class_conditional_grads,
            round_idx=round_idx,
            forward_fn=forward_fn,
        )
        if server_root_data is None or forward_fn is None:
            raise ValueError("ClasswiseRiskGuard requires clean root data and forward_fn")

        X_root = np.asarray(server_root_data[0], dtype=np.float32)
        y_root = np.asarray(server_root_data[1], dtype=np.int64).reshape(-1)
        if X_root.ndim != 2 or len(X_root) != len(y_root) or len(y_root) == 0:
            raise ValueError("server_root_data must contain aligned non-empty features and labels")
        if not np.all(np.isfinite(X_root)):
            raise ValueError("server_root_data features must be finite")

        baseline_losses = self._per_class_losses(
            global_weights, X_root, y_root, forward_fn
        )
        selected_weights = global_weights
        selected_losses = baseline_losses
        selected_scale = 0.0
        candidate_losses: Dict[int, float] = {}

        for scale in self._STEP_SCALES:
            trial_weights = self._scaled_weights(
                global_weights, candidate_weights, scale
            )
            trial_losses = self._per_class_losses(
                trial_weights, X_root, y_root, forward_fn
            )
            if scale == 1.0:
                candidate_losses = trial_losses
            if all(
                trial_losses[class_id]
                <= baseline_losses[class_id] + self.max_class_loss_increase
                for class_id in baseline_losses
            ):
                selected_weights = trial_weights
                selected_losses = trial_losses
                selected_scale = scale
                break

        metadata["classwise_risk_guard"] = {
            "class_loss_tolerance": self.max_class_loss_increase,
            "selected_update_scale": selected_scale,
            "root_class_counts": {
                int(class_id): int(np.count_nonzero(y_root == class_id))
                for class_id in baseline_losses
            },
            "baseline_class_losses": baseline_losses,
            "candidate_class_losses": candidate_losses,
            "selected_class_losses": selected_losses,
            "guard_scope": "empirical clean server-root labels only",
        }
        return selected_weights, metadata
