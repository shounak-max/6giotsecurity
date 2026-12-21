import numpy as np
import pytest

from fl_ids.defense.base import BaseAggregator
from fl_ids.defense.classwise_risk_guard import ClasswiseRiskGuard


class _CandidateAggregator(BaseAggregator):
    def __init__(self, candidate):
        super().__init__(name="candidate")
        self.candidate = candidate

    def aggregate(
        self,
        client_updates,
        global_weights,
        client_sample_counts=None,
        server_root_grad=None,
        server_root_data=None,
        class_conditional_grads=None,
        round_idx=None,
        forward_fn=None,
    ):
        return (
            {key: value.copy() for key, value in self.candidate.items()},
            {"accepted_clients": [0]},
        )


def _forward(weights, X):
    a = float(weights["a"][0])
    b = float(weights["b"][0])
    return np.column_stack((a * X[:, 0], b * X[:, 1]))


def test_guard_backtracks_to_largest_scale_meeting_each_class_loss_budget():
    global_weights = {
        "a": np.asarray([0.0], dtype=np.float32),
        "b": np.asarray([1.0], dtype=np.float32),
    }
    candidate_weights = {
        "a": np.asarray([1.0], dtype=np.float32),
        "b": np.asarray([-1.0], dtype=np.float32),
    }
    X_root = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    y_root = np.asarray([0, 1], dtype=np.int64)
    guard = ClasswiseRiskGuard(
        base_aggregator=_CandidateAggregator(candidate_weights),
        max_class_loss_increase=0.1,
    )

    result, metadata = guard.aggregate(
        client_updates={0: candidate_weights},
        global_weights=global_weights,
        server_root_data=(X_root, y_root),
        forward_fn=_forward,
    )

    diagnostics = metadata["classwise_risk_guard"]
    assert diagnostics["selected_update_scale"] == 0.125
    assert result["a"][0] == np.float32(0.125)
    assert result["b"][0] == np.float32(0.75)
    for class_id, baseline in diagnostics["baseline_class_losses"].items():
        assert (
            diagnostics["selected_class_losses"][class_id]
            <= baseline + diagnostics["class_loss_tolerance"]
        )


def test_guard_rejects_non_finite_or_negative_loss_budgets():
    for value in (float("nan"), -0.01):
        with pytest.raises(ValueError, match="finite and non-negative"):
            ClasswiseRiskGuard(max_class_loss_increase=value)


def test_guard_runs_with_facs_and_a_linear_forward_function():
    rng = np.random.RandomState(9)
    global_weights = {
        "linear.weight": rng.normal(0.0, 0.1, size=(2, 2)).astype(np.float32),
        "linear.bias": np.zeros(2, dtype=np.float32),
    }
    client_updates = {}
    for client_id in range(4):
        client_updates[client_id] = {
            key: (
                value + rng.normal(0.0, 0.001, size=value.shape).astype(value.dtype)
                if np.issubdtype(value.dtype, np.floating)
                else value.copy()
            )
            for key, value in global_weights.items()
        }
    X_root = rng.normal(size=(8, 2)).astype(np.float32)
    y_root = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)

    updated, metadata = ClasswiseRiskGuard().aggregate(
        client_updates=client_updates,
        global_weights=global_weights,
        server_root_data=(X_root, y_root),
        forward_fn=lambda weights, features: (
            features @ weights["linear.weight"].T + weights["linear.bias"]
        ),
    )

    assert set(updated) == set(global_weights)
    assert metadata["classwise_risk_guard"]["root_class_counts"] == {0: 4, 1: 4}
    assert metadata["classwise_risk_guard"]["selected_update_scale"] in (
        1.0,
        0.5,
        0.25,
        0.125,
        0.0625,
        0.0,
    )
    assert all(np.isfinite(value).all() for value in updated.values())
