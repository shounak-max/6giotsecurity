"""
Unit tests for MultiObjectiveParetoOptimizer (non-dominated sorting, hypervolume,
knee point selection, and constrained candidate evaluation).
"""

import numpy as np

from fl_ids.defense import MultiObjectiveParetoOptimizer


def test_pareto_optimizer_front_hypervolume_and_knee():
    optimizer = MultiObjectiveParetoOptimizer(
        objectives={"macro_f1": "max", "backdoor_asr": "min"},
        seed=42,
    )

    records = [
        {"id": "A", "macro_f1": 0.95, "backdoor_asr": 0.30},  # extreme utility
        {"id": "B", "macro_f1": 0.92, "backdoor_asr": 0.08},  # balanced knee
        {"id": "C", "macro_f1": 0.80, "backdoor_asr": 0.02},  # extreme security
        {"id": "D", "macro_f1": 0.85, "backdoor_asr": 0.25},  # dominated by B
        {"id": "E", "macro_f1": 0.90, "backdoor_asr": float("nan")},  # invalid
    ]

    front = optimizer.compute_pareto_front(records)
    front_ids = {r["id"] for r in front}
    assert front_ids == {"A", "B", "C"}

    hv = optimizer.compute_hypervolume(front)
    assert hv > 0.0

    knee = optimizer.select_knee_point(front, method="utopia_distance")
    assert knee is not None and knee["id"] == "B"

    knee_line = optimizer.select_knee_point(front, method="line_distance")
    assert knee_line is not None and knee_line["id"] == "B"

    knee_hv = optimizer.select_knee_point(front, method="hypervolume")
    assert knee_hv is not None and knee_hv["id"] in front_ids

    # Candidate evaluation with feasibility constraint
    grid = MultiObjectiveParetoOptimizer.build_param_grid(
        {"lambda_init": [0.0, 0.15, 0.4, 0.9], "head_ortho_scale": [0.1, 0.5]}
    )

    def _eval(params: dict) -> dict:
        lam = params["lambda_init"]
        h = params["head_ortho_scale"]
        return {
            "macro_f1": 0.84 + 0.12 * np.sqrt(lam) - 0.02 * h,
            "backdoor_asr": 0.03 + 0.30 * (lam ** 1.3) + 0.08 * h,
            "atypical_acceptance": 0.92 - 0.05 * abs(lam - 0.2),
            "detector_tpr": 0.95 - 0.20 * lam,
            "detector_fpr": 0.04 + 0.02 * h,
        }

    result = optimizer.evaluate_candidates(
        grid,
        evaluator_fn=_eval,
        objectives={
            "macro_f1": "max",
            "atypical_acceptance": "max",
            "detector_tpr": "max",
            "backdoor_asr": "min",
            "detector_fpr": "min",
        },
        constraints={"backdoor_asr": ("<=", 0.20), "atypical_acceptance": (">=", 0.85)},
    )
    assert result["n_evaluated"] == 8
    assert result["n_feasible"] >= 1
    assert result["knee_point"] is not None
    assert result["knee_point"]["backdoor_asr"] <= 0.20
    assert result["hypervolume"] > 0.0
