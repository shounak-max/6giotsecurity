import inspect

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn as nn

from fl_ids.data.nftoniot import _stratified_reservoir_sample
from fl_ids.defense.conformal_attribution import (
    ConformalAttributionGate,
    class_conditional_gini,
    compute_gini,
    conformal_upper_tail_p_values,
    holm_stepdown,
    minimum_null_models,
)
from fl_ids.federation import FederatedClient, FederatedServer, FederatedSimulator
from fl_ids.federation.registry import create_defense


def test_gini_is_zero_for_uniform_and_high_for_concentrated_values():
    assert compute_gini([1.0, 1.0, 1.0, 1.0]) == pytest.approx(0.0)
    assert compute_gini([0.0, 0.0, 0.0, 1.0]) == pytest.approx(0.75)


def test_gini_rejects_negative_or_non_finite_values():
    with pytest.raises(ValueError, match="non-negative"):
        compute_gini([1.0, -0.1])
    with pytest.raises(ValueError, match="finite"):
        compute_gini([1.0, np.nan])


def test_class_conditional_gini_is_invariant_to_feature_permutation():
    model = nn.Linear(4, 3, bias=True)
    with torch.no_grad():
        model.weight.copy_(
            torch.tensor(
                [
                    [0.5, -0.2, 0.1, 0.8],
                    [-0.3, 0.7, 0.4, -0.1],
                    [0.2, 0.1, -0.6, 0.3],
                ]
            )
        )
        model.bias.copy_(torch.tensor([0.2, -0.1, 0.3]))
    X = np.asarray(
        [[0.1, 0.5, -0.4, 0.9], [0.3, -0.2, 0.7, 0.1], [-0.1, 0.2, 0.4, 0.6]],
        dtype=np.float32,
    )
    y = np.asarray([0, 1, 2], dtype=np.int64)
    original = class_conditional_gini(model, X, y, num_classes=3)

    permutation = np.asarray([2, 0, 3, 1])
    permuted_model = nn.Linear(4, 3, bias=True)
    with torch.no_grad():
        permuted_model.weight.copy_(model.weight[:, permutation])
        permuted_model.bias.copy_(model.bias)
    permuted = class_conditional_gini(
        permuted_model, X[:, permutation], y, num_classes=3
    )

    assert permuted == pytest.approx(original)


def test_conformal_upper_tail_p_values_count_ties_conservatively():
    null_scores = np.asarray([[0.1, 0.4], [0.2, 0.5], [0.2, 0.6]])
    observed = np.asarray([0.2, 0.55])

    assert conformal_upper_tail_p_values(null_scores, observed) == pytest.approx(
        [0.75, 0.5]
    )


def test_holm_stepdown_stops_after_first_failed_hypothesis():
    assert holm_stepdown([0.001, 0.02, 0.04], alpha=0.05).tolist() == [
        True,
        True,
        True,
    ]
    assert holm_stepdown([0.001, 0.03, 0.04], alpha=0.05).tolist() == [
        True,
        False,
        False,
    ]


def test_minimum_null_size_respects_multiple_testing_resolution():
    assert minimum_null_models(alpha=0.05, num_hypotheses=10) == 199
    assert minimum_null_models(alpha=0.1, num_hypotheses=10) == 99


def test_cag_aggregates_without_attacker_fraction_or_client_oracle():
    model_kwargs = {
        "hidden_dims": [4],
        "dropout": 0.0,
        "use_batchnorm": False,
    }
    X_root = np.asarray(
        [
            [-1.0, -0.5],
            [-0.8, -0.3],
            [-0.5, -0.9],
            [-0.2, -0.7],
            [0.2, 0.7],
            [0.5, 0.9],
            [0.8, 0.3],
            [1.0, 0.5],
            [-0.7, -0.2],
            [-0.3, -0.8],
            [0.3, 0.8],
            [0.7, 0.2],
        ],
        dtype=np.float32,
    )
    y_root = np.asarray([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1])
    aggregator = create_defense(
        "cag", alpha=0.5, null_model_count=3, random_seed=37
    )
    assert isinstance(aggregator, ConformalAttributionGate)
    aggregate_parameters = inspect.signature(aggregator.aggregate).parameters
    assert "f" not in aggregate_parameters
    assert "num_malicious" not in aggregate_parameters
    assert "atypical_client_ids" not in aggregate_parameters

    server = FederatedServer(
        input_dim=2,
        num_classes=2,
        aggregator=aggregator,
        X_root=X_root,
        y_root=y_root,
        model_type="mlp",
        model_kwargs=model_kwargs,
    )
    client_updates = {}
    client_counts = {}
    for client_id, indices in enumerate((np.arange(0, 6), np.arange(6, 12))):
        client = FederatedClient(
            client_id=client_id,
            X_train=X_root[indices],
            y_train=y_root[indices],
            batch_size=3,
            local_epochs=1,
            learning_rate=0.01,
            model_type="mlp",
            model_kwargs=model_kwargs,
            num_classes=2,
        )
        client_updates[client_id], _ = client.train(server.global_weights)
        client_counts[client_id] = len(indices)

    metadata = server.aggregate_round(
        client_updates,
        client_sample_counts=client_counts,
        round_idx=0,
        rare_class_ids=[],
    )

    assert metadata["cag"]["null_model_count"] == 3
    assert metadata["cag"]["d_fit_samples"] == 6
    assert metadata["cag"]["d_cal_samples"] == 6
    assert sorted(metadata["accepted_clients"] + metadata["rejected_clients"]) == [
        0,
        1,
    ]
    assert np.isfinite(server.global_weights["classifier.weight"]).all()

    history = FederatedSimulator(
        server=server,
        clients=[
            FederatedClient(
                client_id=client_id,
                X_train=X_root[indices],
                y_train=y_root[indices],
                batch_size=3,
                local_epochs=1,
                learning_rate=0.01,
                model_type="mlp",
                model_kwargs=model_kwargs,
                num_classes=2,
            )
            for client_id, indices in enumerate((np.arange(0, 6), np.arange(6, 12)))
        ],
        X_test=X_root,
        y_test=y_root,
        rare_class_ids=[],
    ).run(num_rounds=1, verbose=False)

    assert history[0]["defense_telemetry"]["cag"]["null_model_count"] == 3


def test_stratified_reservoir_sampling_is_seeded_and_not_file_order_biased(tmp_path):
    rows = pa.table(
        {
            "Attack": ["A"] * 1000 + ["B"] * 1000,
            "value": list(range(1000)) + list(range(1000, 2000)),
        }
    )
    parquet_path = tmp_path / "ordered.parquet"
    pq.write_table(rows, parquet_path, row_group_size=250)

    first = _stratified_reservoir_sample(
        pq.ParquetFile(parquet_path),
        ["Attack", "value"],
        {"A": 40, "B": 40},
        np.random.RandomState(271),
        batch_size=100,
    )
    repeat = _stratified_reservoir_sample(
        pq.ParquetFile(parquet_path),
        ["Attack", "value"],
        {"A": 40, "B": 40},
        np.random.RandomState(271),
        batch_size=100,
    )

    assert len(first) == 80
    assert first["Attack"].value_counts().to_dict() == {"A": 40, "B": 40}
    assert first.equals(repeat)
    assert (first.loc[first["Attack"] == "A", "value"] >= 500).any()
    assert (first.loc[first["Attack"] == "B", "value"] < 1500).any()


def test_stratified_reservoir_sampling_rejects_unavailable_quotas(tmp_path):
    parquet_path = tmp_path / "short.parquet"
    pq.write_table(pa.table({"Attack": ["A", "A"], "value": [1, 2]}), parquet_path)

    with pytest.raises(ValueError, match="does not contain enough rows"):
        _stratified_reservoir_sample(
            pq.ParquetFile(parquet_path),
            ["Attack", "value"],
            {"A": 3},
            np.random.RandomState(1),
            batch_size=1,
        )
