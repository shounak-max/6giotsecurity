import inspect
import warnings

import numpy as np
import pytest

from fl_ids.attacks import SliceFloodingBackdoorAttack
from fl_ids.defense import (
    CoherenceRestoredSpectralAngularConsensus,
    CoherenceRestoredSpectralAngularConsensusNoMomentum,
)
from fl_ids.federation import FederatedServer, create_defense
from scripts.run_6g_comprehensive_benchmark import (
    ALL_DEFENSES,
    build_attack,
    build_defense,
)


def _updates(global_weights, deltas):
    return {
        client_id: {
            key: np.asarray(value).copy()
            + np.asarray(deltas[client_id][key], dtype=np.asarray(value).dtype)
            for key, value in global_weights.items()
            if np.issubdtype(np.asarray(value).dtype, np.floating)
        }
        for client_id in deltas
    }


def _simple_weights():
    return {
        "body.weight": np.zeros(2, dtype=np.float32),
        "classifier.weight": np.zeros(2, dtype=np.float32),
        "counter": np.asarray([3], dtype=np.int64),
    }


def test_empty_and_malformed_updates_are_safe_and_explicit():
    global_weights = _simple_weights()
    defense = CoherenceRestoredSpectralAngularConsensus()

    empty_result, empty_meta = defense.aggregate({}, global_weights)
    assert empty_meta["cohort_status"] == "empty"
    assert empty_meta["accepted_clients"] == []
    assert np.array_equal(empty_result["body.weight"], global_weights["body.weight"])
    assert empty_result["body.weight"] is not global_weights["body.weight"]

    malformed = {
        0: {},
        1: {"body.weight": np.zeros(3, dtype=np.float32)},
        2: {
            "body.weight": np.ones(2, dtype=np.float32),
            "classifier.weight": np.asarray([np.nan, 0.0], dtype=np.float32),
        },
        3: {
            "body.weight": np.asarray([0.1, 0.2], dtype=np.float32),
            "classifier.weight": np.asarray([0.2, 0.1], dtype=np.float32),
        },
    }
    result, metadata = defense.aggregate(malformed, global_weights)
    assert metadata["accepted_clients"] == [3]
    assert metadata["rejected_clients"] == [0, 1, 2]
    assert metadata["rejection_reasons"] == {
        0: "missing_float_tensor",
        1: "shape_mismatch",
        2: "non_finite_update",
    }
    assert np.all(np.isfinite(result["body.weight"]))
    assert np.array_equal(result["counter"], global_weights["counter"])

    invalid_only, invalid_meta = defense.aggregate(
        {
            4: {
                "body.weight": np.asarray([np.inf, 0.0], dtype=np.float32),
                "classifier.weight": np.zeros(2, dtype=np.float32),
            }
        },
        global_weights,
    )
    assert invalid_meta["cohort_status"] == "no_valid_updates"
    assert invalid_meta["accepted_clients"] == []
    assert invalid_meta["rejected_clients"] == [4]
    assert np.array_equal(invalid_only["body.weight"], global_weights["body.weight"])


def test_accepted_updates_are_weighted_by_client_sample_counts():
    global_weights = {"body.weight": np.zeros(1, dtype=np.float32)}
    updates = {
        0: {"body.weight": np.asarray([1.0], dtype=np.float32)},
        1: {"body.weight": np.asarray([3.0], dtype=np.float32)},
    }
    defense = CoherenceRestoredSpectralAngularConsensus(
        enable_log_norm=False,
        enable_head_body_angular=False,
        enable_spectral_score=False,
        enable_dominance_surgery=False,
        enable_coherence_restoration=False,
        enable_momentum=False,
    )

    result, metadata = defense.aggregate(
        updates,
        global_weights,
        client_sample_counts={0: 1, 1: 3},
    )

    assert metadata["accepted_clients"] == [0, 1]
    assert metadata["cr_sac"]["aggregation_weights"] == {0: 0.25, 1: 0.75}
    assert np.allclose(result["body.weight"], [2.5])


def test_unsupported_root_inputs_are_explicitly_deprecated():
    global_weights = {"body.weight": np.zeros(1, dtype=np.float32)}
    updates = {
        0: {"body.weight": np.asarray([1.0], dtype=np.float32)},
        1: {"body.weight": np.asarray([3.0], dtype=np.float32)},
    }
    defense = CoherenceRestoredSpectralAngularConsensus(
        enable_log_norm=False,
        enable_head_body_angular=False,
        enable_spectral_score=False,
        enable_dominance_surgery=False,
        enable_coherence_restoration=False,
        enable_momentum=False,
    )

    with pytest.warns(DeprecationWarning, match="does not use.*root"):
        result, metadata = defense.aggregate(
            updates,
            global_weights,
            server_root_grad={"body.weight": np.asarray([10.0], dtype=np.float32)},
            server_root_data=(
                np.asarray([[0.0]], dtype=np.float32),
                np.asarray([0], dtype=np.int64),
            ),
            class_conditional_grads={0: np.asarray([10.0], dtype=np.float32)},
        )

    assert metadata["cr_sac"]["unsupported_inputs"] == [
        "server_root_grad",
        "server_root_data",
        "class_conditional_grads",
    ]
    assert np.allclose(result["body.weight"], [2.0])


def test_server_omits_root_signals_for_cr_sac():
    defense = CoherenceRestoredSpectralAngularConsensus(
        enable_log_norm=False,
        enable_head_body_angular=False,
        enable_spectral_score=False,
        enable_dominance_surgery=False,
        enable_coherence_restoration=False,
        enable_momentum=False,
    )
    server = FederatedServer(
        input_dim=2,
        num_classes=2,
        aggregator=defense,
        X_root=np.zeros((2, 2), dtype=np.float32),
        y_root=np.asarray([0, 1], dtype=np.int64),
    )
    updates = {
        cid: {
            key: (
                value + 0.01
                if np.issubdtype(value.dtype, np.floating)
                else value.copy()
            )
            for key, value in server.global_weights.items()
        }
        for cid in range(3)
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        metadata = server.aggregate_round(updates, round_idx=1)

    assert not any(item.category is DeprecationWarning for item in caught)
    assert metadata["cr_sac"]["unsupported_inputs"] == []


def test_benign_cohort_is_not_dropped_and_availability_is_separate():
    global_weights = _simple_weights()
    updates = _updates(
        global_weights,
        {
            cid: {
                "body.weight": np.asarray([0.10 + cid * 0.001, 0.08], dtype=np.float32),
                "classifier.weight": np.asarray([0.06, 0.09 + cid * 0.001], dtype=np.float32),
            }
            for cid in range(4)
        },
    )
    defense = CoherenceRestoredSpectralAngularConsensus()
    _, meta = defense.aggregate(updates, global_weights)
    assert meta["accepted_clients"] == [0, 1, 2, 3]
    assert meta["rejected_clients"] == []
    assert meta["flagged_clients"] == []

    server = FederatedServer(
        input_dim=2,
        num_classes=2,
        aggregator=CoherenceRestoredSpectralAngularConsensus(),
    )
    base = server.global_weights
    server_updates = {
        cid: {
            key: value.copy()
            for key, value in base.items()
        }
        for cid in (0, 2)
    }
    server_meta = server.aggregate_round(
        server_updates,
        scheduled_client_ids=[0, 1, 2],
        atypical_client_ids=[2],
        round_idx=1,
    )
    availability = server_meta["availability"]
    assert availability["available_client_ids"] == [0, 2]
    assert availability["unavailable_client_ids"] == [1]
    assert availability["availability_ratio"] == 2.0 / 3.0
    assert isinstance(server_meta["aggregation_process_cpu_time_ns"], int)
    assert isinstance(server_meta["aggregation_wall_time_ns"], int)
    assert server_meta["aggregation_cpu_time_sec"] >= 0.0
    assert server_meta["aggregation_wall_time_sec"] >= 0.0
    assert server_meta["cr_sac"]["availability"] == availability


def test_anomaly_rejection_is_bounded_and_atypical_clients_are_shielded():
    global_weights = _simple_weights()
    deltas = {
        cid: {
            "body.weight": np.asarray([0.1, 0.1], dtype=np.float32),
            "classifier.weight": np.asarray([0.1, 0.1], dtype=np.float32),
        }
        for cid in range(8)
    }
    deltas[6] = {
        "body.weight": np.asarray([-15.0, -15.0], dtype=np.float32),
        "classifier.weight": np.asarray([-15.0, -15.0], dtype=np.float32),
    }
    deltas[7] = {
        "body.weight": np.asarray([-20.0, -20.0], dtype=np.float32),
        "classifier.weight": np.asarray([-20.0, -20.0], dtype=np.float32),
    }
    updates = _updates(global_weights, deltas)
    defense = CoherenceRestoredSpectralAngularConsensus(
        client_clip_norm=100.0,
        atypical_min_evidence=5,
        atypical_extreme_z=1000.0,
        max_rejection_fraction=0.25,
        max_rejections=1,
    )

    _, metadata = defense.aggregate(
        updates, global_weights, atypical_client_ids=[7], round_idx=1
    )
    telemetry = metadata["cr_sac"]
    assert telemetry["rejection_limit"] == 1
    assert len(telemetry["rejected_for_anomaly"]) <= 1
    assert telemetry["atypical_shielded_clients"] == [7]
    assert 7 in metadata["flagged_clients"]
    assert 7 not in metadata["rejected_clients"]
    assert len(metadata["rejected_clients"]) <= 1
    assert set(metadata["flagged_clients"]).issubset(set(range(8)))


def test_coherence_restoration_gamma_max_caps_final_multiplier():
    with pytest.raises(ValueError, match="final-multiplier cap"):
        CoherenceRestoredSpectralAngularConsensus(gamma_max=1.5)
    defense = CoherenceRestoredSpectralAngularConsensus(
        coherence_blend=1.0,
        gamma_max=1.25,
    )
    restored, multiplier, changed = defense._restore_layer_coherence(
        np.asarray([1.0, 0.0]), np.asarray([0.0, 100.0])
    )
    assert changed is True
    assert multiplier == 1.25
    assert np.linalg.norm(restored) <= 1.25 * np.linalg.norm([1.0, 0.0]) + 1e-12


def test_momentum_alignment_reset_and_state_reset():
    global_weights = {"classifier.weight": np.zeros(2, dtype=np.float32)}
    positive = _updates(
        global_weights,
        {cid: {"classifier.weight": np.asarray([1.0, 0.2], dtype=np.float32)} for cid in range(4)},
    )
    negative = _updates(
        global_weights,
        {cid: {"classifier.weight": np.asarray([-1.0, -0.2], dtype=np.float32)} for cid in range(4)},
    )
    defense = CoherenceRestoredSpectralAngularConsensus(
        enable_head_body_angular=False,
        enable_spectral_score=False,
        enable_log_norm=False,
        enable_dominance_surgery=False,
        enable_coherence_restoration=False,
        momentum_beta=0.9,
    )
    defense.aggregate(positive, global_weights, round_idx=1)
    second, metadata = defense.aggregate(negative, global_weights, round_idx=2)
    assert metadata["cr_sac"]["momentum_alignment"]["classifier.weight"] < 0.0
    assert np.allclose(second["classifier.weight"], [-1.0, -0.2])
    assert defense._momentum
    assert defense._temporal_anomaly
    defense.reset_state()
    assert defense._momentum == {}
    assert defense._temporal_anomaly == {}
    assert defense._current_round is None


def test_temporal_anomaly_memory_accumulates_and_decays():
    global_weights = {"body.weight": np.zeros(2, dtype=np.float32)}
    deltas = {
        cid: {"body.weight": np.asarray([0.1, 0.1], dtype=np.float32)}
        for cid in range(4)
    }
    deltas[3] = {"body.weight": np.asarray([8.0, 8.0], dtype=np.float32)}
    defense = CoherenceRestoredSpectralAngularConsensus(
        enable_head_body_angular=False,
        enable_spectral_score=False,
        enable_dominance_surgery=False,
        enable_coherence_restoration=False,
        enable_momentum=False,
        client_clip_norm=100.0,
    )
    updates = _updates(global_weights, deltas)
    _, first = defense.aggregate(updates, global_weights, round_idx=1)
    _, second = defense.aggregate(updates, global_weights, round_idx=2)
    first_score = first["diagnostics"][3]["temporal_anomaly_score"]
    second_score = second["diagnostics"][3]["temporal_anomaly_score"]
    assert second_score > first_score

    benign_updates = _updates(
        global_weights,
        {
            cid: {"body.weight": np.asarray([0.1, 0.1], dtype=np.float32)}
            for cid in range(4)
        },
    )
    _, benign_round = defense.aggregate(
        benign_updates, global_weights, round_idx=3
    )
    assert benign_round["diagnostics"][3]["temporal_anomaly_score"] < second_score
    defense.reset_state()
    assert defense._temporal_anomaly == {}


def test_no_momentum_ablation_is_distinct_and_registered():
    full = build_defense("cr_sac")
    ablation = build_defense("cr_sac_no_momentum")
    registered_ablation = create_defense("cr_sac_no_momentum")
    assert isinstance(full, CoherenceRestoredSpectralAngularConsensus)
    assert full.enable_momentum is True
    assert isinstance(ablation, CoherenceRestoredSpectralAngularConsensusNoMomentum)
    assert ablation.enable_momentum is False
    assert isinstance(registered_ablation, CoherenceRestoredSpectralAngularConsensusNoMomentum)
    assert registered_ablation.enable_momentum is False
    assert {"cr_sac", "cr_sac_no_momentum"}.issubset(set(ALL_DEFENSES))


def test_aggregator_api_does_not_receive_final_test_data():
    parameter_names = set(
        inspect.signature(CoherenceRestoredSpectralAngularConsensus.aggregate).parameters
    )
    assert "X_test" not in parameter_names
    assert "y_test" not in parameter_names


def test_slice_flooding_attack_is_not_the_generic_adaptive_trigger():
    adaptive, adaptive_trigger = build_attack("adaptive_backdoor", n_features=48)
    slice_attack, slice_trigger = build_attack(
        "6g_slice_flooding_backdoor", n_features=48
    )
    assert adaptive is not None
    assert isinstance(slice_attack, SliceFloodingBackdoorAttack)
    assert adaptive_trigger is not None
    assert slice_trigger is slice_attack
    probe = np.zeros((2, 48), dtype=np.float32)
    adaptive_result = adaptive_trigger.apply_trigger(probe)
    slice_result = slice_trigger.apply_trigger(probe)
    assert np.flatnonzero(adaptive_result[0]).tolist() == [0, 1, 2]
    assert np.flatnonzero(slice_result[0]).tolist() == [37, 38, 39, 47]
    assert not np.array_equal(adaptive_result, slice_result)
