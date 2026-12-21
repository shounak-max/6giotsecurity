"""
End-to-end integration tests across 6G data, residual models, cohort attacks,
registered defenses, extended metrics, 6G edge profiling, Pareto optimization,
and benchmark runner scripts.
"""

import os
import numpy as np
import pytest
import torch

from fl_ids.data.canary import NaiveBayesCanary
from fl_ids.data.partitioner import DirichletPartitioner
from fl_ids.data.preprocessor import LeakageFreePreprocessor
from fl_ids.data.synthetic_6g import generate_6g_iot_netflow
from fl_ids.defense import CoherenceRestoredSpectralAngularConsensus, MultiObjectiveParetoOptimizer
from fl_ids.edge.profiler import estimate_6g_slice_metrics, estimate_energy_mj
from fl_ids.federation import FederatedClient, FederatedServer, FederatedSimulator
from fl_ids.utils.metrics import (
    compute_calibration_metrics,
    compute_extended_classification_metrics,
    compute_malicious_detection_metrics,
    compute_privacy_leakage_metrics,
    compute_statistical_significance,
)
from scripts.optimize_pareto_defense import run_pareto_optimization
from scripts.run_6g_comprehensive_benchmark import (
    ALL_DEFENSES,
    CoordinatedCohortAttack,
    build_defense,
    build_statistical_comparisons,
    run_benchmark_suite,
)


def test_6g_dataset_canary_and_residual_simulation():
    """Verifies 14-class 6G dataset schema, canary audit, residual model, and CR-SAC."""
    df, labels, meta = generate_6g_iot_netflow(
        n_samples=700,
        n_features=48,
        inject_placeholders=False,
        random_state=42,
    )
    assert df.shape == (700, 48)
    assert set(np.unique(labels)).issubset(set(range(14)))
    for required_key in ("class_names", "rare_classes", "slice_profiles", "n_samples", "n_features"):
        assert required_key in meta

    X = df.to_numpy(dtype=np.float32)
    X_clients, y_clients, X_root, y_root = LeakageFreePreprocessor.extract_disjoint_root_set(
        X, labels, root_size=70, random_state=42
    )
    preproc = LeakageFreePreprocessor(random_state=42)
    X_clients_scaled = preproc.fit_transform(X_clients)
    X_root_scaled = preproc.transform(X_root)

    n_train = 450
    X_train, y_train = X_clients_scaled[:n_train], y_clients[:n_train]
    X_test, y_test = X_clients_scaled[n_train:], y_clients[n_train:]

    canary_res = NaiveBayesCanary().audit(X_train, y_train, X_test, y_test)
    assert canary_res["is_leakage_suspected"] is False

    partitioner = DirichletPartitioner(num_clients=6, alpha=0.3, random_state=42)
    splits, p_meta = partitioner.partition(y_train, atypical_class_ids=meta["rare_classes"])

    cohort_atk = CoordinatedCohortAttack(mode="alie", z_scale=1.5)
    clients = [
        FederatedClient(
            client_id=cid,
            X_train=X_train[splits[cid]],
            y_train=y_train[splits[cid]],
            batch_size=32,
            local_epochs=1,
            learning_rate=0.01,
            attack=cohort_atk if cid == 0 else None,
            model_type="residual_mlp",
        )
        for cid in range(6)
    ]

    defense = CoherenceRestoredSpectralAngularConsensus()
    defense.reset_state()
    server = FederatedServer(
        input_dim=48,
        num_classes=14,
        aggregator=defense,
        X_root=X_root_scaled,
        y_root=y_root,
        model_type="residual_mlp",
    )

    for method_name in ("get_weights_dict", "set_weights_dict", "extract_features", "get_flattened_params"):
        assert hasattr(server.global_model, method_name)

    sim = FederatedSimulator(
        server=server,
        clients=clients,
        X_test=X_test,
        y_test=y_test,
        atypical_client_ids=p_meta["atypical_clients"],
        rare_class_ids=meta["rare_classes"],
        backdoor_target_class=0,
    )
    history = sim.run(num_rounds=2, verbose=False)
    assert len(history) == 2
    assert np.isfinite(history[-1]["macro_f1"])


def test_all_defenses_and_cohort_contract():
    """Verifies BaseAggregator metadata and BaseAttack cohort interface across all registered defenses."""
    rng = np.random.RandomState(42)
    global_weights = {
        "feature_extractor.0.weight": np.zeros((16, 8), dtype=np.float32),
        "classifier.weight": np.zeros((4, 16), dtype=np.float32),
    }
    root_grad = {
        "feature_extractor.0.weight": np.ones((16, 8), dtype=np.float32) * 0.05,
        "classifier.weight": np.ones((4, 16), dtype=np.float32) * 0.05,
    }
    benign_updates = {
        cid: {
            k: v + root_grad[k] + rng.normal(0.0, 0.005, size=v.shape).astype(np.float32)
            for k, v in global_weights.items()
        }
        for cid in range(2, 8)
    }
    raw_mal = {
        cid: {k: v.copy() for k, v in global_weights.items()}
        for cid in (0, 1)
    }

    atk = CoordinatedCohortAttack(mode="ipm", ipm_epsilon=2.0)
    poisoned_mal = atk.poison_cohort(raw_mal, benign_updates, global_weights, round_idx=1)
    assert set(poisoned_mal.keys()) == {0, 1}
    all_updates = {**poisoned_mal, **benign_updates}

    for def_name in ALL_DEFENSES:
        agg = build_defense(def_name, num_malicious=2)
        if hasattr(agg, "reset_state"):
            agg.reset_state()
        if hasattr(agg, "update_round"):
            agg.update_round(1)
        if def_name == "cag":
            with pytest.raises(
                ValueError,
                match="requires clean server_root_data and server_model",
            ):
                agg.aggregate(
                    client_updates=all_updates,
                    global_weights=global_weights,
                    server_root_grad=root_grad,
                )
            continue
        if def_name == "classwise_risk_guard":
            with pytest.raises(
                ValueError,
                match="ClasswiseRiskGuard requires clean root data and forward_fn",
            ):
                agg.aggregate(
                    client_updates=all_updates,
                    global_weights=global_weights,
                    server_root_grad=root_grad,
                )
            root_x = rng.normal(0.0, 1.0, size=(4, 8)).astype(np.float32)
            root_y = np.array([0, 1, 2, 3], dtype=np.int64)

            def _tiny_forward_fn(weights, x_batch):
                h = np.maximum(0.0, np.asarray(x_batch, dtype=np.float32) @ weights["feature_extractor.0.weight"].T)
                return h @ weights["classifier.weight"].T

            new_w, meta = agg.aggregate(
                client_updates=all_updates,
                global_weights=global_weights,
                server_root_grad=root_grad,
                server_root_data=(root_x, root_y),
                forward_fn=_tiny_forward_fn,
            )
            assert set(new_w.keys()) == set(global_weights.keys())
            assert "accepted_clients" in meta
            assert "rejected_clients" in meta
            assert "classwise_risk_guard" in meta
            assert ("trust_scores" in meta) or ("diagnostics" in meta)
            continue
        new_w, meta = agg.aggregate(
            client_updates=all_updates,
            global_weights=global_weights,
            server_root_grad=root_grad,
        )
        assert set(new_w.keys()) == set(global_weights.keys())
        assert "accepted_clients" in meta
        assert "rejected_clients" in meta
        assert ("trust_scores" in meta) or ("diagnostics" in meta)


def test_candidate_pairwise_comparisons_cover_every_other_defense():
    records_by_attack = {
        "none": {
            defense: [
                {
                    "macro_f1": 0.2 + 0.01 * seed + 0.005 * index,
                    "rare_class_mean_recall": 0.1,
                    "backdoor_asr": 0.0,
                    "atypical_acceptance_rate": 1.0,
                    "detection_f1": 0.2,
                }
                for seed in range(3)
            ]
            for index, defense in enumerate(ALL_DEFENSES)
        }
    }

    comparisons = build_statistical_comparisons(
        records_by_cell=records_by_attack,
        proposed_defense="cr_sac",
        n_bootstrap=100,
    )

    assert set(comparisons["none"]) == set(ALL_DEFENSES) - {
        "cr_sac"
    }


def test_extended_metrics_edge_profiler_and_significance():
    """Verifies calibration, extended metrics, privacy leakage, 6G edge estimates, and stats."""
    rng = np.random.RandomState(7)
    y_true = np.array([0, 0, 1, 2, 12, 13, 0, 12, 13, 2])
    y_prob = rng.dirichlet(np.ones(14), size=len(y_true)).astype(np.float64)
    y_pred = np.argmax(y_prob, axis=1)

    cal = compute_calibration_metrics(y_true=y_true, probs=y_prob, n_bins=5)
    assert "ece" in cal and np.isfinite(cal["ece"])

    ext = compute_extended_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        rare_class_ids=[12, 13],
        benign_class_id=0,
    )
    assert "macro_f1" in ext and "rare_class_mean_recall" in ext

    det = compute_malicious_detection_metrics(
        y_malicious_true_ids=[0, 1],
        flagged_or_rejected_ids=[0, 3],
        all_client_ids=list(range(6)),
        anomaly_scores={0: 0.9, 1: 0.7, 2: 0.1, 3: 0.6, 4: 0.2, 5: 0.05},
    )
    assert det["precision"] == pytest.approx(0.5)
    assert det["recall"] == pytest.approx(0.5)

    priv_zero = compute_privacy_leakage_metrics(
        client_update_delta=np.zeros(16, dtype=np.float32),
        reference_sample_grad=np.ones(16, dtype=np.float32),
    )
    assert np.isfinite(priv_zero["cosine_similarity"])

    slice_m = estimate_6g_slice_metrics(payload_bytes=4096, slice_type="URLLC", snr_db=20.0, ris_elements=64, batch_size=1)
    energy = estimate_energy_mj(flops=100000.0, payload_bytes=4096, slice_type="URLLC")
    assert isinstance(slice_m, dict) and len(slice_m) > 0
    if isinstance(energy, dict):
        energy_val = float(energy["total_energy_mj"])
    else:
        energy_val = float(energy)
    assert np.isfinite(energy_val) and energy_val >= 0.0

    sig = compute_statistical_significance(
        scores_a=[0.81, 0.82, 0.80, 0.83, 0.81],
        scores_b=[0.80, 0.81, 0.79, 0.82, 0.80],
        tost_margin=0.02,
        n_bootstrap=200,
        seed=42,
    )
    assert isinstance(sig, dict) and len(sig) > 0


def test_pareto_optimizer_and_benchmark_scripts_smoke(tmp_path):
    """Runs Pareto frontier extraction and both script suites on tiny deterministic smoke inputs."""
    records = [
        {"candidate_id": "c1", "macro_f1": 0.82, "backdoor_asr": 0.05, "energy_mj": 1.2},
        {"candidate_id": "c2", "macro_f1": 0.78, "backdoor_asr": 0.15, "energy_mj": 1.5},
        {"candidate_id": "c3", "macro_f1": 0.75, "backdoor_asr": 0.02, "energy_mj": 0.9},
    ]
    objectives = {"macro_f1": "max", "backdoor_asr": "min", "energy_mj": "min"}
    optimizer = MultiObjectiveParetoOptimizer()
    front = optimizer.compute_pareto_front(records, objectives)
    front_ids = {r["candidate_id"] for r in front}
    assert "c1" in front_ids and "c3" in front_ids
    assert "c2" not in front_ids
    knee = optimizer.select_knee_point(front)
    assert knee["candidate_id"] in front_ids

    bench_dir = str(tmp_path / "bench_results")
    bench_out = run_benchmark_suite(
        defenses=["fedavg", "cr_sac"],
        attacks=["none", "6g_slice_flooding_backdoor", "dos_availability"],
        seeds=[3001, 3002],
        n_samples=600,
        n_features=48,
        num_clients=6,
        num_malicious=1,
        num_rounds=1,
        model_type="residual_mlp",
        output_dir=bench_dir,
        verbose=False,
    )
    assert os.path.exists(os.path.join(bench_dir, "6g_comprehensive_benchmark.json"))
    assert os.path.exists(os.path.join(bench_dir, "6g_statistical_significance_table.md"))
    assert "6g_slice_flooding_backdoor" in bench_out["summary_by_attack"]
    dos_trial = bench_out["per_seed_records"]["dos_availability"]["fedavg"][0]
    assert dos_trial["simulated_unavailable_clients"] == 1
    assert dos_trial["simulated_available_clients"] == 5
    assert dos_trial["availability_ratio"] == pytest.approx(5.0 / 6.0)
    assert dos_trial["estimated_active_client_round_energy_mj"] > 0.0
    assert dos_trial["estimated_total_system_energy_mj"] > 0.0
    assert dos_trial["round_energy_efficiency_bits_per_j"] > 0.0
    assert "dos_availability" in bench_out["config"]["attacks"]
    assert "no network traffic" in bench_out["config"]["dos_simulation_scope"]

    pareto_dir = str(tmp_path / "pareto_results")
    pareto_out = run_pareto_optimization(
        seeds=[3001, 3002],
        attacks=["none"],
        n_samples=600,
        n_features=48,
        num_clients=6,
        num_malicious=1,
        num_rounds=1,
        output_dir=pareto_dir,
        quick=True,
        verbose=False,
    )
    assert os.path.exists(os.path.join(pareto_dir, "pareto_optimization_6g.json"))
    assert os.path.exists(os.path.join(pareto_dir, "pareto_frontier_summary.md"))
    assert "selected_knee_point" in pareto_out
