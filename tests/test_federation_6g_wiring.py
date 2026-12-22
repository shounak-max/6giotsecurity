"""
Integration and unit tests for 6G FL-IDS federation wiring:
- Backward compatibility of FederatedClient, FederatedServer, FederatedSimulator
- Model, attack, and defense factory registries (including EdgeResidualIDSNet & CR-SAC)
- Round-level cohort attack coordination (set_round & poison_cohort)
- Malicious-client ground-truth detection tracking, 6G edge telemetry, calibration, and privacy leakage probes
- YAML config loading and build_simulator_from_config
"""

from pathlib import Path
from typing import Dict
import numpy as np
import pytest

from fl_ids.attacks.base import BaseAttack
from fl_ids.data.partitioner import DirichletPartitioner
from fl_ids.data.preprocessor import LeakageFreePreprocessor
from fl_ids.data.synthetic_6g import generate_6g_iot_netflow
from fl_ids.federation import (
    FederatedClient,
    FederatedServer,
    FederatedSimulator,
    build_simulator_from_config,
    create_attack,
    create_defense,
    create_model,
    list_supported_attacks,
    list_supported_defenses,
    list_supported_models,
    load_experiment_config,
)


class _SpyCohortAttack(BaseAttack):
    """Deterministic cohort attack double verifying round-level coordination hooks."""

    def __init__(self, scale: float = 2.0):
        self.scale = scale
        self.seen_rounds = []
        self.cohort_calls = []

    def poison_data(self, X, y, client_id: int):
        return X, y

    def poison_update(self, local_weights, global_weights, client_id: int):
        return local_weights

    def set_round(self, round_idx: int) -> None:
        self.seen_rounds.append(round_idx)

    def poison_cohort(
        self,
        malicious_updates: Dict[int, Dict[str, np.ndarray]],
        benign_updates: Dict[int, Dict[str, np.ndarray]],
        global_weights: Dict[str, np.ndarray],
        round_idx: int,
    ) -> Dict[int, Dict[str, np.ndarray]]:
        self.cohort_calls.append(
            {
                "round_idx": round_idx,
                "mal_ids": sorted(malicious_updates.keys()),
                "ben_ids": sorted(benign_updates.keys()),
            }
        )
        out = {}
        for cid, weights in malicious_updates.items():
            out[cid] = {
                k: (
                    global_weights[k] - self.scale * (weights[k] - global_weights[k])
                    if np.issubdtype(weights[k].dtype, np.floating)
                    else weights[k].copy()
                )
                for k in weights
            }
        return out


def test_registry_listings_and_validation():
    assert "mlp" in list_supported_models()
    assert "residual_mlp" in list_supported_models()
    assert "cr_sac" in list_supported_defenses()
    assert "cag" in list_supported_defenses()
    assert "facs_fl" in list_supported_defenses()
    for atk in (
        "alie",
        "ipm",
        "min_max",
        "min_sum",
        "dba",
        "sybil",
        "free_rider",
        "slow_drift",
        "ddos",
        "mqtt",
        "6g_slice_flooding",
    ):
        assert atk in list_supported_attacks()

    with pytest.raises(ValueError):
        create_model("nonexistent_model")
    with pytest.raises(ValueError):
        create_defense("nonexistent_defense")
    with pytest.raises(ValueError):
        create_attack("nonexistent_attack")
    assert create_attack("none") is None


def test_model_and_defense_factories_6g():
    mlp = create_model("mlp", input_dim=48, num_classes=14)
    res_net = create_model("residual_mlp", input_dim=48, num_classes=14, hidden_dim=64)
    assert len(mlp.get_weights_dict()) > 0
    assert len(res_net.get_weights_dict()) > 0

    for defense_name in ("fedavg", "fltrust", "cr_sac", "cr_sac_no_momentum", "facs_fl"):
        agg = create_defense(defense_name, client_clip_norm=10.0)
        assert hasattr(agg, "aggregate")


def test_cohort_attack_round_coordination():
    np.random.seed(42)
    X = np.random.randn(200, 12).astype(np.float32)
    y = np.random.randint(0, 4, size=200)

    spy = _SpyCohortAttack(scale=3.0)
    clients = [
        FederatedClient(0, X[:40], y[:40], local_epochs=1, attack=spy, num_classes=4),
        FederatedClient(1, X[40:80], y[40:80], local_epochs=1, attack=spy, num_classes=4),
        FederatedClient(2, X[80:120], y[80:120], local_epochs=1, attack=None, num_classes=4),
        FederatedClient(3, X[120:160], y[120:160], local_epochs=1, attack=None, num_classes=4),
    ]
    defense = create_defense("cr_sac")
    server = FederatedServer(
        input_dim=12,
        num_classes=4,
        aggregator=defense,
        X_root=X[160:180],
        y_root=y[160:180],
    )
    sim = FederatedSimulator(
        server=server,
        clients=clients,
        X_test=X[180:],
        y_test=y[180:],
    )
    history = sim.run(num_rounds=2, verbose=False)

    assert len(history) == 2
    assert spy.seen_rounds == [1, 1, 1, 2, 2, 2]
    assert len(spy.cohort_calls) == 2
    assert spy.cohort_calls[0] == {"round_idx": 1, "mal_ids": [0, 1], "ben_ids": [2, 3]}
    assert spy.cohort_calls[1] == {"round_idx": 2, "mal_ids": [0, 1], "ben_ids": [2, 3]}
    assert "malicious_detection" in history[0]
    assert any(k in history[0]["malicious_detection"] for k in ("precision", "detection_precision"))


def test_6g_end_to_end_wiring_with_residual_and_cr_sac():
    df, labels, meta = generate_6g_iot_netflow(n_samples=700, n_features=48, random_state=42)
    X = df.to_numpy(dtype=np.float32)

    X_clients, y_clients, X_root, y_root = LeakageFreePreprocessor.extract_disjoint_root_set(
        X, labels, root_size=80, random_state=42
    )
    preproc = LeakageFreePreprocessor(random_state=42)
    X_train_raw, y_train = X_clients[:480], y_clients[:480]
    X_test_raw, y_test = X_clients[480:], y_clients[480:]
    X_train = preproc.fit_transform(X_train_raw)
    X_test = preproc.transform(X_test_raw)
    X_root_scaled = preproc.transform(X_root)

    partitioner = DirichletPartitioner(num_clients=6, alpha=0.5, random_state=42)
    splits, part_meta = partitioner.partition(y_train, atypical_class_ids=meta["rare_classes"])

    alie_attack = create_attack("alie", z_max=1.5, random_state=42)
    clients = [
        FederatedClient(
            client_id=cid,
            X_train=X_train[splits[cid]],
            y_train=y_train[splits[cid]],
            batch_size=32,
            local_epochs=1,
            learning_rate=0.005,
            attack=alie_attack if cid in (0, 1) else None,
            model_type="residual_mlp",
            num_classes=14,
        )
        for cid in range(6)
    ]

    defense = create_defense("cr_sac", client_clip_norm=10.0)
    server = FederatedServer(
        input_dim=48,
        num_classes=14,
        aggregator=defense,
        X_root=X_root_scaled,
        y_root=y_root,
        model_type="residual_mlp",
    )

    sim = FederatedSimulator(
        server=server,
        clients=clients,
        X_test=X_test,
        y_test=y_test,
        atypical_client_ids=part_meta["atypical_clients"],
        rare_class_ids=meta["rare_classes"],
        enable_6g_profiling=True,
        edge_profile_config={"slice_type": "URLLC", "snr_db": 20.0, "ris_elements": 64},
        enable_privacy_probe=True,
        privacy_probe_config={"sample_count": 16},
        include_extended_metrics=True,
    )
    history = sim.run(num_rounds=2, verbose=False)

    assert len(history) == 2
    rec = history[-1]
    assert np.isfinite(rec["macro_f1"])
    assert "malicious_detection" in rec
    assert any(k in rec["malicious_detection"] for k in ("recall", "tpr", "detection_recall"))
    assert "edge_6g_metrics" in rec
    assert rec["edge_6g_metrics"]["slice_type"] == "URLLC"
    assert rec["edge_6g_metrics"]["round_compute_energy_mj"] == pytest.approx(
        rec["edge_6g_metrics"]["round_flops_per_client"] * 5e-9
    )
    assert "privacy_leakage" in rec
    assert "calibration" in rec
    assert "extended_metrics" in rec


def test_all_6g_attack_factories_instantiate():
    for atk_name in (
        "alie",
        "ipm",
        "min_max",
        "min_sum",
        "dba",
        "sybil",
        "free_rider",
        "slow_drift",
        "ddos",
        "mqtt",
        "6g_slice_flooding",
    ):
        atk = create_attack(atk_name, trigger_features=[0, 1], target_class=0, random_state=42)
        assert isinstance(atk, BaseAttack)


def test_non_oracle_simulator_default_and_genuine_topk_compression():
    from fl_ids.defense.compression import SketchCompressor

    df, labels, meta = generate_6g_iot_netflow(n_samples=400, n_features=48, random_state=42)
    X = df.to_numpy(dtype=np.float32)
    X_clients, y_clients, X_root, y_root = LeakageFreePreprocessor.extract_disjoint_root_set(
        X, labels, root_size=60, random_state=42
    )
    preproc = LeakageFreePreprocessor(random_state=42)
    X_train = preproc.fit_transform(X_clients[:240])
    y_train = y_clients[:240]
    X_test = preproc.transform(X_clients[240:])
    y_test = y_clients[240:]
    X_root_scaled = preproc.transform(X_root)

    partitioner = DirichletPartitioner(num_clients=4, alpha=0.5, random_state=42)
    splits, p_meta = partitioner.partition(y_train, atypical_class_ids=meta["rare_classes"])

    comp = SketchCompressor(method="topk", compression_ratio=0.05)
    clients = [
        FederatedClient(
            client_id=cid,
            X_train=X_train[splits[cid]],
            y_train=y_train[splits[cid]],
            batch_size=32,
            local_epochs=1,
            compressor=comp,
            model_type="residual_mlp",
            num_classes=14,
        )
        for cid in range(4)
    ]
    facs = create_defense("facs_fl")
    server = FederatedServer(
        input_dim=48,
        num_classes=14,
        aggregator=facs,
        X_root=X_root_scaled,
        y_root=y_root,
        model_type="residual_mlp",
    )
    # Check genuine topk sparsification on client update
    w_c0, tel_c0 = clients[0].train(server.global_weights, round_idx=1)
    assert tel_c0["compression"]["method"] == "topk"
    flat_delta = np.concatenate([
        (w_c0[k] - server.global_weights[k]).reshape(-1)
        for k in server.global_weights
        if np.issubdtype(server.global_weights[k].dtype, np.floating)
    ])
    nonzero_frac = float(np.count_nonzero(flat_delta) / max(len(flat_delta), 1))
    assert nonzero_frac <= 0.06

    sim = FederatedSimulator(
        server=server,
        clients=clients,
        X_test=X_test,
        y_test=y_test,
        atypical_client_ids=p_meta["atypical_clients"] or [3],
        rare_class_ids=meta["rare_classes"],
    )
    assert sim.pass_atypical_oracle_to_server is False
    history = sim.run(num_rounds=2, verbose=False)
    assert len(history) == 2
    assert np.isfinite(history[-1]["macro_f1"])
    assert "facs_fl" in history[-1]["defense_telemetry"]


def test_yaml_config_loading_and_6g_builder():
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "default_experiment.yaml"
    cfg = load_experiment_config(cfg_path)
    assert "sixg_classes" in cfg["dataset"]
    assert len(cfg["dataset"]["sixg_classes"]) == 14
    assert "edge_6g" in cfg
    assert "privacy_probe" in cfg

    # Override to exercise full 6G pipeline via config builder
    cfg["dataset"]["name"] = "synthetic_6g"
    cfg["dataset"]["samples"] = 500
    cfg["dataset"]["features"] = 48
    cfg["dataset"]["root_size"] = 60
    cfg["model"]["type"] = "residual_mlp"
    cfg["federation"]["num_clients"] = 5
    cfg["federation"]["num_malicious"] = 1
    cfg["federation"]["num_rounds"] = 2
    cfg["threat_model"]["attack_type"] = "sybil"
    cfg["defense"]["name"] = "cr_sac"
    cfg["edge_6g"]["enabled"] = True
    cfg["privacy_probe"]["enabled"] = True

    sim, ctx = build_simulator_from_config(cfg)
    history = sim.run(num_rounds=ctx["num_rounds"], verbose=False)
    assert len(history) == 2
    assert np.isfinite(history[-1]["macro_f1"])
    assert "edge_6g_metrics" in history[-1]
    assert "privacy_leakage" in history[-1]
