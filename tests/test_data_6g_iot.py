"""
Unit tests for the 14-class 6G IoT synthetic NetFlow + PHY/RIS dataset generator
and backward compatibility of the legacy 10-class synthetic generator.
"""

import numpy as np
import pandas as pd
import pytest

from fl_ids.data import (
    CLASS_NAMES_6G,
    RARE_CLASSES_6G,
    SLICE_PROFILES_6G,
    DirichletPartitioner,
    LeakageFreePreprocessor,
    NaiveBayesCanary,
    generate_6g_iot_netflow,
    generate_synthetic_netflow,
)
from fl_ids.data.synthetic import (
    CLASS_NAMES as LEGACY_CLASS_NAMES,
    RARE_CLASSES as LEGACY_RARE_CLASSES,
    generate_6g_iot_netflow as synthetic_reexported_6g,
)


EXPECTED_6G_CLASSES = {
    0: "Benign",
    1: "DDoS",
    2: "DoS",
    3: "Scanning",
    4: "Injection",
    5: "XSS",
    6: "Password",
    7: "MQTT_Flood",
    8: "MQTT_Malformed",
    9: "Backdoor",
    10: "MitM",
    11: "Ransomware",
    12: "6G_Slice_Flooding",
    13: "RF_RIS_Jamming",
}


def test_6g_iot_schema_and_metadata():
    df, labels, meta = generate_6g_iot_netflow(n_samples=3000, n_features=48, random_state=42)

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (3000, 48)
    assert labels.shape == (3000,)
    assert labels.dtype == np.int64
    assert set(np.unique(labels)) == set(range(14))

    # Required metadata keys from shared contract
    for key in ["class_names", "rare_classes", "slice_profiles", "n_samples", "n_features"]:
        assert key in meta

    assert meta["n_samples"] == 3000
    assert meta["n_features"] == 48
    assert meta["class_names"] == EXPECTED_6G_CLASSES
    assert meta["class_names"] == CLASS_NAMES_6G
    assert set(meta["rare_classes"]) == set(RARE_CLASSES_6G)
    assert set(["URLLC", "eMBB", "mMTC"]).issubset(meta["slice_profiles"].keys())
    assert not df.isna().any().any()


def test_6g_iot_determinism_and_feature_dimension_flexibility():
    df1, y1, _ = generate_6g_iot_netflow(n_samples=600, n_features=48, random_state=123)
    df2, y2, _ = generate_6g_iot_netflow(n_samples=600, n_features=48, random_state=123)
    assert np.array_equal(y1, y2)
    assert np.allclose(df1.to_numpy(), df2.to_numpy())

    # Truncated and extended feature counts
    df_small, y_small, meta_small = generate_6g_iot_netflow(n_samples=400, n_features=20, random_state=7)
    assert df_small.shape == (400, 20)
    assert meta_small["n_features"] == 20
    assert len(y_small) == 400

    df_large, y_large, meta_large = generate_6g_iot_netflow(n_samples=400, n_features=60, random_state=7)
    assert df_large.shape == (400, 60)
    assert meta_large["n_features"] == 60
    assert len(y_large) == 400


def test_6g_iot_placeholders_and_leakage_canary():
    df_bad, labels_bad, _ = generate_6g_iot_netflow(
        n_samples=500, n_features=48, inject_placeholders=True, random_state=42
    )
    assert np.isinf(df_bad.to_numpy()).any() or df_bad.isna().any().any()

    cleaned = LeakageFreePreprocessor.canonicalize_placeholders(df_bad)
    assert not np.isinf(cleaned.to_numpy()).any()
    assert not cleaned.isna().any().any()

    # Leakage-free pipeline + NaiveBayesCanary integrity check
    df, labels, meta = generate_6g_iot_netflow(n_samples=3000, n_features=48, random_state=42)
    X = df.to_numpy(dtype=np.float32)
    X_clients, y_clients, X_root, y_root = LeakageFreePreprocessor.extract_disjoint_root_set(
        X, labels, root_size=140, random_state=42
    )
    preproc = LeakageFreePreprocessor(random_state=42)
    X_clients_scaled = preproc.fit_transform(X_clients)
    _ = preproc.transform(X_root)

    split = int(0.8 * len(X_clients_scaled))
    canary = NaiveBayesCanary(leakage_threshold_balanced_acc=0.98, leakage_threshold_f1=0.98)
    audit = canary.audit(
        X_clients_scaled[:split],
        y_clients[:split],
        X_clients_scaled[split:],
        y_clients[split:],
    )
    assert audit["is_leakage_suspected"] is False, audit["message"]


def test_6g_iot_dirichlet_partition_and_legacy_10class_untouched():
    df_6g, y_6g, meta_6g = generate_6g_iot_netflow(n_samples=2000, n_features=48, random_state=42)
    part = DirichletPartitioner(num_clients=10, alpha=0.3, random_state=42)
    client_dict, p_meta = part.partition(y_6g, atypical_class_ids=meta_6g["rare_classes"])
    assert len(client_dict) == 10
    assert p_meta["total_samples_allocated"] == 2000

    # Legacy 10-class caller remains untouched
    df_10, y_10, meta_10 = generate_synthetic_netflow(n_samples=1000, n_features=40, random_state=42)
    assert df_10.shape == (1000, 40)
    assert len(LEGACY_CLASS_NAMES) == 10
    assert LEGACY_RARE_CLASSES == [7, 8, 9]
    assert set(np.unique(y_10)) == set(range(10))
    assert "rare_classes" in meta_10
    assert synthetic_reexported_6g is generate_6g_iot_netflow


def test_6g_iot_invalid_args_raise():
    with pytest.raises(ValueError):
        generate_6g_iot_netflow(n_samples=0, n_features=48)
    with pytest.raises(ValueError):
        generate_6g_iot_netflow(n_samples=100, n_features=0)
