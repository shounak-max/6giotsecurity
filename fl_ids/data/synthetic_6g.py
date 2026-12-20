"""
6G IoT Multi-Class Network Intrusion Detection Synthetic Dataset Generator.

Models heterogeneous 6G edge traffic across URLLC, eMBB, and mMTC network slices
with 14 classes (Benign + 13 cyber/IoT/6G-PHY attack categories):
- 0: Benign
- 1: DDoS
- 2: DoS
- 3: Scanning
- 4: Injection
- 5: XSS
- 6: Password
- 7: MQTT_Flood
- 8: MQTT_Malformed
- 9: Backdoor (rare)
- 10: MitM (rare)
- 11: Ransomware (rare)
- 12: 6G_Slice_Flooding (rare)
- 13: RF_RIS_Jamming (rare)
"""

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd


CLASS_NAMES_6G: Dict[int, str] = {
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

RARE_CLASSES_6G: List[int] = [9, 10, 11, 12, 13]

SLICE_PROFILES_6G: Dict[str, Dict[str, Any]] = {
    "URLLC": {
        "slice_id": 0,
        "latency_budget_ms": 1.0,
        "reliability_target": 0.99999,
        "bandwidth_mbps": 50.0,
        "snr_db_mean": 22.0,
        "snr_db_std": 3.0,
        "ris_elements": 64,
        "prb_utilization_mean": 0.35,
    },
    "eMBB": {
        "slice_id": 1,
        "latency_budget_ms": 20.0,
        "reliability_target": 0.999,
        "bandwidth_mbps": 1000.0,
        "snr_db_mean": 18.0,
        "snr_db_std": 4.5,
        "ris_elements": 128,
        "prb_utilization_mean": 0.65,
    },
    "mMTC": {
        "slice_id": 2,
        "latency_budget_ms": 100.0,
        "reliability_target": 0.99,
        "bandwidth_mbps": 10.0,
        "snr_db_mean": 12.0,
        "snr_db_std": 5.0,
        "ris_elements": 32,
        "prb_utilization_mean": 0.45,
    },
}

_CANONICAL_FEATURE_NAMES: List[str] = [
    # NetFlow L3/L4 transport features (0..23)
    "in_bytes",
    "out_bytes",
    "in_pkts",
    "out_pkts",
    "flow_duration_ms",
    "iat_mean_ms",
    "iat_std_ms",
    "pkt_size_mean",
    "pkt_size_std",
    "tcp_syn_ratio",
    "tcp_ack_ratio",
    "tcp_rst_ratio",
    "retrans_ratio",
    "src_to_dst_byte_ratio",
    "flow_bytes_per_sec",
    "flow_pkts_per_sec",
    "ttl_mean",
    "payload_entropy",
    "active_time_ms",
    "idle_time_ms",
    "port_dispersion",
    "conn_attempt_rate",
    "dup_ack_count",
    "window_scale_ratio",
    # IoT / MQTT / Application L7 features (24..35)
    "mqtt_pub_rate",
    "mqtt_sub_rate",
    "mqtt_connect_fail_ratio",
    "mqtt_topic_depth",
    "mqtt_malformed_flag_rate",
    "mqtt_qos_level_mean",
    "http_uri_entropy",
    "http_special_char_ratio",
    "sql_token_score",
    "auth_retry_count",
    "session_token_entropy",
    "file_write_entropy",
    # 6G Edge / Slice / PHY-RIS telemetry (36..47)
    "slice_id_code",
    "slice_prb_utilization",
    "slice_queue_delay_ms",
    "slice_drop_ratio",
    "phy_snr_db",
    "phy_sinr_db",
    "ris_phase_coherence",
    "ris_reflection_gain_db",
    "beamforming_pointing_err_deg",
    "sub_thz_path_loss_db",
    "harq_retrans_ratio",
    "energy_per_bit_uj",
]

_CLASS_PRIOR_PROBS = np.array(
    [
        0.460,  # 0: Benign
        0.120,  # 1: DDoS
        0.090,  # 2: DoS
        0.080,  # 3: Scanning
        0.060,  # 4: Injection
        0.050,  # 5: XSS
        0.040,  # 6: Password
        0.040,  # 7: MQTT_Flood
        0.022,  # 8: MQTT_Malformed
        0.008,  # 9: Backdoor (rare)
        0.007,  # 10: MitM (rare)
        0.006,  # 11: Ransomware (rare)
        0.009,  # 12: 6G_Slice_Flooding (rare)
        0.008,  # 13: RF_RIS_Jamming (rare)
    ],
    dtype=np.float64,
)


def _assign_slices(labels: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Assigns 6G slice IDs (0=URLLC, 1=eMBB, 2=mMTC) with class-realistic affinities."""
    n = len(labels)
    slice_ids = rng.choice(3, size=n, p=[0.25, 0.40, 0.35])
    # IoT/MQTT flows skew toward mMTC
    iot_mask = np.isin(labels, [7, 8])
    if np.any(iot_mask):
        slice_ids[iot_mask] = rng.choice(3, size=int(np.sum(iot_mask)), p=[0.15, 0.15, 0.70])
    # Volumetric / 6G slice attacks skew toward eMBB/URLLC
    slice_atk_mask = np.isin(labels, [1, 12])
    if np.any(slice_atk_mask):
        slice_ids[slice_atk_mask] = rng.choice(3, size=int(np.sum(slice_atk_mask)), p=[0.45, 0.45, 0.10])
    # RF/RIS jamming hits URLLC and eMBB links heavily
    phy_mask = labels == 13
    if np.any(phy_mask):
        slice_ids[phy_mask] = rng.choice(3, size=int(np.sum(phy_mask)), p=[0.50, 0.35, 0.15])
    return slice_ids


def _build_feature_names(n_features: int) -> List[str]:
    if n_features <= len(_CANONICAL_FEATURE_NAMES):
        return list(_CANONICAL_FEATURE_NAMES[:n_features])
    extra = [f"ext_6g_feat_{i:02d}" for i in range(len(_CANONICAL_FEATURE_NAMES), n_features)]
    return list(_CANONICAL_FEATURE_NAMES) + extra


def generate_6g_iot_netflow(
    n_samples: int = 6000,
    n_features: int = 48,
    inject_placeholders: bool = False,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
    """
    Generates a synthetic 14-class 6G IoT NetFlow + PHY/RIS telemetry dataset.

    Args:
        n_samples: Number of flow records to generate (> 0).
        n_features: Number of feature columns (> 0, default 48).
        inject_placeholders: If True, injects Inf/-Inf/NaN values for preprocessor checks.
        random_state: Seed for deterministic generation.

    Returns:
        df_features: DataFrame of shape (n_samples, n_features) with float32 columns.
        labels: 1D int64 array of class labels in 0..13.
        metadata: Dict containing class_names, rare_classes, slice_profiles, n_samples, n_features.
    """
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    if n_features <= 0:
        raise ValueError(f"n_features must be positive, got {n_features}")

    rng = np.random.RandomState(random_state)
    probs = _CLASS_PRIOR_PROBS / _CLASS_PRIOR_PROBS.sum()
    labels = rng.choice(14, size=n_samples, p=probs).astype(np.int64)

    # Guarantee minimum sample representation across all 14 classes when dataset size permits
    if n_samples >= 50:
        min_per_class = min(5, max(1, n_samples // 40))
        for cls_id in range(14):
            current = int(np.sum(labels == cls_id))
            if current < min_per_class:
                needed = min_per_class - current
                benign_idx = np.where(labels == 0)[0]
                if len(benign_idx) > needed + 5:
                    chosen = rng.choice(benign_idx, size=needed, replace=False)
                    labels[chosen] = cls_id

    slice_ids = _assign_slices(labels, rng)
    base_cols = max(48, n_features)
    X = np.zeros((n_samples, base_cols), dtype=np.float32)

    # Latent traffic intensity & channel quality factors induce realistic non-linear correlations
    latent_load = rng.normal(loc=0.0, scale=1.0, size=n_samples)
    latent_channel = rng.normal(loc=0.0, scale=1.0, size=n_samples)

    # 1. Base NetFlow transport features (0..23)
    X[:, 0] = rng.lognormal(mean=5.0 + 0.3 * latent_load, sigma=1.1)  # in_bytes
    X[:, 1] = rng.lognormal(mean=4.6 + 0.25 * latent_load, sigma=1.1)  # out_bytes
    X[:, 2] = rng.poisson(lam=np.clip(10.0 + 3.0 * latent_load, 1.0, 50.0))  # in_pkts
    X[:, 3] = rng.poisson(lam=np.clip(8.0 + 2.5 * latent_load, 1.0, 50.0))  # out_pkts
    X[:, 4] = rng.exponential(scale=120.0, size=n_samples)  # flow_duration_ms
    X[:, 5] = rng.exponential(scale=12.0, size=n_samples)  # iat_mean_ms
    X[:, 6] = X[:, 5] * rng.uniform(0.2, 1.1, size=n_samples)  # iat_std_ms
    X[:, 7] = np.clip(X[:, 0] / np.maximum(X[:, 2], 1.0), 40.0, 1500.0)  # pkt_size_mean
    X[:, 8] = X[:, 7] * rng.uniform(0.05, 0.45, size=n_samples)  # pkt_size_std
    X[:, 9] = rng.beta(1.5, 8.0, size=n_samples)  # tcp_syn_ratio
    X[:, 10] = rng.beta(5.0, 2.0, size=n_samples)  # tcp_ack_ratio
    X[:, 11] = rng.beta(1.0, 15.0, size=n_samples)  # tcp_rst_ratio
    X[:, 12] = rng.beta(1.2, 18.0, size=n_samples)  # retrans_ratio
    X[:, 13] = (X[:, 0] + 1.0) / (X[:, 1] + 1.0)  # src_to_dst_byte_ratio
    X[:, 14] = (X[:, 0] + X[:, 1]) / np.maximum(X[:, 4] / 1000.0, 1e-3)  # flow_bytes_per_sec
    X[:, 15] = (X[:, 2] + X[:, 3]) / np.maximum(X[:, 4] / 1000.0, 1e-3)  # flow_pkts_per_sec
    X[:, 16] = rng.normal(loc=62.0, scale=6.0, size=n_samples)  # ttl_mean
    X[:, 17] = np.clip(rng.normal(loc=4.5, scale=0.8, size=n_samples), 0.1, 8.0)  # payload_entropy
    X[:, 18] = X[:, 4] * rng.uniform(0.4, 0.95, size=n_samples)  # active_time_ms
    X[:, 19] = np.maximum(0.0, X[:, 4] - X[:, 18])  # idle_time_ms
    X[:, 20] = rng.exponential(scale=1.5, size=n_samples)  # port_dispersion
    X[:, 21] = rng.lognormal(mean=1.2 + 0.3 * latent_load, sigma=0.7)  # conn_attempt_rate
    X[:, 22] = rng.poisson(lam=0.8, size=n_samples)  # dup_ack_count
    X[:, 23] = rng.normal(loc=1.0, scale=0.25, size=n_samples)  # window_scale_ratio

    # 2. IoT / MQTT / L7 features (24..35)
    X[:, 24] = rng.exponential(scale=3.0, size=n_samples)  # mqtt_pub_rate
    X[:, 25] = rng.exponential(scale=1.5, size=n_samples)  # mqtt_sub_rate
    X[:, 26] = rng.beta(1.0, 20.0, size=n_samples)  # mqtt_connect_fail_ratio
    X[:, 27] = rng.poisson(lam=2.5, size=n_samples)  # mqtt_topic_depth
    X[:, 28] = rng.beta(0.8, 30.0, size=n_samples)  # mqtt_malformed_flag_rate
    X[:, 29] = rng.uniform(0.0, 2.0, size=n_samples)  # mqtt_qos_level_mean
    X[:, 30] = np.clip(rng.normal(loc=3.4, scale=0.6, size=n_samples), 0.5, 7.5)  # http_uri_entropy
    X[:, 31] = rng.beta(1.5, 14.0, size=n_samples)  # http_special_char_ratio
    X[:, 32] = rng.beta(1.0, 18.0, size=n_samples)  # sql_token_score
    X[:, 33] = rng.poisson(lam=0.6, size=n_samples)  # auth_retry_count
    X[:, 34] = np.clip(rng.normal(loc=5.2, scale=0.7, size=n_samples), 0.5, 8.0)  # session_token_entropy
    X[:, 35] = np.clip(rng.normal(loc=4.2, scale=0.9, size=n_samples), 0.5, 8.0)  # file_write_entropy

    # 3. 6G Slice & PHY/RIS telemetry (36..47)
    slice_names_ordered = ["URLLC", "eMBB", "mMTC"]
    X[:, 36] = slice_ids.astype(np.float32)
    for sid, sname in enumerate(slice_names_ordered):
        smask = slice_ids == sid
        if not np.any(smask):
            continue
        prof = SLICE_PROFILES_6G[sname]
        cnt = int(np.sum(smask))
        X[smask, 37] = np.clip(
            rng.normal(prof["prb_utilization_mean"], 0.12, size=cnt) + 0.04 * latent_load[smask],
            0.01,
            1.0,
        )
        X[smask, 38] = rng.exponential(scale=prof["latency_budget_ms"] * 0.4, size=cnt)
        X[smask, 39] = rng.beta(1.0, 40.0, size=cnt)
        X[smask, 40] = rng.normal(prof["snr_db_mean"], prof["snr_db_std"], size=cnt) + 1.5 * latent_channel[smask]
        X[smask, 41] = X[smask, 40] - np.abs(rng.normal(2.5, 1.0, size=cnt))
        X[smask, 42] = np.clip(rng.beta(8.0, 2.0, size=cnt) + 0.05 * latent_channel[smask], 0.0, 1.0)
        X[smask, 43] = np.log2(prof["ris_elements"]) * rng.normal(1.2, 0.15, size=cnt)
        X[smask, 44] = np.abs(rng.normal(2.0, 1.2, size=cnt))
        X[smask, 45] = rng.normal(85.0, 8.0, size=cnt) - 1.2 * latent_channel[smask]
        X[smask, 46] = rng.beta(1.2, 22.0, size=cnt)
        X[smask, 47] = rng.lognormal(mean=-0.5, sigma=0.45, size=cnt)

    # Extra features if n_features > 48
    for j in range(48, base_cols):
        X[:, j] = (
            0.4 * rng.normal(0.0, 1.0, size=n_samples)
            + 0.3 * latent_load
            + 0.3 * latent_channel
        )

    # 4. Inject class-specific multi-feature signatures with realistic overlapping variance
    # (prevents trivial univariate linear/GaussianNB separability while preserving joint learnability)
    def _perturb(mask: np.ndarray, col: int, shift: float = 0.0, scale: float = 1.0) -> None:
        cnt = int(np.sum(mask))
        if cnt == 0:
            return
        noise = rng.normal(loc=1.0, scale=0.45, size=cnt)
        eff_scale = 1.0 + 0.65 * (scale - 1.0)
        X[mask, col] = X[mask, col] * eff_scale + (0.65 * shift) * noise

    # 1: DDoS - volumetric flood across packets, bytes, SYN ratio, and PRB load
    m = labels == 1
    _perturb(m, 0, shift=1200.0, scale=4.5)
    _perturb(m, 2, shift=85.0, scale=3.5)
    _perturb(m, 9, shift=0.42, scale=1.2)
    _perturb(m, 15, shift=250.0, scale=2.5)
    _perturb(m, 37, shift=0.30, scale=1.1)

    # 2: DoS - sustained single-source saturation & long duration
    m = labels == 2
    _perturb(m, 4, shift=450.0, scale=2.2)
    _perturb(m, 12, shift=0.25, scale=1.8)
    _perturb(m, 18, shift=320.0, scale=2.0)
    _perturb(m, 38, shift=18.0, scale=1.8)

    # 3: Scanning - high port dispersion & connection attempts, small payloads
    m = labels == 3
    _perturb(m, 20, shift=9.5, scale=2.5)
    _perturb(m, 21, shift=18.0, scale=2.8)
    _perturb(m, 11, shift=0.35, scale=1.5)
    if np.any(m):
        X[m, 0] = np.clip(X[m, 0] * 0.25, 20.0, None)

    # 4: Injection - elevated SQL token score, special chars, and HTTP URI entropy
    m = labels == 4
    _perturb(m, 32, shift=0.52, scale=1.6)
    _perturb(m, 31, shift=0.34, scale=1.5)
    _perturb(m, 30, shift=1.8, scale=1.15)
    _perturb(m, 17, shift=1.2, scale=1.1)

    # 5: XSS - high HTTP special char ratio, URI entropy, moderate payload
    m = labels == 5
    _perturb(m, 31, shift=0.45, scale=1.8)
    _perturb(m, 30, shift=2.2, scale=1.2)
    _perturb(m, 34, shift=-1.2, scale=0.85)

    # 6: Password - auth retry bursts & failed connects
    m = labels == 6
    _perturb(m, 33, shift=14.0, scale=3.0)
    _perturb(m, 26, shift=0.38, scale=2.0)
    _perturb(m, 21, shift=6.0, scale=1.5)

    # 7: MQTT_Flood - rapid MQTT publish/subscribe rate on IoT slices
    m = labels == 7
    _perturb(m, 24, shift=32.0, scale=3.2)
    _perturb(m, 25, shift=12.0, scale=2.4)
    _perturb(m, 29, shift=0.5, scale=1.1)
    _perturb(m, 47, shift=1.2, scale=1.5)

    # 8: MQTT_Malformed - malformed packet flags, connect failures, topic anomalies
    m = labels == 8
    _perturb(m, 28, shift=0.58, scale=2.0)
    _perturb(m, 26, shift=0.30, scale=1.8)
    _perturb(m, 27, shift=5.5, scale=1.8)
    _perturb(m, 12, shift=0.18, scale=1.4)

    # 9: Backdoor (rare) - low-rate persistent beaconing, periodic IAT, stealthy payload
    m = labels == 9
    _perturb(m, 5, shift=28.0, scale=1.4)
    _perturb(m, 6, shift=-3.0, scale=0.35)
    _perturb(m, 17, shift=1.9, scale=1.2)
    _perturb(m, 34, shift=1.5, scale=1.15)

    # 10: MitM (rare) - dup ACKs, TTL shifts, slightly elevated RTT/queue delay
    m = labels == 10
    _perturb(m, 22, shift=5.5, scale=2.4)
    _perturb(m, 16, shift=-14.0, scale=0.85)
    _perturb(m, 23, shift=0.8, scale=1.4)
    _perturb(m, 38, shift=8.0, scale=1.4)

    # 11: Ransomware (rare) - high file-write & payload entropy, outbound spikes
    m = labels == 11
    _perturb(m, 35, shift=2.6, scale=1.45)
    _perturb(m, 17, shift=2.4, scale=1.3)
    _perturb(m, 1, shift=1800.0, scale=3.2)
    _perturb(m, 47, shift=1.8, scale=1.8)

    # 12: 6G_Slice_Flooding (rare) - PRB exhaustion, queue delay spike, slice drop & energy surge
    m = labels == 12
    _perturb(m, 37, shift=0.52, scale=1.4)
    _perturb(m, 38, shift=42.0, scale=3.0)
    _perturb(m, 39, shift=0.44, scale=2.6)
    _perturb(m, 47, shift=2.2, scale=2.0)
    if np.any(m):
        X[m, 37] = np.clip(X[m, 37], 0.0, 1.0)
        X[m, 39] = np.clip(X[m, 39], 0.0, 1.0)

    # 13: RF_RIS_Jamming (rare) - SNR/SINR collapse, RIS decoherence, beam pointing error, HARQ surge
    m = labels == 13
    _perturb(m, 40, shift=-14.0, scale=0.6)
    _perturb(m, 41, shift=-16.0, scale=0.55)
    _perturb(m, 42, shift=-0.48, scale=0.45)
    _perturb(m, 43, shift=-5.0, scale=0.5)
    _perturb(m, 44, shift=11.5, scale=2.8)
    _perturb(m, 45, shift=22.0, scale=1.2)
    _perturb(m, 46, shift=0.45, scale=2.5)
    if np.any(m):
        X[m, 42] = np.clip(X[m, 42], 0.0, 1.0)
        X[m, 46] = np.clip(X[m, 46], 0.0, 1.0)

    # Slice to requested n_features
    X_out = X[:, :n_features].astype(np.float32)
    feature_cols = _build_feature_names(n_features)
    df = pd.DataFrame(X_out, columns=feature_cols)

    if inject_placeholders:
        n_bad = min(n_samples, max(3, n_samples // 100))
        bad_idx = rng.choice(n_samples, size=n_bad, replace=False)
        df.iloc[bad_idx[0], 0 % n_features] = np.inf
        df.iloc[bad_idx[1 % n_bad], 1 % n_features] = -np.inf
        df.iloc[bad_idx[2 % n_bad], 2 % n_features] = np.nan

    classes, counts = np.unique(labels, return_counts=True)
    slice_counts = {
        sname: int(np.sum(slice_ids == SLICE_PROFILES_6G[sname]["slice_id"]))
        for sname in slice_names_ordered
    }
    slice_profiles_meta = {
        sname: {**SLICE_PROFILES_6G[sname], "sample_count": slice_counts[sname]}
        for sname in slice_names_ordered
    }

    metadata: Dict[str, Any] = {
        "dataset_name": "6G-IoT-NetFlow",
        "n_samples": int(n_samples),
        "n_features": int(n_features),
        "num_classes": int(len(classes)),
        "feature_names": feature_cols,
        "class_names": dict(CLASS_NAMES_6G),
        "class_counts": {CLASS_NAMES_6G[int(c)]: int(cnt) for c, cnt in zip(classes, counts)},
        "rare_classes": list(RARE_CLASSES_6G),
        "rare_class_names": [CLASS_NAMES_6G[c] for c in RARE_CLASSES_6G],
        "slice_profiles": slice_profiles_meta,
    }

    return df, labels, metadata
