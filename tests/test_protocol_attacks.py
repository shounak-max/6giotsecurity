"""Unit tests for DDoS, plaintext MQTT, and encrypted SMQTT protocol attacks."""

import numpy as np
import pytest

from fl_ids.attacks import (
    DDoSProtocolAttack,
    MQTTProtocolAttack,
    SMQTTProtocolAttack,
)
from fl_ids.attacks.protocols import (
    DDOS_FEATURE_NAMES,
    MQTT_FLOOD_FEATURE_NAMES,
    MQTT_MALFORMED_FEATURE_NAMES,
    SMQTT_FEATURE_NAMES,
)

# Canonical 41-column NF-ToN-IoT-V2 feature order.
NF_TON_IOT_V2_FEATURES = [
    "L4_SRC_PORT", "L4_DST_PORT", "PROTOCOL", "L7_PROTO", "IN_BYTES", "IN_PKTS",
    "OUT_BYTES", "OUT_PKTS", "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
    "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT", "MIN_TTL", "MAX_TTL",
    "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
    "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES", "RETRANSMITTED_IN_BYTES",
    "RETRANSMITTED_IN_PKTS", "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS",
    "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT", "NUM_PKTS_UP_TO_128_BYTES",
    "NUM_PKTS_128_TO_256_BYTES", "NUM_PKTS_256_TO_512_BYTES", "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT", "ICMP_TYPE",
    "ICMP_IPV4_TYPE", "DNS_QUERY_ID", "DNS_QUERY_TYPE", "DNS_TTL_ANSWER",
    "FTP_COMMAND_RET_CODE",
]


def _make_dummy_weights():
    global_w = {
        "layer.weight": np.full((4, 3), 2.0, dtype=np.float32),
        "layer.bias": np.zeros(4, dtype=np.float32),
        "num_batches_tracked": np.array(7, dtype=np.int64),
    }
    local_w = {
        "layer.weight": np.full((4, 3), 4.0, dtype=np.float32),
        "layer.bias": np.ones(4, dtype=np.float32),
        "num_batches_tracked": np.array(9, dtype=np.int64),
    }
    return local_w, global_w


class TestDDoSProtocolAttack:
    def test_feature_name_resolution_and_fallback(self):
        atk = DDoSProtocolAttack(feature_names=NF_TON_IOT_V2_FEATURES)
        expected = [NF_TON_IOT_V2_FEATURES.index(c) for c in DDOS_FEATURE_NAMES]
        assert atk.trigger_features == expected

        atk_fb = DDoSProtocolAttack(feature_names=None)
        assert atk_fb.trigger_features == [4, 5, 20, 26, 8, 23]

    def test_apply_trigger_and_poison_data_prioritizes_source_class(self):
        X = np.zeros((20, 41), dtype=np.float32)
        y = np.array([0] * 5 + [2] * 6 + [3] * 9, dtype=np.int64)
        atk = DDoSProtocolAttack(
            feature_names=NF_TON_IOT_V2_FEATURES,
            trigger_magnitude=4.0,
            target_class=0,
            source_class=2,
            poison_rate=0.25,  # 5 samples -> all must come from class 2
            seed=7,
        )
        X_trig = atk.apply_trigger(X)
        assert np.allclose(X_trig[:, atk.trigger_features], 4.0)
        other_cols = [i for i in range(41) if i not in atk.trigger_features]
        assert np.allclose(X_trig[:, other_cols], 0.0)

        X_p, y_p = atk.poison_data(X, y, client_id=0)
        changed = np.where(y_p != y)[0]
        assert len(changed) == 5
        assert np.all(y[changed] == 2)
        assert np.all(y_p[changed] == 0)
        assert np.allclose(X_p[changed][:, atk.trigger_features], 4.0)

    def test_poison_update_boosts_and_preserves_non_float(self):
        local_w, global_w = _make_dummy_weights()
        atk = DDoSProtocolAttack(boost_factor=2.5, traffic_volume_multiplier=12.0)
        out = atk.poison_update(local_w, global_w, client_id=0)
        assert np.allclose(out["layer.weight"], 2.0 + 2.5 * (4.0 - 2.0))
        assert np.allclose(out["layer.bias"], 0.0 + 2.5 * 1.0)
        assert out["num_batches_tracked"].dtype == np.int64
        assert int(out["num_batches_tracked"]) == 9

        meta = atk.protocol_overhead_metadata()
        assert meta["encrypted"] == 0.0
        assert meta["protocol_tx_overhead_ratio"] == 12.0
        assert meta["crypto_energy_per_msg_uj"] == 0.0


class TestMQTTProtocolAttack:
    @pytest.mark.parametrize(
        "mode,expected_names",
        [
            ("flood", MQTT_FLOOD_FEATURE_NAMES),
            ("malformed", MQTT_MALFORMED_FEATURE_NAMES),
            ("combined", MQTT_FLOOD_FEATURE_NAMES + MQTT_MALFORMED_FEATURE_NAMES),
        ],
    )
    def test_modes_feature_resolution(self, mode, expected_names):
        atk = MQTTProtocolAttack(mode=mode, feature_names=NF_TON_IOT_V2_FEATURES)
        expected_idx = [NF_TON_IOT_V2_FEATURES.index(c) for c in expected_names]
        assert atk.trigger_features == expected_idx

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="Unsupported MQTT mode"):
            MQTTProtocolAttack(mode="invalid_mode")

    def test_apply_trigger_poison_data_with_jitter_and_update(self):
        X = np.zeros((30, 41), dtype=np.float32)
        y = np.arange(30, dtype=np.int64) % 5
        atk = MQTTProtocolAttack(
            mode="combined",
            feature_names=NF_TON_IOT_V2_FEATURES,
            trigger_magnitude=3.0,
            jitter_std=0.05,
            poison_rate=0.5,
            boost_factor=2.0,
            seed=11,
        )
        X_trig = atk.apply_trigger(X)
        assert np.allclose(X_trig[:, atk.trigger_features], 3.0)

        X_p, y_p = atk.poison_data(X, y, client_id=1)
        changed = np.where(np.any(X_p != X, axis=1))[0]
        assert len(changed) == 15
        assert np.all(y_p[changed] == 0)
        trig_vals = X_p[changed][:, atk.trigger_features]
        # Jitter should introduce non-zero variance while staying centered around 3.0
        assert np.std(trig_vals) > 0.0
        assert abs(float(np.mean(trig_vals)) - 3.0) < 0.1

        local_w, global_w = _make_dummy_weights()
        out = atk.poison_update(local_w, global_w, client_id=1)
        assert np.allclose(out["layer.weight"], 6.0)
        assert out["num_batches_tracked"].dtype == np.int64

        meta = atk.protocol_overhead_metadata()
        assert meta["encrypted"] == 0.0
        assert meta["protocol_tx_overhead_ratio"] == 1.0
        assert meta["handshake_bytes"] == 0.0
        assert meta["crypto_energy_per_msg_uj"] == 0.0


class TestSMQTTProtocolAttack:
    def test_encrypted_features_differ_from_plaintext_mqtt(self):
        mqtt = MQTTProtocolAttack(mode="combined", feature_names=NF_TON_IOT_V2_FEATURES)
        smqtt = SMQTTProtocolAttack(feature_names=NF_TON_IOT_V2_FEATURES)
        expected = [NF_TON_IOT_V2_FEATURES.index(c) for c in SMQTT_FEATURE_NAMES]
        assert smqtt.trigger_features == expected
        # Only L4_DST_PORT is shared; all other encrypted frame observables differ.
        shared = set(mqtt.trigger_features).intersection(set(smqtt.trigger_features))
        assert shared == {NF_TON_IOT_V2_FEATURES.index("L4_DST_PORT")}

    def test_stealth_magnitude_and_norm_cap(self):
        X = np.zeros((20, 41), dtype=np.float32)
        atk = SMQTTProtocolAttack(
            feature_names=NF_TON_IOT_V2_FEATURES,
            trigger_magnitude=3.0,
            stealth_scale=0.70,
            boost_factor=3.0,
            max_norm_ratio=0.35,
            encryption_overhead_factor=1.35,
            handshake_bytes=256.0,
            crypto_energy_per_msg_uj=42.0,
        )
        assert np.isclose(atk.effective_magnitude, 2.1)
        X_trig = atk.apply_trigger(X)
        assert np.allclose(X_trig[:, atk.trigger_features], 2.1)

        local_w, global_w = _make_dummy_weights()
        out = atk.poison_update(local_w, global_w, client_id=0)
        global_norm = np.sqrt(
            np.sum(global_w["layer.weight"] ** 2) + np.sum(global_w["layer.bias"] ** 2)
        )
        delta_norm = np.sqrt(
            np.sum((out["layer.weight"] - global_w["layer.weight"]) ** 2)
            + np.sum((out["layer.bias"] - global_w["layer.bias"]) ** 2)
        )
        assert np.isclose(delta_norm, 0.35 * global_norm, atol=1e-4)
        assert out["num_batches_tracked"].dtype == np.int64
        assert int(out["num_batches_tracked"]) == 9

    def test_protocol_overhead_metadata(self):
        atk = SMQTTProtocolAttack()
        meta = atk.protocol_overhead_metadata()
        assert meta["encrypted"] == 1.0
        assert meta["protocol_tx_overhead_ratio"] == 1.35
        assert meta["handshake_bytes"] == 256.0
        assert meta["crypto_energy_per_msg_uj"] == 42.0
