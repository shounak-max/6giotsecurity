"""
Unit and integration tests for standalone DDoS and MQTT poisoning/evasion attacks.
"""

import numpy as np
import pytest

from fl_ids.attacks import BaseAttack, DDoSPoisoningAttack, MQTTPoisoningAttack
from fl_ids.attacks.ddos import DDoSPoisoningAttack as DirectDDoS
from fl_ids.attacks.mqtt import MQTTPoisoningAttack as DirectMQTT
from fl_ids.data.synthetic_6g import CLASS_NAMES_6G, generate_6g_iot_netflow
from fl_ids.federation import FederatedClient, FederatedServer


def _make_mock_weights(seed: int = 7):
    rng = np.random.RandomState(seed)
    global_w = {
        "input_proj.0.weight": rng.normal(0.0, 0.2, size=(16, 48)).astype(np.float32),
        "input_proj.1.num_batches_tracked": np.array(12, dtype=np.int64),
        "classifier.weight": rng.normal(0.0, 0.1, size=(14, 16)).astype(np.float64),
        "classifier.bias": rng.normal(0.0, 0.05, size=(14,)).astype(np.float32),
    }
    local_w = {}
    for k, v in global_w.items():
        if np.issubdtype(v.dtype, np.floating):
            delta = rng.normal(0.01, 0.02, size=v.shape).astype(v.dtype)
            local_w[k] = (v + delta).astype(v.dtype)
        else:
            local_w[k] = np.array(v + 3, dtype=v.dtype)
    return global_w, local_w


def test_exports_and_base_contract():
    assert DDoSPoisoningAttack is DirectDDoS
    assert MQTTPoisoningAttack is DirectMQTT

    ddos = DDoSPoisoningAttack()
    mqtt = MQTTPoisoningAttack()

    assert isinstance(ddos, BaseAttack)
    assert isinstance(mqtt, BaseAttack)
    assert ddos.name == "DDoSPoisoning"
    assert mqtt.name == "MQTTPoisoning"
    assert ddos.trigger_features == [0, 2, 9, 15]
    assert mqtt.trigger_features == [24, 25, 26, 28]
    assert ddos.get_config()["target_class"] == 0
    assert "synthetic" in mqtt.get_config()["provenance"]
    assert "schema_only" in (MQTTPoisoningAttack.__doc__ or "")


def test_ddos_apply_trigger_and_feature_dim_fallback():
    ddos = DDoSPoisoningAttack()
    X48 = np.zeros((4, 48), dtype=np.float32)
    X48_orig = X48.copy()
    trig48 = ddos.apply_trigger(X48)

    assert np.array_equal(X48, X48_orig)
    assert trig48.dtype == np.float32
    for idx in [0, 2, 9, 15]:
        assert np.allclose(trig48[:, idx], 3.5)
    untouched = [i for i in range(48) if i not in {0, 2, 9, 15}]
    assert np.all(trig48[:, untouched] == 0.0)

    # Custom out-of-bounds trigger falls back to [0] on tiny input
    ddos_custom = DDoSPoisoningAttack(trigger_features=[20, 30], trigger_magnitude=2.25)
    X5 = np.zeros((3, 5), dtype=np.float32)
    trig5 = ddos_custom.apply_trigger(X5)
    assert np.allclose(trig5[:, 0], 2.25)
    assert np.all(trig5[:, 1:] == 0.0)


def test_mqtt_apply_trigger_and_small_dim_fallback():
    mqtt = MQTTPoisoningAttack()
    X48 = np.zeros((4, 48), dtype=np.float32)
    trig48 = mqtt.apply_trigger(X48)

    for idx in [24, 25, 26, 28]:
        assert np.allclose(trig48[:, idx], 3.5)
    untouched = [i for i in range(48) if i not in {24, 25, 26, 28}]
    assert np.all(trig48[:, untouched] == 0.0)

    # < 29 feature partial auto-filtering (e.g. 27 features -> [24, 25, 26])
    X27 = np.zeros((3, 27), dtype=np.float32)
    trig27 = mqtt.apply_trigger(X27)
    assert np.allclose(trig27[:, [24, 25, 26]], 3.5)
    assert np.all(trig27[:, :24] == 0.0)

    # Small feature dim (< 25) falls back to [0, 1] (and [0] for 1D feature space)
    X10 = np.zeros((3, 10), dtype=np.float32)
    trig10 = mqtt.apply_trigger(X10)
    assert np.allclose(trig10[:, [0, 1]], 3.5)
    assert np.all(trig10[:, 2:] == 0.0)

    X1 = np.zeros((3, 1), dtype=np.float32)
    trig1 = mqtt.apply_trigger(X1)
    assert np.allclose(trig1[:, 0], 3.5)


def test_poison_data_prioritizes_source_classes_and_is_deterministic():
    X = np.zeros((20, 48), dtype=np.float32)
    # 10 Benign (0), 6 DDoS (1), 4 MQTT (2x7, 2x8)
    y = np.array([0] * 10 + [1] * 6 + [7, 7, 8, 8], dtype=np.int64)

    ddos = DDoSPoisoningAttack(poison_rate=0.5, trigger_magnitude=3.5, seed=11)
    X_d1, y_d1 = ddos.poison_data(X, y, client_id=2)
    X_d2, y_d2 = ddos.poison_data(X, y, client_id=2)
    assert np.array_equal(X_d1, X_d2)
    assert np.array_equal(y_d1, y_d2)
    # 10 samples poisoned: all 6 DDoS rows + 4 non-target (MQTT) rows flipped to 0
    assert np.all(y_d1[10:16] == 0)
    assert np.allclose(X_d1[10:16, [0, 2, 9, 15]], 3.5)
    assert int(np.sum(y_d1 == 0)) == 20  # 10 originally benign + 10 poisoned

    # When client_id or round changes on a dataset with excess source rows, subset varies
    y_many_ddos = np.array([1] * 16 + [0] * 4, dtype=np.int64)
    _, y_c0 = ddos.poison_data(X, y_many_ddos, client_id=0)
    _, y_c1 = ddos.poison_data(X, y_many_ddos, client_id=1)
    assert not np.array_equal(y_c0, y_c1)
    ddos.set_round(3)
    _, y_c0_r3 = ddos.poison_data(X, y_many_ddos, client_id=0)
    assert not np.array_equal(y_c0, y_c0_r3)

    # MQTT prioritizes classes {7, 8}
    mqtt = MQTTPoisoningAttack(poison_rate=0.2, trigger_magnitude=3.5, seed=11)
    X_m, y_m = mqtt.poison_data(X, y, client_id=0)
    # n_poison = 4, and there are exactly 4 MQTT rows at indices 16..19
    assert np.all(y_m[16:20] == 0)
    assert np.all(y_m[10:16] == 1)  # DDoS rows left intact
    assert np.allclose(X_m[16:20, [24, 25, 26, 28]], 3.5)
    assert np.all(X_m[:16] == 0.0)


def test_poison_data_fallback_when_source_classes_absent_and_edge_cases():
    X = np.ones((10, 12), dtype=np.float32)
    y = np.array([2, 3, 4, 5, 6, 0, 0, 0, 0, 0], dtype=np.int64)

    for atk in [DDoSPoisoningAttack(poison_rate=0.5), MQTTPoisoningAttack(poison_rate=0.5)]:
        X_p, y_p = atk.poison_data(X, y, client_id=0)
        # All 5 non-target attack rows (indices 0..4) should be poisoned to Benign (0)
        assert np.all(y_p[:5] == 0)
        assert np.all(y_p[5:] == 0)
        assert np.allclose(X_p[5:], 1.0)
        assert np.any(X_p[:5] > 1.0)

        # Empty input & poison_rate == 0
        X_empty = np.zeros((0, 12), dtype=np.float32)
        y_empty = np.zeros((0,), dtype=np.int64)
        Xe, ye = atk.poison_data(X_empty, y_empty, client_id=0)
        assert Xe.shape == (0, 12) and ye.shape == (0,)

    zero_ddos = DDoSPoisoningAttack(poison_rate=0.0)
    Xz, yz = zero_ddos.poison_data(X, y, client_id=0)
    assert np.array_equal(Xz, X) and np.array_equal(yz, y)

    with pytest.raises(ValueError):
        DDoSPoisoningAttack(poison_rate=1.5)
    with pytest.raises(ValueError):
        MQTTPoisoningAttack(boost_factor=-0.1)


@pytest.mark.parametrize("attack_class", [DDoSPoisoningAttack, MQTTPoisoningAttack])
def test_attack_rejects_malformed_or_nonfinite_data(attack_class):
    X = np.zeros((4, 3), dtype=np.float32)
    y = np.array([1, 1, 0, 0], dtype=np.int64)
    attack = attack_class(trigger_features=[0], poison_rate=0.5)

    for bad_magnitude in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="trigger_magnitude"):
            attack_class(trigger_magnitude=bad_magnitude)
    with pytest.raises(ValueError):
        attack_class(boost_factor=float("inf"))
    with pytest.raises(ValueError, match="same number"):
        attack.poison_data(X, y[:2], client_id=0)
    with pytest.raises(ValueError, match="1D label"):
        attack.poison_data(X, y.reshape(2, 2), client_id=0)
    with pytest.raises(ValueError, match="finite"):
        attack.poison_data(np.full_like(X, np.nan), y, client_id=0)


@pytest.mark.parametrize("attack_class, source_class", [
    (DDoSPoisoningAttack, 1),
    (MQTTPoisoningAttack, 7),
])
def test_client_rebuilds_round_scheduled_poison_data(attack_class, source_class):
    # More eligible rows than the poison budget makes the deterministic
    # round-indexed selection observable. It must be regenerated from clean
    # client data rather than frozen at construction.
    X = np.arange(20 * 3, dtype=np.float32).reshape(20, 3)
    y = np.array([source_class] * 16 + [0] * 4, dtype=np.int64)
    attack = attack_class(trigger_features=[0], poison_rate=0.5, seed=11)
    client = FederatedClient(
        client_id=0, X_train=X, y_train=y, attack=attack,
        batch_size=32, local_epochs=1, num_classes=10,
    )
    server = FederatedServer(input_dim=3, num_classes=10)

    client.train(server.global_weights, round_idx=0)
    poisoned_round_0 = client.y_train.copy()
    client.train(server.global_weights, round_idx=3)
    poisoned_round_3 = client.y_train.copy()

    assert attack.current_round == 3
    assert not np.array_equal(poisoned_round_0, poisoned_round_3)
    assert np.array_equal(client._clean_y_train, y)


def test_poison_update_boost_and_non_float_buffer_preservation():
    global_w, local_w = _make_mock_weights()

    for atk in [DDoSPoisoningAttack(boost_factor=2.0), MQTTPoisoningAttack(boost_factor=2.0)]:
        poisoned = atk.poison_update(local_w, global_w, client_id=3)
        assert set(poisoned.keys()) == set(local_w.keys())

        # Non-float buffer preserved verbatim (copied, not scaled)
        nb = poisoned["input_proj.1.num_batches_tracked"]
        assert nb.dtype == np.int64
        assert int(nb) == int(local_w["input_proj.1.num_batches_tracked"])

        # Floating tensors scaled by boost_factor = 2.0 with original dtype preserved
        for k in ["input_proj.0.weight", "classifier.weight", "classifier.bias"]:
            assert poisoned[k].dtype == local_w[k].dtype
            expected = (global_w[k] + 2.0 * (local_w[k] - global_w[k])).astype(local_w[k].dtype)
            assert np.allclose(poisoned[k], expected, atol=1e-6)

        # Cohort API inherited cleanly from BaseAttack
        cohort_out = atk.poison_cohort({3: local_w}, {}, global_w, round_idx=1)
        assert 3 in cohort_out
        assert cohort_out[3]["input_proj.1.num_batches_tracked"].dtype == np.int64


def test_integration_with_generate_6g_iot_netflow():
    assert CLASS_NAMES_6G[1] == "DDoS"
    assert CLASS_NAMES_6G[7] == "MQTT_Flood"
    assert CLASS_NAMES_6G[8] == "MQTT_Malformed"

    df, y, meta = generate_6g_iot_netflow(n_samples=600, n_features=48, random_state=42)
    X = df.to_numpy(dtype=np.float32)
    assert X.shape == (600, 48)
    assert np.any(y == 1)
    assert np.any(np.isin(y, [7, 8]))

    ddos = DDoSPoisoningAttack(poison_rate=0.5, trigger_magnitude=3.5, boost_factor=2.0)
    mqtt = MQTTPoisoningAttack(poison_rate=0.5, trigger_magnitude=3.5, boost_factor=2.0)

    X_ddos_p, y_ddos_p = ddos.poison_data(X, y, client_id=1)
    X_mqtt_p, y_mqtt_p = mqtt.poison_data(X, y, client_id=2)

    assert X_ddos_p.shape == X.shape and y_ddos_p.shape == y.shape
    assert X_mqtt_p.shape == X.shape and y_mqtt_p.shape == y.shape
    assert np.all(np.isfinite(X_ddos_p)) and np.all(np.isfinite(X_mqtt_p))

    # Benign count increases by int(600 * 0.5) = 300 (all chosen rows had non-target labels)
    benign_orig = int(np.sum(y == 0))
    assert int(np.sum(y_ddos_p == 0)) >= benign_orig + min(300, int(np.sum(y != 0)))
    assert int(np.sum(y_mqtt_p == 0)) >= benign_orig + min(300, int(np.sum(y != 0)))

    # Evasion trigger on attack-only test slice preserves shape and shifts target columns
    X_atk = X[y != 0]
    X_ddos_trig = ddos.apply_trigger(X_atk)
    X_mqtt_trig = mqtt.apply_trigger(X_atk)
    assert np.allclose(X_ddos_trig[:, [0, 2, 9, 15]] - X_atk[:, [0, 2, 9, 15]], 3.5, atol=1e-4)
    assert np.allclose(X_mqtt_trig[:, [24, 25, 26, 28]] - X_atk[:, [24, 25, 26, 28]], 3.5, atol=1e-4)
