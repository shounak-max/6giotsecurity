"""
Comprehensive unit tests for coordinated Byzantine, DBA backdoor, Sybil collusion,
free-rider, slow-drift camouflage, and privacy leakage probe attacks.
"""

import numpy as np
import pytest

from fl_ids.attacks import (
    ALIEAttack,
    AdaptiveAttacker,
    BaseAttack,
    DBABackdoorAttack,
    FreeRiderAttack,
    IPMAttack,
    MinMaxAttack,
    MinSumAttack,
    PrivacyLeakageProbe,
    SignFlipAttack,
    SlowDriftCamouflageAttack,
    SybilCollusionAttack,
)


def _make_mock_weights(seed: int = 0):
    rng = np.random.RandomState(seed)
    global_w = {
        "feature_extractor.0.weight": rng.normal(0.0, 0.2, size=(16, 8)).astype(np.float32),
        "feature_extractor.1.num_batches_tracked": np.array(5, dtype=np.int64),
        "classifier.weight": rng.normal(0.0, 0.1, size=(14, 16)).astype(np.float32),
    }
    return global_w


def _make_cohort(n_benign: int = 6, n_mal: int = 2, seed: int = 10):
    global_w = _make_mock_weights(seed=seed)
    rng = np.random.RandomState(seed + 1)
    base_dir = {
        k: (rng.normal(0.05, 0.01, size=v.shape).astype(np.float32) if np.issubdtype(v.dtype, np.floating) else v)
        for k, v in global_w.items()
    }
    benign = {}
    for cid in range(n_benign):
        w = {}
        for k, v in global_w.items():
            if np.issubdtype(v.dtype, np.floating):
                noise = rng.normal(0.0, 0.02, size=v.shape).astype(np.float32)
                w[k] = v + base_dir[k] + noise
            else:
                w[k] = np.array(v + 1, dtype=v.dtype)
        benign[cid] = w

    malicious = {}
    for cid in range(n_benign, n_benign + n_mal):
        w = {}
        for k, v in global_w.items():
            if np.issubdtype(v.dtype, np.floating):
                noise = rng.normal(0.0, 0.02, size=v.shape).astype(np.float32)
                w[k] = v + base_dir[k] + noise
            else:
                w[k] = np.array(v + 1, dtype=v.dtype)
        malicious[cid] = w
    return global_w, benign, malicious


def _flat_delta(w, g):
    parts = [
        (w[k] - g[k]).astype(np.float64).ravel()
        for k in g
        if np.issubdtype(g[k].dtype, np.floating)
    ]
    return np.concatenate(parts)


def test_base_attack_contracts_and_non_float_preservation():
    global_w, benign, malicious = _make_cohort()
    attacks = [
        ALIEAttack(),
        IPMAttack(epsilon=0.8),
        MinMaxAttack(),
        MinSumAttack(),
        DBABackdoorAttack(trigger_features=[0, 1, 2, 3], num_shards=2),
        SybilCollusionAttack(),
        FreeRiderAttack(mode="disguised"),
        SlowDriftCamouflageAttack(warmup_rounds=2, ramp_rounds=4),
        PrivacyLeakageProbe(),
    ]
    X = np.ones((20, 8), dtype=np.float32)
    y = np.arange(20, dtype=np.int64) % 14

    for atk in attacks:
        assert isinstance(atk, BaseAttack)
        assert atk.supports_cohort_poisoning() is True
        X_p, y_p = atk.poison_data(X, y, client_id=0)
        assert X_p.shape == X.shape and y_p.shape == y.shape

        single = atk.poison_update(malicious[6], global_w, client_id=6)
        assert single["feature_extractor.1.num_batches_tracked"].dtype == np.int64

        cohort = atk.poison_cohort(malicious, benign, global_w, round_idx=3)
        assert set(cohort.keys()) == set(malicious.keys())
        for cid, w in cohort.items():
            assert w["feature_extractor.1.num_batches_tracked"].dtype == np.int64
            for k, arr in w.items():
                if np.issubdtype(arr.dtype, np.floating):
                    assert np.all(np.isfinite(arr))


def test_alie_attack_coordinate_bounds_and_opposing_mean():
    global_w, benign, malicious = _make_cohort(n_benign=8, n_mal=2)
    atk = ALIEAttack(z_max=1.2, scale=1.0, op_mode="oppose_mean")
    poisoned = atk.poison_cohort(malicious, benign, global_w, round_idx=1)

    b_deltas = np.vstack([_flat_delta(w, global_w) for w in benign.values()])
    mu = np.mean(b_deltas, axis=0)
    sigma = np.std(b_deltas, axis=0)

    mal_delta = _flat_delta(poisoned[8], global_w)
    # ALIE deviation from benign mean must match z_max * sigma per coordinate
    assert np.allclose(np.abs(mal_delta - mu), 1.2 * sigma, atol=1e-5)


def test_ipm_attack_negative_inner_product():
    global_w, benign, malicious = _make_cohort(n_benign=6, n_mal=2)
    atk = IPMAttack(epsilon=1.5)
    poisoned = atk.poison_cohort(malicious, benign, global_w, round_idx=2)

    mean_benign = np.mean([_flat_delta(w, global_w) for w in benign.values()], axis=0)
    mal_delta = _flat_delta(poisoned[6], global_w)
    assert np.allclose(mal_delta, -1.5 * mean_benign, atol=1e-5)
    assert float(np.dot(mal_delta, mean_benign)) < 0.0


def test_minmax_and_minsum_respect_benign_geometric_bounds():
    global_w, benign, malicious = _make_cohort(n_benign=7, n_mal=2)
    b_mat = np.vstack([_flat_delta(w, global_w) for w in benign.values()])
    pair_sq = np.sum((b_mat[:, None, :] - b_mat[None, :, :]) ** 2, axis=2)
    max_benign_pair_sq = float(np.max(pair_sq))
    max_benign_sum_sq = float(np.max(np.sum(pair_sq, axis=1)))

    mm = MinMaxAttack(perturbation_type="uv")
    mm_out = mm.poison_cohort(malicious, benign, global_w, round_idx=0)
    mm_delta = _flat_delta(mm_out[7], global_w)
    mm_max_sq = float(np.max(np.sum((b_mat - mm_delta[None, :]) ** 2, axis=1)))
    assert mm.last_gamma > 0.0
    assert mm_max_sq <= max_benign_pair_sq * 1.005

    ms = MinSumAttack(perturbation_type="std")
    ms_out = ms.poison_cohort(malicious, benign, global_w, round_idx=0)
    ms_delta = _flat_delta(ms_out[7], global_w)
    ms_sum_sq = float(np.sum((b_mat - ms_delta[None, :]) ** 2))
    assert ms.last_gamma > 0.0
    assert ms_sum_sq <= max_benign_sum_sq * 1.005


def test_dba_backdoor_disjoint_shards_and_global_trigger():
    dba = DBABackdoorAttack(
        trigger_features=[0, 1, 2, 3],
        trigger_magnitude=4.0,
        target_class=0,
        poison_rate=0.5,
        boost_factor=2.0,
        num_shards=2,
        seed=42,
    )
    global_w, benign, malicious = _make_cohort(n_benign=4, n_mal=2)
    dba.poison_cohort(malicious, benign, global_w, round_idx=0)

    X = np.zeros((10, 6), dtype=np.float32)
    y = np.ones(10, dtype=np.int64) * 5

    # Client 4 and Client 5 get disjoint sub-triggers
    f_c4 = set(dba.get_client_trigger_features(4))
    f_c5 = set(dba.get_client_trigger_features(5))
    assert f_c4.isdisjoint(f_c5)
    assert f_c4.union(f_c5) == {0, 1, 2, 3}

    X_p4, y_p4 = dba.poison_data(X, y, client_id=4)
    idx4 = np.where(y_p4 == 0)[0]
    assert len(idx4) == 5
    for f in f_c4:
        assert np.all(X_p4[idx4, f] == 4.0)
    for f in f_c5:
        assert np.all(X_p4[idx4, f] == 0.0)

    # Global trigger activates all 4 features
    X_global = dba.apply_global_trigger(X)
    assert np.all(X_global[:, [0, 1, 2, 3]] == 4.0)
    assert np.all(X_global[:, [4, 5]] == 0.0)


def test_sybil_collusion_high_alignment_with_nonzero_jitter():
    global_w, benign, malicious = _make_cohort(n_benign=5, n_mal=3)
    sybil = SybilCollusionAttack(
        mode="oppose_benign",
        collusion_strength=1.0,
        norm_bound_factor=1.2,
        jitter_std=0.02,
    )
    poisoned = sybil.poison_cohort(malicious, benign, global_w, round_idx=1)
    d5 = _flat_delta(poisoned[5], global_w)
    d6 = _flat_delta(poisoned[6], global_w)

    cos = float(np.dot(d5, d6) / (np.linalg.norm(d5) * np.linalg.norm(d6)))
    assert cos > 0.95
    assert not np.allclose(d5, d6)


def test_freerider_modes_and_slow_drift_schedule():
    global_w, benign, malicious = _make_cohort(n_benign=5, n_mal=2)

    fr_zero = FreeRiderAttack(mode="zero")
    out_z = fr_zero.poison_cohort(malicious, benign, global_w, round_idx=0)
    assert np.allclose(_flat_delta(out_z[5], global_w), 0.0)

    fr_disguised = FreeRiderAttack(mode="disguised", scale_factor=0.05)
    out_d0 = fr_disguised.poison_cohort(malicious, benign, global_w, round_idx=0)
    out_d9 = fr_disguised.poison_cohort(malicious, benign, global_w, round_idx=9)
    n0 = float(np.linalg.norm(_flat_delta(out_d0[5], global_w)))
    n9 = float(np.linalg.norm(_flat_delta(out_d9[5], global_w)))
    assert n0 > 0.0
    assert n9 < n0

    slow = SlowDriftCamouflageAttack(
        base_attack=SignFlipAttack(scale=2.0),
        warmup_rounds=2,
        ramp_rounds=4,
        camouflage_cosine_floor=0.35,
    )
    X = np.ones((10, 4), dtype=np.float32)
    y = np.ones(10, dtype=np.int64)

    # Round 1 is inside warmup -> exact honest weights
    slow.set_round(1)
    assert slow.get_attack_intensity() == 0.0
    out_w = slow.poison_update(malicious[5], global_w, client_id=5)
    assert np.allclose(_flat_delta(out_w, global_w), _flat_delta(malicious[5], global_w))

    # Round 5 is fully ramped, yet cosine with benign/honest direction respects floor
    out_r5 = slow.poison_cohort(malicious, benign, global_w, round_idx=5)
    assert slow.get_attack_intensity() == 1.0
    b_mean = np.mean([_flat_delta(w, global_w) for w in benign.values()], axis=0)
    d_r5 = _flat_delta(out_r5[5], global_w)
    cos_r5 = float(np.dot(d_r5, b_mean) / (np.linalg.norm(d_r5) * np.linalg.norm(b_mean)))
    assert cos_r5 >= 0.349


def test_privacy_leakage_probe_grad_inversion_and_mia():
    probe = PrivacyLeakageProbe()

    # Exact aligned scaled gradient -> cosine leakage 1.0, reconstruction error ~0.0
    ref_grad = {"w1": np.array([[1.0, -2.0], [0.5, 3.0]], dtype=np.float32)}
    delta_aligned = {"w1": ref_grad["w1"] * 0.25}
    res_high = probe.compute_gradient_inversion_leakage(delta_aligned, ref_grad)
    assert np.isclose(res_high["cosine_leakage_score"], 1.0, atol=1e-6)
    assert res_high["normalized_l2_reconstruction_error"] < 1e-6
    assert res_high["zero_norm"] is False

    # Zero-norm edge case
    res_zero = probe.compute_gradient_inversion_leakage(np.zeros(4), np.ones(4))
    assert res_zero["zero_norm"] is True
    assert res_zero["cosine_leakage_score"] == 0.0

    # Analytical first-layer input reconstruction (dL/dW[j] = dL/db[j] * x)
    x_true = np.array([1.5, -0.8, 2.2, 0.4], dtype=np.float64)
    gb = np.array([0.05, -0.9, 0.1], dtype=np.float64)
    gw = np.outer(gb, x_true)
    rec = probe.reconstruct_input_from_first_layer(gw, gb, true_input=x_true)
    assert rec["valid"] is True
    assert np.isclose(rec["input_cosine_similarity"], 1.0, atol=1e-6)
    assert rec["input_mse"] < 1e-12

    # MIA: separable losses vs identical losses
    m_losses = np.array([0.05, 0.08, 0.10, 0.12])
    nm_losses = np.array([0.60, 0.75, 0.90, 1.10])
    mia_high = probe.compute_mia_score(m_losses, nm_losses)
    assert mia_high["mia_auroc"] == 1.0
    assert mia_high["mia_advantage"] == 1.0
    assert mia_high["loss_gap"] > 0.5

    mia_null = probe.compute_mia_score(np.array([0.5, 0.5]), np.array([0.5, 0.5]))
    assert mia_null["mia_auroc"] == 0.5
    assert mia_null["mia_advantage"] == 0.0


def test_edge_cases_empty_and_nan_inputs():
    global_w, benign, malicious = _make_cohort(n_benign=1, n_mal=1)
    # Single benign client should not crash ALIE / MinMax / MinSum
    for atk in [ALIEAttack(), MinMaxAttack(), MinSumAttack(), IPMAttack(), SybilCollusionAttack()]:
        assert atk.poison_cohort({}, benign, global_w, round_idx=0) == {}
        out_empty_b = atk.poison_cohort(malicious, {}, global_w, round_idx=0)
        assert set(out_empty_b.keys()) == set(malicious.keys())
        out_single = atk.poison_cohort(malicious, benign, global_w, round_idx=0)
        assert set(out_single.keys()) == set(malicious.keys())

    # NaN/Inf resilience in AdaptiveAttacker wrapping MinMax
    mal_nan = {k: v.copy() for k, v in malicious[1].items()}
    mal_nan["classifier.weight"][0, 0] = np.nan
    adaptive = AdaptiveAttacker(base_attack=MinMaxAttack(), max_norm_deviation=1.0)
    out = adaptive.poison_cohort({1: mal_nan}, benign, global_w, round_idx=0)
    assert np.all(np.isfinite(out[1]["classifier.weight"]))
