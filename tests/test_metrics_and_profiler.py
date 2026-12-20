"""Unit tests for evaluation metrics, 6G edge profiler, and edge neural models."""

import numpy as np
import pytest
import torch

from fl_ids.edge import (
    EdgeProfiler,
    estimate_6g_slice_metrics,
    estimate_energy_mj,
)
from fl_ids.models import (
    EdgeIDSMLP,
    EdgeResidualIDSNet,
    TemperatureScaler,
    build_ids_model,
)
from fl_ids.utils import (
    apply_holm_bonferroni,
    compute_adversarial_robustness_deltas,
    compute_all_research_metrics,
    compute_atypical_acceptance_rate,
    compute_backdoor_asr,
    compute_calibration_metrics,
    compute_extended_classification_metrics,
    compute_ids_metrics,
    compute_malicious_detection_metrics,
    compute_privacy_leakage_metrics,
    compute_statistical_significance,
    holm_adjusted_p,
)


def test_legacy_ids_and_robustness_metrics():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 0])
    m = compute_ids_metrics(y_true, y_pred, rare_class_ids=[2], benign_class_id=0)
    assert m["accuracy"] == pytest.approx(4.0 / 6.0)
    assert m["fpr"] == pytest.approx(0.5)
    assert m["recall_class_2"] == pytest.approx(0.5)
    assert m["rare_class_mean_recall"] == pytest.approx(0.5)

    empty_m = compute_ids_metrics(np.array([], dtype=int), np.array([], dtype=int), rare_class_ids=[2])
    assert empty_m["accuracy"] == 0.0
    assert empty_m["rare_class_mean_recall"] == 0.0

    asr = compute_backdoor_asr(np.array([0, 0, 1, 0]), target_class=0, y_true=np.array([1, 2, 1, 0]))
    assert asr == pytest.approx(2.0 / 3.0)
    assert compute_atypical_acceptance_rate([1, 2, 3], [2, 4]) == pytest.approx(0.5)
    assert compute_atypical_acceptance_rate([1], []) == 1.0


def test_calibration_and_extended_classification_metrics():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    probs_sharp_wrong = np.array([
        [0.95, 0.03, 0.02],
        [0.90, 0.05, 0.05],
        [0.02, 0.96, 0.02],
        [0.90, 0.05, 0.05],
        [0.01, 0.01, 0.98],
        [0.85, 0.10, 0.05],
    ])
    cal = compute_calibration_metrics(y_true, probs_sharp_wrong, n_bins=10)
    assert 0.0 <= cal["ece"] <= 1.0
    assert 0.0 <= cal["mce"] <= 1.0
    assert cal["brier_score"] > 0.0
    assert cal["nll"] > 0.0

    # Binary 1D probability input and NaN resilience
    bin_cal = compute_calibration_metrics(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, np.nan, 0.8]))
    assert np.isfinite(bin_cal["ece"])
    assert np.isfinite(bin_cal["nll"])

    y_pred = np.argmax(probs_sharp_wrong, axis=1)
    ext = compute_extended_classification_metrics(
        y_true, y_pred, y_prob=probs_sharp_wrong, rare_class_ids=[2]
    )
    for key in ("mcc", "cohen_kappa", "roc_auc", "pr_auc", "ece", "brier_score", "nll"):
        assert key in ext
        assert np.isfinite(ext[key])

    # Partial-class split guard (only 1 class present) should not crash
    single_ext = compute_extended_classification_metrics(
        np.array([0, 0, 0]), np.array([0, 0, 0]), y_prob=np.tile([0.9, 0.05, 0.05], (3, 1))
    )
    assert single_ext["mcc"] == 0.0
    assert single_ext["cohen_kappa"] == 0.0
    assert np.isnan(single_ext["roc_auc"])


def test_adversarial_deltas_malicious_detection_and_privacy_leakage():
    clean = {"accuracy": 0.95, "macro_f1": 0.90, "fpr": 0.02}
    attacked = {"accuracy": 0.85, "macro_f1": 0.72, "fpr": 0.08}
    deltas = compute_adversarial_robustness_deltas(clean, attacked)
    assert deltas["drop_accuracy"] == pytest.approx(0.10)
    assert deltas["delta_accuracy"] == pytest.approx(-0.10)
    assert deltas["retention_macro_f1"] == pytest.approx(0.80)
    assert deltas["mean_utility_drop"] == pytest.approx(0.14)

    det = compute_malicious_detection_metrics(
        y_malicious_true_ids=[2, 3],
        flagged_or_rejected_ids=[2, 4],
        all_client_ids=[0, 1, 2, 3, 4],
        anomaly_scores={0: 0.1, 1: 0.2, 2: 0.9, 3: 0.8, 4: 0.6},
    )
    assert det["precision"] == pytest.approx(0.5)
    assert det["recall"] == pytest.approx(0.5)
    assert det["f1"] == pytest.approx(0.5)
    assert det["fpr"] == pytest.approx(1.0 / 3.0)
    assert det["fnr"] == pytest.approx(0.5)
    assert det["auroc"] == pytest.approx(1.0)

    priv_dict = compute_privacy_leakage_metrics(
        {"w": np.array([1.0, 0.0]), "b": np.array([0.0])},
        {"w": np.array([1.0, 0.0]), "b": np.array([0.0])},
        member_losses=np.array([0.1, 0.2, 0.15]),
        nonmember_losses=np.array([1.2, 1.4, 1.1]),
    )
    assert priv_dict["grad_cosine_similarity"] == pytest.approx(1.0)
    assert priv_dict["grad_l2_distance"] == pytest.approx(0.0)
    assert priv_dict["mia_auroc"] == pytest.approx(1.0)
    assert priv_dict["mia_advantage"] == pytest.approx(1.0)
    assert priv_dict["mia_loss_gap"] > 0.9

    # Zero-norm gradient guard
    zero_priv = compute_privacy_leakage_metrics(np.zeros(4), np.ones(4))
    assert zero_priv["grad_cosine_similarity"] == 0.0
    assert np.isnan(zero_priv["mia_auroc"])


def test_statistical_significance_tests():
    a = np.array([0.91, 0.92, 0.90, 0.93, 0.91, 0.92, 0.94, 0.90])
    b = np.array([0.85, 0.86, 0.84, 0.86, 0.85, 0.86, 0.87, 0.84])
    res = compute_statistical_significance(a, b, tost_margin=0.02, n_bootstrap=500, seed=7)
    assert res["mean_diff"] > 0.05
    assert res["wilcoxon_p"] < 0.05
    assert res["t_p"] < 0.05
    assert res["tost_equivalent"] is False
    assert res["cohens_d"] > 1.0
    assert res["cliffs_delta"] == pytest.approx(1.0)
    assert res["ci_low"] <= res["mean_diff"] <= res["ci_high"]

    # Deterministic seeded CI check
    res2 = compute_statistical_significance(a, b, tost_margin=0.02, n_bootstrap=500, seed=7)
    assert res["ci_low"] == res2["ci_low"]
    assert res["ci_high"] == res2["ci_high"]

    # Identical arrays edge case (TOST equivalent, zero diff)
    eq_res = compute_statistical_significance(a, a, tost_margin=0.02, n_bootstrap=200, seed=7)
    assert eq_res["wilcoxon_p"] == 1.0
    assert eq_res["t_p"] == 1.0
    assert eq_res["tost_equivalent"] is True
    assert eq_res["cohens_d"] == 0.0
    assert eq_res["cliffs_delta"] == 0.0


def test_edge_profiler_flops_memory_6g_slices_and_energy():
    mlp = EdgeIDSMLP(input_dim=48, num_classes=14, hidden_dims=[64, 32], dropout=0.1)
    profiler = EdgeProfiler(mlp, device="cpu")

    params = profiler.count_parameters()
    assert params["total_params"] > 0

    flops_info = profiler.count_flops_and_macs(input_dim=48, batch_size=2)
    assert flops_info["macs"] > 0
    assert flops_info["flops"] >= 2 * flops_info["macs"]
    assert flops_info["flops_per_sample"] == pytest.approx(flops_info["flops"] / 2.0)

    mem_info = profiler.estimate_memory_footprint(input_dim=48, batch_size=1)
    assert mem_info["fp32_bytes"] > mem_info["int8_bytes"]
    assert mem_info["quantization_compression_x"] == pytest.approx(4.0, rel=0.05)

    # 6G slices: URLLC faster than mMTC; RIS elements improve effective SNR
    urllc = estimate_6g_slice_metrics(payload_bytes=4096, slice_type="URLLC", snr_db=20.0, ris_elements=64)
    mmtc = estimate_6g_slice_metrics(payload_bytes=4096, slice_type="mMTC", snr_db=20.0, ris_elements=0)
    embb = EdgeProfiler.estimate_6g_slice_metrics(payload_bytes=4096, slice_type="eMBB", snr_db=20.0, ris_elements=32)
    ris_low = estimate_6g_slice_metrics(payload_bytes=4096, slice_type="RIS", snr_db=10.0, ris_elements=0)
    ris_high = estimate_6g_slice_metrics(payload_bytes=4096, slice_type="RIS", snr_db=10.0, ris_elements=128)

    assert urllc["total_latency_ms"] < mmtc["total_latency_ms"]
    assert embb["throughput_mbps"] > mmtc["throughput_mbps"]
    assert ris_high["effective_snr_db"] > ris_low["effective_snr_db"]
    assert ris_high["tx_latency_ms"] < ris_low["tx_latency_ms"]

    energy = estimate_energy_mj(flops=flops_info["flops_per_sample"], payload_bytes=4096, slice_type="URLLC")
    assert energy["inference_energy_mj"] > 0.0
    assert energy["tx_energy_mj"] > 0.0
    assert energy["round_energy_mj"] >= energy["total_energy_mj"]

    round_prof = profiler.profile_round(input_dim=48, slice_type="URLLC", local_epochs=2, samples_per_client=10)
    assert round_prof["slice_type"] == "URLLC"
    assert round_prof["round_energy_mj"] > round_prof["inference_energy_mj"]


def test_models_backward_compat_residual_and_temperature_scaler():
    torch.manual_seed(0)
    mlp = EdgeIDSMLP(input_dim=48, num_classes=14, hidden_dims=[128, 64], dropout=0.2, use_batchnorm=True)
    keys = list(mlp.state_dict().keys())
    assert any(k.startswith("feature_extractor.") for k in keys)
    assert any(k.startswith("classifier.") for k in keys)

    x = torch.randn(8, 48)
    assert mlp(x).shape == (8, 14)
    assert mlp.extract_features(x).shape == (8, 64)
    w = mlp.get_weights_dict()
    mlp.set_weights_dict(w)
    assert mlp.get_flattened_params().ndim == 1

    res_net = EdgeResidualIDSNet(input_dim=48, num_classes=14, hidden_dim=128, dropout=0.2)
    assert res_net(x).shape == (8, 14)
    assert res_net.extract_features(x).shape == (8, 128)
    res_w = res_net.get_weights_dict()
    res_net.set_weights_dict(res_w)
    assert res_net.get_flattened_params().ndim == 1

    assert isinstance(build_ids_model("mlp", input_dim=48, num_classes=14), EdgeIDSMLP)
    assert isinstance(build_ids_model("residual_mlp", input_dim=48, num_classes=14), EdgeResidualIDSNet)

    # Temperature scaling lowers NLL on overconfident noisy logits
    rng = np.random.default_rng(123)
    labels = rng.integers(0, 4, size=200)
    logits = rng.normal(0.0, 1.0, size=(200, 4))
    logits[np.arange(200), labels] += 1.5
    overconfident_logits = logits * 6.0

    scaler = TemperatureScaler()
    fit_stats = scaler.fit(torch.from_numpy(overconfident_logits).float(), torch.from_numpy(labels))
    assert fit_stats["temperature"] > 1.0
    assert fit_stats["nll_after"] <= fit_stats["nll_before"] + 1e-6
    probs = scaler.predict_proba(overconfident_logits)
    assert probs.shape == (200, 4)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)


def test_holm_bonferroni_and_unified_research_metrics():
    # Sequence Holm-Bonferroni with NaN preservation
    adj_list = holm_adjusted_p([0.01, 0.04, np.nan, 0.03])
    assert adj_list[0] == pytest.approx(0.03)
    assert adj_list[3] == pytest.approx(0.06)
    assert adj_list[1] == pytest.approx(0.06)
    assert np.isnan(adj_list[2])

    hb = apply_holm_bonferroni({"h1": 0.005, "h2": 0.03, "h3": 0.20}, alpha=0.05)
    assert hb["rejected"]["h1"] is True
    assert hb["rejected"]["h2"] is False
    assert hb["rejected"]["h3"] is False
    assert hb["n_rejected"] == 1

    # Boundary calibration with exact 1.0 probability row normalization
    cal_exact = compute_calibration_metrics(
        np.array([0, 1]),
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        n_bins=10,
    )
    assert cal_exact["ece"] == pytest.approx(0.0)
    assert cal_exact["calibration_accuracy"] == pytest.approx(1.0)

    # compute_all_research_metrics omits nothing silently and preserves NaN when optional data absent
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 2, 2, 0])
    partial = compute_all_research_metrics(y_true=y_true, y_pred=y_pred, rare_class_ids=[2])
    for nan_key in ("ece", "mce", "brier_score", "nll", "mal_auroc", "mal_f1", "mal_precision", "mal_frr"):
        assert np.isnan(partial[nan_key])

    y_prob = np.array([
        [0.9, 0.05, 0.05],
        [0.85, 0.1, 0.05],
        [0.05, 0.9, 0.05],
        [0.1, 0.3, 0.6],
        [0.05, 0.05, 0.9],
        [0.7, 0.1, 0.2],
    ])
    full = compute_all_research_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        rare_class_ids=[2],
        y_pred_triggered=np.array([0, 0, 0, 1]),
        y_true_triggered=np.array([1, 2, 1, 2]),
        accepted_client_ids=[0, 1, 2],
        atypical_client_ids=[2, 3],
        malicious_true_ids=[4],
        flagged_or_rejected_ids=[4],
        all_client_ids=[0, 1, 2, 3, 4],
        anomaly_scores={0: 0.1, 1: 0.2, 2: 0.15, 3: 0.3, 4: 0.95},
        clean_metrics={"accuracy": 0.95, "macro_f1": 0.92},
        client_update_delta=np.array([0.5, 0.5]),
        reference_sample_grad=np.array([0.5, 0.5]),
        member_losses=np.array([0.1, 0.2]),
        nonmember_losses=np.array([1.0, 1.2]),
        paired_baseline_scores=[0.70, 0.72, 0.71, 0.73, 0.69],
        paired_method_scores=[0.85, 0.87, 0.86, 0.88, 0.84],
    )
    assert np.isfinite(full["ece"])
    assert full["mal_f1"] == pytest.approx(1.0)
    assert full["mal_auroc"] == pytest.approx(1.0)
    assert full["grad_cosine_similarity"] == pytest.approx(1.0)
    assert full["mia_auroc"] == pytest.approx(1.0)
    assert full["significance"]["wilcoxon_p_holm"] >= full["significance"]["wilcoxon_p"]
    assert full["holm_bonferroni"]["n_tests"] == 2
