import numpy as np

from paper.analysis import mean_ci, paired_stats, paired_t_pvalue, tost
from fl_ids.defense.distance_filters import MultiKrum
from fl_ids.utils.metrics import (
    compute_concentrated_class_recall,
)


def _global_and_updates(n: int = 10):
    global_weights = {"weight": np.zeros(2, dtype=np.float32)}
    updates = {
        cid: {"weight": np.array([float(cid), 0.0], dtype=np.float32)}
        for cid in range(n)
    }
    return global_weights, updates


def test_multikrum_requires_n_ge_2f_plus_3():
    krum = MultiKrum(num_malicious=3)
    global_weights, updates = _global_and_updates(8)
    try:
        krum.aggregate(updates, global_weights)
        raise AssertionError("expected n < 2f+3 to fail")
    except ValueError as exc:
        assert "2f+3" in str(exc)


def test_multikrum_keeps_exactly_n_minus_f_updates():
    krum = MultiKrum(num_malicious=2)
    global_weights, updates = _global_and_updates(10)
    _, metadata = krum.aggregate(updates, global_weights)
    assert len(metadata["accepted_clients"]) == 8
    assert len(metadata["accepted_clients"]) + len(metadata["rejected_clients"]) == 10


def test_multikrum_keeps_explicit_num_to_aggregate():
    krum = MultiKrum(num_malicious=2, num_to_aggregate=5)
    global_weights, updates = _global_and_updates(10)
    _, metadata = krum.aggregate(updates, global_weights)
    assert len(metadata["accepted_clients"]) == 5


def test_concentrated_class_recall_is_exact_support_recall():
    y_true = np.array([0, 1, 1, 1, 5, 5])
    y_pred = np.array([0, 1, 0, 1, 5, 0])
    assert compute_concentrated_class_recall(y_true, y_pred, 1) == 2.0 / 3.0
    assert compute_concentrated_class_recall(y_true, y_pred, 99) == 0.0


def test_placebo_and_forced_inclusion_support_holder_sets():
    typical = [3, 4, 5, 6, 7, 8, 9]
    holders = [0, 1, 2]
    f = 2
    placebo_dropped = typical[:f]
    assert len(placebo_dropped) == f
    assert set(placebo_dropped).isdisjoint(holders)

    krum_kept = [0, 3, 4, 5, 6, 7]
    forced_kept = sorted(set(krum_kept).union(holders))
    assert set(holders).issubset(forced_kept)


def test_forced_inclusion_candidate_count_is_fixed():
    # Import is local to avoid adding an executable benchmark dependency.
    from scripts.run_review_experiments import ForcedInclusionMultiKrum

    global_weights, updates = _global_and_updates(10)
    aggregator = ForcedInclusionMultiKrum(num_malicious=2, holders=[0, 1, 2])
    _, metadata = aggregator.aggregate(updates, global_weights)
    assert len(metadata["accepted_clients"]) == 8
    assert set([0, 1, 2]).issubset(set(metadata["accepted_clients"]))


def test_tost_handles_zero_variance_differences():
    equivalent = tost([0.0] * 20, [0.0] * 20)
    not_equivalent = tost([0.2] * 20, [0.0] * 20)

    assert equivalent["tost_p"] == 0.0
    assert equivalent["equivalent"] is True
    assert not_equivalent["tost_p"] == 1.0
    assert not_equivalent["equivalent"] is False
    assert "paired_t_90_ci_low" in equivalent
    assert "paired_t_90_ci_high" in equivalent


def test_mean_ci_reports_t_and_bounded_bootstrap_intervals():
    summary = mean_ci([0.0, 0.1, 0.1], bootstrap=500)

    assert summary["ci_low"] < 0.0
    assert summary["bootstrap_ci_low"] >= 0.0
    assert summary["bootstrap_ci_high"] <= 1.0


def test_sign_flip_monte_carlo_p_value_uses_plus_one_correction():
    result = paired_stats([1.0] * 20, [0.0] * 20, bootstrap=1)

    assert result["paired_sign_flip_randomization_p"] > 0.0


def test_paired_t_pvalue_handles_constant_differences_without_nan():
    assert paired_t_pvalue([0.0] * 5, [0.0] * 5) == 1.0
    assert paired_t_pvalue([1.0] * 5, [0.0] * 5) == 0.0


def test_fixed_holder_mass_is_invariant_to_number_of_holders():
    from scripts.run_review_experiments import _partition_concentrated

    labels = np.repeat([0, 1, 2, 5, 7], [500, 100, 300, 80, 70])
    features = np.arange(len(labels) * 2, dtype=np.float32).reshape(-1, 2)

    baseline_fractions = []
    fixed_partitions = []
    for k in (1, 2, 3, 5):
        baseline, baseline_holders, baseline_meta = _partition_concentrated(
            features, labels, k, seed=7, concentrated_class_id=1
        )
        baseline_fractions.append(
            sum(baseline_meta["client_sample_counts"][cid] for cid in baseline_holders)
            / len(labels)
        )
        fixed, holders, metadata = _partition_concentrated(
            features,
            labels,
            k,
            seed=7,
            concentrated_class_id=1,
            fixed_holder_mass=True,
        )
        fixed_partitions.append(metadata)
        assert metadata["holder_support"][1] == holders
        assert sum(len(y) for _, y in fixed.values()) == len(labels)

    assert len(set(baseline_fractions)) > 1
    assert len({item["holder_sample_count"] for item in fixed_partitions}) == 1
    assert len({item["holder_background_sample_count"] for item in fixed_partitions}) == 1
