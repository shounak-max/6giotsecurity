import numpy as np
import pytest
from scipy import stats

from scripts.run_confirmatory_benchmark import compute_seed_level_acceptance_pvalue


def test_acceptance_test_uses_one_observation_per_seed():
    # Each input is already the mean across that seed's repeated rounds/holders.
    seed_rates = np.array([0.60, 0.70, 0.80, 0.75])

    pvalue = compute_seed_level_acceptance_pvalue(seed_rates)
    expected = stats.ttest_1samp(seed_rates, popmean=0.8, alternative="less").pvalue

    assert pvalue == pytest.approx(expected)


def test_acceptance_test_reports_undefined_pvalue_for_zero_seed_variance():
    assert compute_seed_level_acceptance_pvalue([0.8, 0.8, 0.8]) is None


@pytest.mark.parametrize(
    "seed_rates",
    [
        [],
        [0.8],
        [[0.7, 0.8], [0.9, 1.0]],
        [0.7, float("nan")],
        [-0.1, 0.8],
        [0.8, 1.1],
    ],
)
def test_acceptance_test_rejects_invalid_seed_level_rates(seed_rates):
    with pytest.raises(ValueError):
        compute_seed_level_acceptance_pvalue(seed_rates)
