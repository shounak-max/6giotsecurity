import numpy as np
import pytest

from fl_ids.attack_feature_selector import AttackFeatureSelector


def test_selector_ranks_class_separating_feature_and_preserves_input_order():
    X = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.1],
            [5.0, 0.0, 5.0],
            [5.1, 1.0, 5.1],
            [10.0, 1.0, 10.0],
            [10.1, 2.0, 10.1],
        ],
        dtype=np.float64,
    )
    y = np.asarray([0, 0, 1, 1, 2, 2], dtype=np.int64)
    selector = AttackFeatureSelector(top_k=2, n_bins=4).fit(X, y)

    assert selector.selected_indices_.tolist() == [0, 1]
    assert selector.transform(X).shape == (6, 2)
    assert selector.class_scores_.shape == (3, 3)


def test_selector_uses_train_only_statistics_and_validates_inputs():
    train_X = np.asarray(
        [[0.0, 0.0], [0.2, 1.0], [5.0, 0.0], [5.2, 1.0]],
        dtype=np.float64,
    )
    train_y = np.asarray([0, 0, 1, 1], dtype=np.int64)
    selector = AttackFeatureSelector(top_k=2).fit(train_X, train_y)
    before = selector.scores_.copy()

    selector.transform(np.asarray([[1000.0, -1000.0]]))

    np.testing.assert_array_equal(selector.scores_, before)
    with pytest.raises(ValueError, match="columns"):
        selector.transform(np.ones((1, 3)))


def test_selector_rejects_invalid_class_priors_and_non_finite_data():
    X = np.asarray([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)
    y = np.asarray([0, 0, 1, 1], dtype=np.int64)

    with pytest.raises(ValueError, match="sum to 1"):
        AttackFeatureSelector().fit(X, y, class_priors={0: 0.8, 1: 0.3})
    with pytest.raises(ValueError, match="finite"):
        AttackFeatureSelector().fit(
            np.asarray([[0.0], [np.inf], [2.0], [3.0]]), y
        )


def test_selector_handles_single_feature_input():
    X = np.asarray([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)
    y = np.asarray([0, 0, 1, 1], dtype=np.int64)

    selector = AttackFeatureSelector(top_k=3).fit(X, y)

    assert selector.selected_indices_.tolist() == [0]
