"""Train-only feature ranking for multiclass network-flow intrusion data."""

from typing import Dict, Optional

import numpy as np


class AttackFeatureSelector:
    """Rank features by macro class-vs-rest Jensen-Shannon divergence."""

    def __init__(
        self,
        top_k: int = 20,
        n_bins: int = 16,
        max_abs_correlation: float = 0.995,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if n_bins < 2:
            raise ValueError("n_bins must be at least 2")
        if not 0.0 < max_abs_correlation <= 1.0:
            raise ValueError("max_abs_correlation must be in (0, 1]")
        self.top_k = int(top_k)
        self.n_bins = int(n_bins)
        self.max_abs_correlation = float(max_abs_correlation)
        self.classes_: Optional[np.ndarray] = None
        self.feature_count_: Optional[int] = None
        self.class_priors_: Optional[np.ndarray] = None
        self.class_scores_: Optional[np.ndarray] = None
        self.scores_: Optional[np.ndarray] = None
        self.ranking_: Optional[np.ndarray] = None
        self.selected_indices_: Optional[np.ndarray] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        class_priors: Optional[Dict[int, float]] = None,
    ) -> "AttackFeatureSelector":
        """Fit quantile-bin distributions and class-wise separability on training data."""
        features = np.asarray(X, dtype=np.float64)
        labels = np.asarray(y, dtype=np.int64).reshape(-1)
        if features.ndim != 2 or features.shape[0] != len(labels) or not len(labels):
            raise ValueError("X and y must contain aligned non-empty samples")
        if features.shape[1] == 0:
            raise ValueError("X must contain at least one feature")
        if not np.all(np.isfinite(features)):
            raise ValueError("X must contain only finite values")

        classes, class_counts = np.unique(labels, return_counts=True)
        if len(classes) < 2:
            raise ValueError("at least two classes are required")
        if class_priors is None:
            priors = class_counts.astype(np.float64) / float(len(labels))
        else:
            missing = [int(c) for c in classes if int(c) not in class_priors]
            if missing:
                raise ValueError(f"class_priors is missing observed classes: {missing}")
            priors = np.asarray([class_priors[int(c)] for c in classes], dtype=np.float64)
            if (
                not np.all(np.isfinite(priors))
                or np.any(priors <= 0.0)
                or not np.isclose(priors.sum(), 1.0, rtol=1e-5, atol=1e-8)
            ):
                raise ValueError("class_priors must be finite, positive, and sum to 1")

        conditional = []
        quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
        for feature_idx in range(features.shape[1]):
            thresholds = np.unique(np.quantile(features[:, feature_idx], quantiles))
            bins = np.searchsorted(thresholds, features[:, feature_idx], side="right")
            n_feature_bins = len(thresholds) + 1
            histograms = np.zeros((len(classes), n_feature_bins), dtype=np.float64)
            for class_idx, class_id in enumerate(classes):
                class_bins = bins[labels == class_id]
                histograms[class_idx] = (
                    np.bincount(class_bins, minlength=n_feature_bins)
                    / float(len(class_bins))
                )
            conditional.append(histograms)

        class_scores = np.zeros((len(classes), features.shape[1]), dtype=np.float64)
        for feature_idx, histograms in enumerate(conditional):
            for class_idx, prior in enumerate(priors):
                rest_prior = 1.0 - prior
                if rest_prior <= 0.0:
                    raise ValueError("each observed class must have prior below 1")
                rest_hist = (
                    np.sum(priors[:, None] * histograms, axis=0)
                    - prior * histograms[class_idx]
                ) / rest_prior
                mixture = 0.5 * (histograms[class_idx] + rest_hist)
                class_hist = histograms[class_idx]
                class_mask = class_hist > 0.0
                rest_mask = rest_hist > 0.0
                class_kl = np.sum(
                    class_hist[class_mask]
                    * np.log2(class_hist[class_mask] / mixture[class_mask])
                )
                rest_kl = np.sum(
                    rest_hist[rest_mask]
                    * np.log2(rest_hist[rest_mask] / mixture[rest_mask])
                )
                class_scores[class_idx, feature_idx] = 0.5 * (class_kl + rest_kl)

        scores = np.mean(class_scores, axis=0)
        ranking = np.argsort(-scores, kind="stable")
        correlations = np.atleast_2d(np.corrcoef(features, rowvar=False))
        correlations = np.nan_to_num(correlations, nan=0.0, posinf=0.0, neginf=0.0)
        selection_order = []
        for feature_idx in ranking:
            if all(
                abs(float(correlations[feature_idx, selected_idx]))
                < self.max_abs_correlation
                for selected_idx in selection_order
            ):
                selection_order.append(int(feature_idx))
            if len(selection_order) == min(self.top_k, features.shape[1]):
                break

        self.classes_ = classes
        self.feature_count_ = int(features.shape[1])
        self.class_priors_ = priors
        self.class_scores_ = class_scores
        self.scores_ = scores
        self.ranking_ = ranking
        self.selected_indices_ = np.asarray(selection_order, dtype=np.int64)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Select columns using the ranking learned from the training split."""
        if self.selected_indices_ is None or self.feature_count_ is None:
            raise RuntimeError("AttackFeatureSelector must be fitted before transform")
        features = np.asarray(X)
        if features.ndim != 2 or features.shape[1] != self.feature_count_:
            raise ValueError(
                f"X must have {self.feature_count_} columns, got shape {features.shape}"
            )
        return features[:, self.selected_indices_]

    def fit_transform(
        self,
        X: np.ndarray,
        y: np.ndarray,
        class_priors: Optional[Dict[int, float]] = None,
    ) -> np.ndarray:
        """Fit on training records and return the selected training columns."""
        return self.fit(X, y, class_priors=class_priors).transform(X)
