"""
Backdoor poisoning attacks:
- Additive trigger backdoor (stamps fixed pattern onto input features)
- Boosted backdoor attack (scales updates to overpower FedAvg aggregation)
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from fl_ids.attacks.base import BaseAttack


class SliceFloodingBackdoorAttack(BaseAttack):
    """Backdoor trigger on distinct 6G slice-resource telemetry features.

    Unlike the generic additive/adaptive backdoor (which modifies features
    0--2), this attack modifies standardized slice PRB utilization, queue delay,
    drop ratio, and energy-per-bit features (37, 38, 39, and 47 in the 6G
    NetFlow generator) and relabels poisoned flows to the requested target.
    """

    FEATURE_SHIFTS = {
        37: 2.0,  # slice_prb_utilization
        38: 2.5,  # slice_queue_delay_ms
        39: 2.0,  # slice_drop_ratio
        47: 1.5,  # energy_per_bit_uj
    }

    def __init__(
        self,
        target_class: int = 0,
        poison_rate: float = 0.5,
        boost_factor: float = 2.0,
        seed: int = 42,
        malicious_fraction: float = 0.2,
    ) -> None:
        super().__init__(name="6GSliceFloodingBackdoor", malicious_fraction=malicious_fraction)
        if not 0.0 <= poison_rate <= 1.0:
            raise ValueError("poison_rate must be in [0, 1]")
        if boost_factor < 0.0:
            raise ValueError("boost_factor must be non-negative")
        self.target_class = int(target_class)
        self.poison_rate = float(poison_rate)
        self.boost_factor = float(boost_factor)
        self.seed = int(seed)

    @classmethod
    def _apply_slice_trigger(cls, X: np.ndarray) -> np.ndarray:
        if X.ndim != 2 or X.shape[1] <= max(cls.FEATURE_SHIFTS):
            raise ValueError(
                "6G slice-flooding trigger requires the 48-feature 6G NetFlow layout"
            )
        triggered = np.asarray(X).copy()
        for feature, shift in cls.FEATURE_SHIFTS.items():
            triggered[:, feature] += shift
        return triggered

    def apply_trigger(self, X: np.ndarray) -> np.ndarray:
        """Adds a slice-resource exhaustion pattern to evaluation flows."""
        return self._apply_slice_trigger(X)

    def poison_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        client_id: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Poison a deterministic local subset using slice-specific telemetry."""
        X_poisoned = np.asarray(X).copy()
        y_poisoned = np.asarray(y).copy()
        if len(X_poisoned) == 0:
            return X_poisoned, y_poisoned
        if X_poisoned.ndim != 2 or X_poisoned.shape[1] <= max(self.FEATURE_SHIFTS):
            raise ValueError(
                "6G slice-flooding trigger requires the 48-feature 6G NetFlow layout"
            )
        n_poison = int(len(X_poisoned) * self.poison_rate)
        if n_poison == 0:
            return X_poisoned, y_poisoned
        eligible = np.flatnonzero(y_poisoned != self.target_class)
        if len(eligible) < n_poison:
            eligible = np.arange(len(X_poisoned))
        rng = np.random.RandomState(
            self.seed + int(client_id) + 1009 * int(self.current_round)
        )
        chosen = rng.choice(eligible, size=min(n_poison, len(eligible)), replace=False)
        X_poisoned[chosen] = self._apply_slice_trigger(X_poisoned[chosen])
        y_poisoned[chosen] = self.target_class
        return X_poisoned, y_poisoned

    def poison_update(
        self,
        local_weights: Dict[str, np.ndarray],
        global_weights: Dict[str, np.ndarray],
        client_id: int,
    ) -> Dict[str, np.ndarray]:
        """Apply the configured update scale without changing non-float state."""
        del client_id
        poisoned: Dict[str, np.ndarray] = {}
        for key, value in local_weights.items():
            array = np.asarray(value)
            if np.issubdtype(array.dtype, np.floating):
                delta = array - np.asarray(global_weights[key])
                poisoned[key] = (
                    np.asarray(global_weights[key]) + self.boost_factor * delta
                ).astype(array.dtype)
            else:
                poisoned[key] = array.copy()
        return poisoned


class AdditiveBackdoorAttack(BaseAttack):
    """
    Additive trigger backdoor attack:
    Adds a persistent trigger offset to specific feature indices and forces
    the model to classify triggered samples as target_class (e.g. 0: Benign,
    allowing malicious traffic to evade intrusion detection).
    """

    def __init__(
        self,
        trigger_features: Optional[List[int]] = None,
        trigger_magnitude: float = 5.0,
        target_class: int = 0,
        poison_rate: float = 0.5,
        boost_factor: float = 1.0,
        malicious_fraction: float = 0.2,
    ):
        super().__init__(name="AdditiveBackdoor", malicious_fraction=malicious_fraction)
        self.trigger_features = trigger_features if trigger_features is not None else [0, 1, 2]
        self.trigger_magnitude = trigger_magnitude
        self.target_class = target_class
        self.poison_rate = poison_rate
        self.boost_factor = boost_factor

    def apply_trigger(self, X: np.ndarray) -> np.ndarray:
        """Applies additive trigger pattern to a set of flow features."""
        X_trig = X.copy()
        for feat_idx in self.trigger_features:
            if feat_idx < X.shape[1]:
                X_trig[:, feat_idx] += self.trigger_magnitude
        return X_trig

    def poison_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        client_id: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Poisons a fraction of local training samples with the trigger and target label."""
        X_p = X.copy()
        y_p = y.copy()

        n_samples = len(X)
        n_poison = int(n_samples * self.poison_rate)
        if n_poison == 0:
            return X_p, y_p

        # Select samples to poison (prefer non-target attack classes)
        non_target = np.where(y != self.target_class)[0]
        if len(non_target) >= n_poison:
            chosen = np.random.choice(non_target, size=n_poison, replace=False)
        else:
            chosen = np.random.choice(n_samples, size=n_poison, replace=False)

        # Apply trigger to chosen samples
        for feat_idx in self.trigger_features:
            if feat_idx < X.shape[1]:
                X_p[chosen, feat_idx] += self.trigger_magnitude

        # Relabel triggered flows to target class (e.g. Benign)
        y_p[chosen] = self.target_class
        return X_p, y_p

    def poison_update(
        self,
        local_weights: Dict[str, np.ndarray],
        global_weights: Dict[str, np.ndarray],
        client_id: int,
    ) -> Dict[str, np.ndarray]:
        """
        Boosted backdoor update scaling:
        Multiplies the delta by boost_factor to survive averaging across honest clients.
        """
        if self.boost_factor <= 1.0:
            return local_weights

        poisoned = {}
        for k, v in local_weights.items():
            if np.issubdtype(v.dtype, np.floating):
                delta = v - global_weights[k]
                poisoned[k] = global_weights[k] + self.boost_factor * delta
            else:
                poisoned[k] = np.array(v, copy=True)
        return poisoned


class DBABackdoorAttack(BaseAttack):
    """
    Distributed Backdoor Attack (DBA, Xie et al., ICLR 2020).

    Decomposes a global backdoor trigger pattern T over trigger_features into M
    disjoint local sub-triggers T_0, ..., T_{M-1} assigned across malicious clients.
    Each malicious client embeds only its local sub-trigger during local training,
    reducing per-client feature/gradient anomaly while composing the full global
    backdoor upon federated aggregation.
    """

    def __init__(
        self,
        trigger_features: Optional[List[int]] = None,
        trigger_magnitude: float = 5.0,
        target_class: int = 0,
        poison_rate: float = 0.5,
        boost_factor: float = 1.0,
        num_shards: int = 4,
        malicious_fraction: float = 0.2,
        seed: int = 42,
    ):
        super().__init__(name="DBABackdoor", malicious_fraction=malicious_fraction)
        self.trigger_features = list(trigger_features) if trigger_features is not None else [0, 1, 2, 3]
        if len(self.trigger_features) == 0:
            raise ValueError("trigger_features must contain at least one feature index.")
        self.trigger_magnitude = float(trigger_magnitude)
        self.target_class = int(target_class)
        self.poison_rate = float(np.clip(poison_rate, 0.0, 1.0))
        self.boost_factor = float(boost_factor)
        self.num_shards = max(1, int(num_shards))
        self.seed = int(seed)
        self._cohort_shard_map: Dict[int, int] = {}

    def supports_cohort_poisoning(self) -> bool:
        return True

    def get_client_trigger_features(self, client_id: int) -> List[int]:
        """Returns the disjoint local sub-trigger feature indices for client_id."""
        n_feats = len(self.trigger_features)
        effective_shards = min(self.num_shards, n_feats)
        shard_idx = self._cohort_shard_map.get(int(client_id), int(client_id) % effective_shards)
        shard_idx = shard_idx % effective_shards
        sub_feats = [
            self.trigger_features[idx]
            for idx in range(shard_idx, n_feats, effective_shards)
        ]
        return sub_feats if sub_feats else [self.trigger_features[shard_idx % n_feats]]

    def apply_trigger(self, X: np.ndarray, client_id: Optional[int] = None) -> np.ndarray:
        """
        Applies either a client's local sub-trigger (when client_id is given)
        or the composite global trigger (when client_id is None).
        """
        X_trig = X.copy()
        feats = self.trigger_features if client_id is None else self.get_client_trigger_features(client_id)
        for feat_idx in feats:
            if 0 <= feat_idx < X_trig.shape[1]:
                X_trig[:, feat_idx] += self.trigger_magnitude
        return X_trig

    def apply_global_trigger(self, X: np.ndarray) -> np.ndarray:
        """Applies the full composite global trigger across all trigger_features."""
        return self.apply_trigger(X, client_id=None)

    def poison_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        client_id: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Poisons local samples using only client_id's distributed sub-trigger."""
        X_p = X.copy()
        y_p = y.copy()
        n_samples = len(X)
        n_poison = int(n_samples * self.poison_rate)
        if n_samples == 0 or n_poison == 0:
            return X_p, y_p

        rng = np.random.RandomState(self.seed + int(client_id) + 1009 * self.current_round)
        non_target = np.where(y != self.target_class)[0]
        if len(non_target) >= n_poison:
            chosen = rng.choice(non_target, size=n_poison, replace=False)
        else:
            chosen = rng.choice(n_samples, size=n_poison, replace=False)

        sub_feats = self.get_client_trigger_features(client_id)
        for feat_idx in sub_feats:
            if 0 <= feat_idx < X_p.shape[1]:
                X_p[chosen, feat_idx] += self.trigger_magnitude

        y_p[chosen] = self.target_class
        return X_p, y_p

    def poison_update(
        self,
        local_weights: Dict[str, np.ndarray],
        global_weights: Dict[str, np.ndarray],
        client_id: int,
    ) -> Dict[str, np.ndarray]:
        if self.boost_factor <= 1.0:
            return {k: np.array(v, copy=True) for k, v in local_weights.items()}

        poisoned: Dict[str, np.ndarray] = {}
        for k, v in local_weights.items():
            if np.issubdtype(v.dtype, np.floating):
                delta = v - global_weights[k]
                poisoned[k] = (global_weights[k] + self.boost_factor * delta).astype(v.dtype)
            else:
                poisoned[k] = np.array(v, copy=True)
        return poisoned

    def poison_cohort(
        self,
        malicious_updates: Dict[int, Dict[str, np.ndarray]],
        benign_updates: Dict[int, Dict[str, np.ndarray]],
        global_weights: Dict[str, np.ndarray],
        round_idx: int,
    ) -> Dict[int, Dict[str, np.ndarray]]:
        """Assigns contiguous shard indices to the active malicious cohort and scales updates."""
        self.set_round(round_idx)
        if not malicious_updates:
            return {}
        sorted_cids = sorted(malicious_updates.keys())
        self._cohort_shard_map = {cid: idx for idx, cid in enumerate(sorted_cids)}
        return {
            cid: self.poison_update(w, global_weights, cid)
            for cid, w in malicious_updates.items()
        }
