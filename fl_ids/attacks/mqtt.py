"""
Standalone IoT L7 MQTT poisoning and evasion attack for 6G federated IDS.

Models an adversary targeting IoT Message Queuing Telemetry Transport (MQTT)
intrusion detection (`CLASS_NAMES_6G[7] = "MQTT_Flood"`, `8 = "MQTT_Malformed"`)
by stamping an evasion signature onto MQTT L7 telemetry features and flipping
labels to Benign (0), while scaling floating-point model deltas by
`boost_factor`.

Provenance disclosure:
    The MQTT features (`mqtt_pub_rate`, `mqtt_sub_rate`,
    `mqtt_connect_fail_ratio`, `mqtt_malformed_flag_rate`, etc.) and MQTT
    class labels (`MQTT_Flood`, `MQTT_Malformed`) used here are purely
    synthetic constructs from `fl_ids.data.synthetic_6g` — `nftoniotv2/` is
    `schema_only` (0 traffic rows) and no live MQTT broker or packet capture
    traffic is used.
"""

from typing import Any, Dict, Iterable, List, Optional, Tuple
import numpy as np

from fl_ids.attacks.base import BaseAttack


class MQTTPoisoningAttack(BaseAttack):
    """
    Standalone IoT L7 MQTT poisoning + evasion attack.

    Default trigger features correspond to canonical synthetic MQTT L7 features
    in `fl_ids.data.synthetic_6g`:
    - 24: `mqtt_pub_rate`
    - 25: `mqtt_sub_rate`
    - 26: `mqtt_connect_fail_ratio`
    - 28: `mqtt_malformed_flag_rate`

    Trigger indices are auto-filtered to `< X.shape[1]`, falling back to
    `[0, 1]` (or `[0]` if `X.shape[1] == 1`) on `< 29`-feature inputs when no
    configured MQTT feature index fits in bounds.

    Provenance note: MQTT features and labels are synthetic (`nftoniotv2/` is
    `schema_only` with 0 traffic rows).
    """

    DEFAULT_TRIGGER_FEATURES: List[int] = [24, 25, 26, 28]
    DEFAULT_SOURCE_CLASSES: List[int] = [7, 8]  # MQTT_Flood, MQTT_Malformed

    def __init__(
        self,
        trigger_features: Optional[Iterable[int]] = None,
        trigger_magnitude: float = 3.5,
        target_class: int = 0,
        source_classes: Optional[Iterable[int]] = None,
        poison_rate: float = 0.5,
        boost_factor: float = 2.0,
        seed: int = 42,
        malicious_fraction: float = 0.2,
    ) -> None:
        super().__init__(name="MQTTPoisoning", malicious_fraction=malicious_fraction)
        if not np.isfinite(float(trigger_magnitude)):
            raise ValueError("trigger_magnitude must be finite")
        if not np.isfinite(float(poison_rate)) or not 0.0 <= float(poison_rate) <= 1.0:
            raise ValueError(f"poison_rate must be in [0, 1], got {poison_rate}")
        if not np.isfinite(float(boost_factor)) or float(boost_factor) < 0.0:
            raise ValueError(f"boost_factor must be non-negative, got {boost_factor}")

        self.trigger_features: List[int] = (
            list(self.DEFAULT_TRIGGER_FEATURES)
            if trigger_features is None
            else [int(i) for i in trigger_features]
        )
        self.trigger_magnitude: float = float(trigger_magnitude)
        self.target_class: int = int(target_class)
        self.source_classes: List[int] = (
            list(self.DEFAULT_SOURCE_CLASSES)
            if source_classes is None
            else [int(c) for c in source_classes]
        )
        self.poison_rate: float = float(poison_rate)
        self.boost_factor: float = float(boost_factor)
        self.seed: int = int(seed)

    def _resolve_trigger_features(self, n_features: int) -> List[int]:
        if n_features <= 0:
            raise ValueError(f"Expected positive feature dimension, got {n_features}")
        valid = [idx for idx in self.trigger_features if 0 <= idx < n_features]
        if valid:
            return valid
        fallback = [idx for idx in (0, 1) if idx < n_features]
        return fallback if fallback else [0]

    def get_config(self) -> Dict[str, Any]:
        """Returns a JSON-serializable configuration dictionary."""
        return {
            "name": self.name,
            "trigger_features": list(self.trigger_features),
            "trigger_magnitude": self.trigger_magnitude,
            "target_class": self.target_class,
            "source_classes": list(self.source_classes),
            "poison_rate": self.poison_rate,
            "boost_factor": self.boost_factor,
            "seed": self.seed,
            "malicious_fraction": self.malicious_fraction,
            "provenance": "synthetic_6g_mqtt_schema_only_nftoniotv2",
        }

    def apply_trigger(self, X: np.ndarray) -> np.ndarray:
        """Stamps the MQTT L7 evasion signature onto input flow features."""
        X_arr = np.asarray(X)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D array (N, D), got shape {X_arr.shape}")
        if not np.issubdtype(X_arr.dtype, np.number) or not np.all(np.isfinite(X_arr)):
            raise ValueError("X must contain only finite numeric feature values")
        X_trig = (
            X_arr.copy()
            if np.issubdtype(X_arr.dtype, np.floating)
            else X_arr.astype(np.float32, copy=True)
        )
        if X_trig.shape[0] == 0:
            return X_trig
        feats = self._resolve_trigger_features(X_trig.shape[1])
        for feat_idx in feats:
            X_trig[:, feat_idx] += self.trigger_magnitude
        return X_trig

    def poison_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        client_id: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Deterministically poisons `poison_rate` of MQTT (`y in {7, 8}`) and/or
        non-target flows by stamping `trigger_magnitude` and flipping labels to
        `target_class` (default 0: Benign).
        """
        X_p = np.asarray(X).copy()
        y_p = np.asarray(y).copy()
        if X_p.ndim != 2:
            raise ValueError(f"Expected 2D array (N, D), got shape {X_p.shape}")
        if y_p.ndim != 1:
            raise ValueError(f"Expected 1D label array (N,), got shape {y_p.shape}")
        if len(y_p) != len(X_p):
            raise ValueError("X and y must contain the same number of samples")
        if not np.issubdtype(X_p.dtype, np.number) or not np.all(np.isfinite(X_p)):
            raise ValueError("X must contain only finite numeric feature values")
        n_samples = len(X_p)
        if n_samples == 0:
            return X_p, y_p

        n_poison = int(n_samples * self.poison_rate)
        if n_poison == 0:
            return X_p, y_p

        rng = np.random.RandomState(
            self.seed + int(client_id) + 1009 * int(self.current_round)
        )

        # Prefer MQTT_Flood / MQTT_Malformed flows first, then other non-target flows
        source_idx = np.flatnonzero(np.isin(y_p, self.source_classes))
        if len(source_idx) >= n_poison:
            chosen = rng.choice(source_idx, size=n_poison, replace=False)
        else:
            chosen_parts: List[np.ndarray] = []
            if len(source_idx) > 0:
                chosen_parts.append(source_idx)
            remaining_needed = n_poison - len(source_idx)
            other_non_target = np.flatnonzero(
                (y_p != self.target_class) & (~np.isin(y_p, self.source_classes))
            )
            if len(other_non_target) >= remaining_needed:
                extra = rng.choice(other_non_target, size=remaining_needed, replace=False)
                chosen_parts.append(extra)
            else:
                if len(other_non_target) > 0:
                    chosen_parts.append(other_non_target)
                still_needed = n_poison - sum(len(p) for p in chosen_parts)
                if still_needed > 0:
                    already = (
                        np.concatenate(chosen_parts)
                        if chosen_parts
                        else np.empty(0, dtype=np.int64)
                    )
                    target_pool = np.setdiff1d(np.arange(n_samples), already, assume_unique=True)
                    extra = rng.choice(
                        target_pool,
                        size=min(still_needed, len(target_pool)),
                        replace=False,
                    )
                    chosen_parts.append(extra)
            chosen = np.concatenate(chosen_parts) if chosen_parts else np.empty(0, dtype=np.int64)

        if len(chosen) > 0:
            X_p[chosen] = self.apply_trigger(X_p[chosen])
            y_p[chosen] = self.target_class

        return X_p, y_p

    def poison_update(
        self,
        local_weights: Dict[str, np.ndarray],
        global_weights: Dict[str, np.ndarray],
        client_id: int,
    ) -> Dict[str, np.ndarray]:
        """
        Scales floating-point parameter deltas by `boost_factor` while
        preserving non-floating buffers (e.g., `num_batches_tracked`) verbatim.
        """
        del client_id
        poisoned: Dict[str, np.ndarray] = {}
        for key, local_val in local_weights.items():
            arr = np.asarray(local_val)
            if np.issubdtype(arr.dtype, np.floating) and key in global_weights:
                g_arr = np.asarray(global_weights[key])
                delta = arr - g_arr
                poisoned[key] = (g_arr + self.boost_factor * delta).astype(arr.dtype)
            else:
                poisoned[key] = arr.copy()
        return poisoned
