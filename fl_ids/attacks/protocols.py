"""
IoT & Network Protocol Poisoning/Evasion Attacks for FL-IDS:
- DDoSProtocolAttack: Volumetric TCP/SYN/rate flood poisoning & evasion.
- MQTTProtocolAttack: Plaintext MQTT (TCP/1883) flood & malformed control-packet
  poisoning & evasion.
- SMQTTProtocolAttack: Secure MQTT over TLS/ECC/ABE (TCP/8883) encrypted-frame
  stealth poisoning & evasion with modeled encryption overhead.

Note: These operate on tabular NetFlow v2 feature matrices and federated model
updates in-process; they do not spawn live MQTT/SMQTT brokers, TLS handshakes,
or network packet floods.
"""

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from fl_ids.attacks.base import BaseAttack


# Canonical NF-ToN-IoT-V2 feature names mapped to each protocol's flow signature.
DDOS_FEATURE_NAMES: Tuple[str, ...] = (
    "IN_BYTES",
    "IN_PKTS",
    "SRC_TO_DST_SECOND_BYTES",
    "SRC_TO_DST_AVG_THROUGHPUT",
    "TCP_FLAGS",
    "RETRANSMITTED_IN_PKTS",
)

MQTT_FLOOD_FEATURE_NAMES: Tuple[str, ...] = (
    "L4_DST_PORT",
    "IN_PKTS",
    "OUT_PKTS",
    "NUM_PKTS_UP_TO_128_BYTES",
)

MQTT_MALFORMED_FEATURE_NAMES: Tuple[str, ...] = (
    "SHORTEST_FLOW_PKT",
    "CLIENT_TCP_FLAGS",
    "RETRANSMITTED_IN_BYTES",
)

SMQTT_FEATURE_NAMES: Tuple[str, ...] = (
    "L4_DST_PORT",
    "LONGEST_FLOW_PKT",
    "MIN_IP_PKT_LEN",
    "NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES",
    "FLOW_DURATION_MILLISECONDS",
    "DURATION_IN",
    "TCP_WIN_MAX_IN",
)

# Index fallbacks when feature_names are unavailable (NF-ToN-IoT-V2 41-col order).
_DDOS_FALLBACK_INDICES: Tuple[int, ...] = (4, 5, 20, 26, 8, 23)
_MQTT_FLOOD_FALLBACK_INDICES: Tuple[int, ...] = (1, 5, 7, 28)
_MQTT_MALFORMED_FALLBACK_INDICES: Tuple[int, ...] = (17, 9, 22)
_SMQTT_FALLBACK_INDICES: Tuple[int, ...] = (1, 16, 18, 29, 30, 11, 12, 33)


def resolve_feature_indices(
    requested_indices: Optional[Sequence[int]],
    preferred_names: Sequence[str],
    fallback_indices: Sequence[int],
    feature_names: Optional[Sequence[str]] = None,
    n_features: Optional[int] = None,
) -> List[int]:
    """Resolves column indices from explicit indices, feature names, or fallbacks."""
    if requested_indices is not None:
        raw = [int(i) for i in requested_indices]
    elif feature_names is not None:
        lookup = {str(name).strip().upper(): idx for idx, name in enumerate(feature_names)}
        matched = [lookup[n.upper()] for n in preferred_names if n.upper() in lookup]
        raw = matched if matched else [int(i) for i in fallback_indices]
    else:
        raw = [int(i) for i in fallback_indices]

    if n_features is not None:
        raw = [i for i in raw if 0 <= i < n_features]
        if not raw and n_features > 0:
            raw = list(range(min(3, n_features)))
    return raw


def _scale_update_delta(
    local_weights: Dict[str, np.ndarray],
    global_weights: Dict[str, np.ndarray],
    boost_factor: float,
    max_norm_ratio: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """Applies optional delta boosting and stealth norm capping (preserving non-float tensors)."""
    deltas: Dict[str, np.ndarray] = {}
    float_keys: List[str] = []
    for k, v in local_weights.items():
        if np.issubdtype(v.dtype, np.floating) and k in global_weights:
            deltas[k] = (v - global_weights[k]).astype(np.float64) * float(boost_factor)
            float_keys.append(k)

    if max_norm_ratio is not None and float_keys:
        global_norm = float(
            np.sqrt(
                sum(
                    float(np.sum(np.square(global_weights[k].astype(np.float64))))
                    for k in float_keys
                )
            )
        )
        delta_norm = float(
            np.sqrt(sum(float(np.sum(np.square(deltas[k]))) for k in float_keys))
        )
        cap = float(max_norm_ratio) * max(global_norm, 1e-8)
        if delta_norm > cap and delta_norm > 1e-12:
            scale = cap / delta_norm
            for k in float_keys:
                deltas[k] *= scale

    poisoned: Dict[str, np.ndarray] = {}
    for k, v in local_weights.items():
        if k in deltas:
            poisoned[k] = (global_weights[k].astype(np.float64) + deltas[k]).astype(v.dtype)
        else:
            poisoned[k] = np.array(v, copy=True)
    return poisoned


def _choose_poison_indices(
    y: np.ndarray,
    n_poison: int,
    target_class: int,
    source_classes: Sequence[int],
    rng: np.random.RandomState,
) -> np.ndarray:
    """Prioritizes source protocol attack classes, filling from other non-target flows."""
    n_samples = len(y)
    src_mask = np.isin(y, list(source_classes)) if source_classes else np.zeros(n_samples, dtype=bool)
    src_idx = np.where(src_mask)[0]
    other_non_target = np.where((y != target_class) & (~src_mask))[0]

    if len(src_idx) >= n_poison:
        return rng.choice(src_idx, size=n_poison, replace=False)
    if len(src_idx) + len(other_non_target) >= n_poison:
        rem = n_poison - len(src_idx)
        extra = rng.choice(other_non_target, size=rem, replace=False)
        return np.concatenate([src_idx, extra])
    return rng.choice(n_samples, size=n_poison, replace=False)


class DDoSProtocolAttack(BaseAttack):
    """
    Volumetric DDoS flood poisoning and evasion attack over NetFlow v2 features.

    Stamps elevated byte/packet/throughput/TCP-flag bursts onto poisoned flows
    (prioritizing real DDoS class samples when source_class is supplied) and
    relabels them to target_class (default 0: Benign) so the global IDS misses
    volumetric DDoS attacks.
    """

    def __init__(
        self,
        trigger_features: Optional[Sequence[int]] = None,
        feature_names: Optional[Sequence[str]] = None,
        trigger_magnitude: float = 4.0,
        target_class: int = 0,
        source_class: Optional[int] = None,
        poison_rate: float = 0.5,
        boost_factor: float = 2.0,
        traffic_volume_multiplier: float = 10.0,
        malicious_fraction: float = 0.2,
        seed: int = 42,
    ):
        super().__init__(name="DDoSProtocol", malicious_fraction=malicious_fraction)
        self.trigger_features = resolve_feature_indices(
            requested_indices=trigger_features,
            preferred_names=DDOS_FEATURE_NAMES,
            fallback_indices=_DDOS_FALLBACK_INDICES,
            feature_names=feature_names,
        )
        self.trigger_magnitude = float(trigger_magnitude)
        self.target_class = int(target_class)
        self.source_class = int(source_class) if source_class is not None else None
        self.poison_rate = float(np.clip(poison_rate, 0.0, 1.0))
        self.boost_factor = float(boost_factor)
        self.traffic_volume_multiplier = float(traffic_volume_multiplier)
        self.seed = int(seed)

    def protocol_overhead_metadata(self) -> Dict[str, float]:
        """Modeled network/energy overhead profile for DDoS volumetric floods."""
        return {
            "encrypted": 0.0,
            "protocol_tx_overhead_ratio": self.traffic_volume_multiplier,
            "handshake_bytes": 0.0,
            "crypto_energy_per_msg_uj": 0.0,
        }

    def apply_trigger(self, X: np.ndarray) -> np.ndarray:
        """Applies the volumetric DDoS flood signature to input flow records."""
        X_trig = X.copy()
        if X_trig.ndim != 2 or X_trig.shape[1] == 0:
            return X_trig
        for idx in resolve_feature_indices(
            self.trigger_features, DDOS_FEATURE_NAMES, _DDOS_FALLBACK_INDICES, n_features=X_trig.shape[1]
        ):
            X_trig[:, idx] += self.trigger_magnitude
        return X_trig

    def poison_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        client_id: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        X_p = X.copy()
        y_p = y.copy()
        n_poison = int(len(X) * self.poison_rate)
        if len(X) == 0 or n_poison == 0:
            return X_p, y_p

        rng = np.random.RandomState(self.seed + int(client_id))
        src_classes = [self.source_class] if self.source_class is not None else []
        chosen = _choose_poison_indices(y, n_poison, self.target_class, src_classes, rng)

        for idx in resolve_feature_indices(
            self.trigger_features, DDOS_FEATURE_NAMES, _DDOS_FALLBACK_INDICES, n_features=X_p.shape[1]
        ):
            X_p[chosen, idx] += self.trigger_magnitude
        y_p[chosen] = self.target_class
        return X_p, y_p

    def poison_update(
        self,
        local_weights: Dict[str, np.ndarray],
        global_weights: Dict[str, np.ndarray],
        client_id: int,
    ) -> Dict[str, np.ndarray]:
        return _scale_update_delta(local_weights, global_weights, self.boost_factor)


class MQTTProtocolAttack(BaseAttack):
    """
    Plaintext MQTT (TCP/1883) IoT protocol poisoning and evasion attack.

    Supports three modes reflecting common MQTT threats:
    - 'flood': rapid PUBLISH/SUBSCRIBE bursts (small packets, high pkt counts)
    - 'malformed': malformed/oversized control headers and client TCP flags
    - 'combined' (default): both flood and malformed signatures
    """

    def __init__(
        self,
        mode: str = "combined",
        trigger_features: Optional[Sequence[int]] = None,
        feature_names: Optional[Sequence[str]] = None,
        trigger_magnitude: float = 3.0,
        target_class: int = 0,
        source_classes: Optional[Sequence[int]] = None,
        poison_rate: float = 0.5,
        boost_factor: float = 2.0,
        jitter_std: float = 0.05,
        malicious_fraction: float = 0.2,
        seed: int = 42,
    ):
        super().__init__(name="MQTTProtocol", malicious_fraction=malicious_fraction)
        norm_mode = str(mode).strip().lower()
        if norm_mode not in ("flood", "malformed", "combined"):
            raise ValueError(
                f"Unsupported MQTT mode '{mode}'. Expected 'flood', 'malformed', or 'combined'."
            )
        self.mode = norm_mode

        if norm_mode == "flood":
            pref_names = MQTT_FLOOD_FEATURE_NAMES
            fallback = _MQTT_FLOOD_FALLBACK_INDICES
        elif norm_mode == "malformed":
            pref_names = MQTT_MALFORMED_FEATURE_NAMES
            fallback = _MQTT_MALFORMED_FALLBACK_INDICES
        else:
            pref_names = MQTT_FLOOD_FEATURE_NAMES + MQTT_MALFORMED_FEATURE_NAMES
            fallback = _MQTT_FLOOD_FALLBACK_INDICES + _MQTT_MALFORMED_FALLBACK_INDICES

        self._pref_names = pref_names
        self._fallback = fallback
        self.trigger_features = resolve_feature_indices(
            requested_indices=trigger_features,
            preferred_names=pref_names,
            fallback_indices=fallback,
            feature_names=feature_names,
        )
        self.trigger_magnitude = float(trigger_magnitude)
        self.target_class = int(target_class)
        self.source_classes = [int(c) for c in source_classes] if source_classes is not None else []
        self.poison_rate = float(np.clip(poison_rate, 0.0, 1.0))
        self.boost_factor = float(boost_factor)
        self.jitter_std = max(0.0, float(jitter_std))
        self.seed = int(seed)

    def protocol_overhead_metadata(self) -> Dict[str, float]:
        """Modeled network/energy overhead profile for plaintext MQTT (TCP/1883)."""
        return {
            "encrypted": 0.0,
            "protocol_tx_overhead_ratio": 1.0,
            "handshake_bytes": 0.0,
            "crypto_energy_per_msg_uj": 0.0,
        }

    def apply_trigger(self, X: np.ndarray) -> np.ndarray:
        """Stamps the plaintext MQTT protocol attack signature onto flow records."""
        X_trig = X.copy()
        if X_trig.ndim != 2 or X_trig.shape[1] == 0:
            return X_trig
        for idx in resolve_feature_indices(
            self.trigger_features, self._pref_names, self._fallback, n_features=X_trig.shape[1]
        ):
            X_trig[:, idx] += self.trigger_magnitude
        return X_trig

    def poison_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        client_id: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        X_p = X.copy()
        y_p = y.copy()
        n_poison = int(len(X) * self.poison_rate)
        if len(X) == 0 or n_poison == 0:
            return X_p, y_p

        rng = np.random.RandomState(self.seed + int(client_id))
        chosen = _choose_poison_indices(y, n_poison, self.target_class, self.source_classes, rng)

        valid_feats = resolve_feature_indices(
            self.trigger_features, self._pref_names, self._fallback, n_features=X_p.shape[1]
        )
        for idx in valid_feats:
            offset = self.trigger_magnitude
            if self.jitter_std > 0.0:
                offset = offset + rng.normal(0.0, self.jitter_std, size=len(chosen))
            X_p[chosen, idx] += offset
        y_p[chosen] = self.target_class
        return X_p, y_p

    def poison_update(
        self,
        local_weights: Dict[str, np.ndarray],
        global_weights: Dict[str, np.ndarray],
        client_id: int,
    ) -> Dict[str, np.ndarray]:
        return _scale_update_delta(local_weights, global_weights, self.boost_factor)


class SMQTTProtocolAttack(BaseAttack):
    """
    Secure MQTT (SMQTT over TLS/ECC/CP-ABE, TCP/8883) stealth poisoning & evasion attack.

    Models how encryption changes both flow observables and adversarial stealth
    compared to plaintext MQTT:
    - Shifts larger ciphertext packet-size bins (128-512 B), longest/min frame
      lengths, flow duration, and window size rather than small plaintext bursts.
    - Uses a stealthier scaled trigger magnitude (`trigger_magnitude * stealth_scale`)
      reflecting encrypted payload opacity.
    - Applies an optional stealth norm cap (`max_norm_ratio`) in `poison_update`
      to stay close to legitimate encrypted SMQTT traffic updates.
    - Tracks modeled TLS/ECC/ABE transmission and crypto energy overhead separately
      from plaintext MQTT (`encryption_overhead_factor`, `handshake_bytes`,
      `crypto_energy_per_msg_uj`).
    """

    def __init__(
        self,
        trigger_features: Optional[Sequence[int]] = None,
        feature_names: Optional[Sequence[str]] = None,
        trigger_magnitude: float = 3.0,
        stealth_scale: float = 0.70,
        target_class: int = 0,
        source_classes: Optional[Sequence[int]] = None,
        poison_rate: float = 0.5,
        boost_factor: float = 1.5,
        max_norm_ratio: Optional[float] = 0.35,
        encryption_overhead_factor: float = 1.35,
        handshake_bytes: float = 256.0,
        crypto_energy_per_msg_uj: float = 42.0,
        jitter_std: float = 0.08,
        malicious_fraction: float = 0.2,
        seed: int = 42,
    ):
        super().__init__(name="SMQTTProtocol", malicious_fraction=malicious_fraction)
        self.trigger_features = resolve_feature_indices(
            requested_indices=trigger_features,
            preferred_names=SMQTT_FEATURE_NAMES,
            fallback_indices=_SMQTT_FALLBACK_INDICES,
            feature_names=feature_names,
        )
        self.trigger_magnitude = float(trigger_magnitude)
        self.stealth_scale = float(np.clip(stealth_scale, 0.1, 2.0))
        self.effective_magnitude = float(self.trigger_magnitude * self.stealth_scale)
        self.target_class = int(target_class)
        self.source_classes = [int(c) for c in source_classes] if source_classes is not None else []
        self.poison_rate = float(np.clip(poison_rate, 0.0, 1.0))
        self.boost_factor = float(boost_factor)
        self.max_norm_ratio = float(max_norm_ratio) if max_norm_ratio is not None else None
        self.encryption_overhead_factor = max(1.0, float(encryption_overhead_factor))
        self.handshake_bytes = max(0.0, float(handshake_bytes))
        self.crypto_energy_per_msg_uj = max(0.0, float(crypto_energy_per_msg_uj))
        self.jitter_std = max(0.0, float(jitter_std))
        self.seed = int(seed)

    def protocol_overhead_metadata(self) -> Dict[str, float]:
        """Modeled TLS/ECC/ABE transmission and crypto overhead profile for SMQTT."""
        return {
            "encrypted": 1.0,
            "protocol_tx_overhead_ratio": self.encryption_overhead_factor,
            "handshake_bytes": self.handshake_bytes,
            "crypto_energy_per_msg_uj": self.crypto_energy_per_msg_uj,
        }

    def apply_trigger(self, X: np.ndarray) -> np.ndarray:
        """Stamps the encrypted SMQTT stealth flow signature onto input records."""
        X_trig = X.copy()
        if X_trig.ndim != 2 or X_trig.shape[1] == 0:
            return X_trig
        for idx in resolve_feature_indices(
            self.trigger_features, SMQTT_FEATURE_NAMES, _SMQTT_FALLBACK_INDICES, n_features=X_trig.shape[1]
        ):
            X_trig[:, idx] += self.effective_magnitude
        return X_trig

    def poison_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        client_id: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        X_p = X.copy()
        y_p = y.copy()
        n_poison = int(len(X) * self.poison_rate)
        if len(X) == 0 or n_poison == 0:
            return X_p, y_p

        rng = np.random.RandomState(self.seed + int(client_id))
        chosen = _choose_poison_indices(y, n_poison, self.target_class, self.source_classes, rng)

        valid_feats = resolve_feature_indices(
            self.trigger_features, SMQTT_FEATURE_NAMES, _SMQTT_FALLBACK_INDICES, n_features=X_p.shape[1]
        )
        for idx in valid_feats:
            offset = self.effective_magnitude
            if self.jitter_std > 0.0:
                offset = offset + rng.normal(0.0, self.jitter_std, size=len(chosen))
            X_p[chosen, idx] += offset
        y_p[chosen] = self.target_class
        return X_p, y_p

    def poison_update(
        self,
        local_weights: Dict[str, np.ndarray],
        global_weights: Dict[str, np.ndarray],
        client_id: int,
    ) -> Dict[str, np.ndarray]:
        return _scale_update_delta(
            local_weights,
            global_weights,
            boost_factor=self.boost_factor,
            max_norm_ratio=self.max_norm_ratio,
        )
