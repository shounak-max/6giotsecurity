"""Experimental Coherence-Restored Spectral-Angular Consensus (CR-SAC).

CR-SAC is a hypothesis-driven aggregation candidate, not an established
defense. It combines independent anomaly evidence with bounded rejection,
coordinate-wise dominance surgery, bounded per-layer coherence restoration,
and optional alignment-gated momentum.
"""

import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from fl_ids.defense.base import BaseAggregator


class CoherenceRestoredSpectralAngularConsensus(BaseAggregator):
    """Experimental robust aggregator with an explicit no-momentum ablation."""

    # FederatedServer uses this explicit capability declaration to avoid
    # computing and forwarding root signals that this algorithm cannot use.
    uses_root_signals = False

    def __init__(
        self,
        client_clip_norm: float = 10.0,
        anomaly_z_threshold: float = 3.0,
        max_rejection_fraction: float = 0.25,
        max_rejections: int = 2,
        atypical_min_evidence: int = 3,
        atypical_extreme_z: float = 6.0,
        dominance_mad_multiplier: float = 3.0,
        coherence_cosine_floor: float = 0.25,
        coherence_blend: float = 0.25,
        gamma_max: float = 1.25,
        enable_log_norm: bool = True,
        enable_head_body_angular: bool = True,
        enable_spectral_score: bool = True,
        enable_atypical_shield: bool = True,
        enable_dominance_surgery: bool = True,
        enable_coherence_restoration: bool = True,
        enable_momentum: bool = True,
        momentum_beta: float = 0.7,
        momentum_alignment_threshold: float = 0.2,
        temporal_beta: float = 0.7,
    ) -> None:
        super().__init__(name="CR-SAC")
        numeric = (
            client_clip_norm,
            anomaly_z_threshold,
            max_rejection_fraction,
            atypical_extreme_z,
            dominance_mad_multiplier,
            coherence_cosine_floor,
            coherence_blend,
            gamma_max,
            momentum_beta,
            momentum_alignment_threshold,
            temporal_beta,
        )
        if not all(np.isfinite(value) for value in numeric):
            raise ValueError("CR-SAC parameters must be finite")
        if client_clip_norm <= 0.0:
            raise ValueError("client_clip_norm must be positive")
        if anomaly_z_threshold <= 0.0:
            raise ValueError("anomaly_z_threshold must be positive")
        if not 0.0 <= max_rejection_fraction <= 1.0:
            raise ValueError("max_rejection_fraction must be in [0, 1]")
        if max_rejections < 0:
            raise ValueError("max_rejections must be non-negative")
        if atypical_min_evidence < 1:
            raise ValueError("atypical_min_evidence must be at least one")
        if atypical_extreme_z < anomaly_z_threshold:
            raise ValueError("atypical_extreme_z must be at least anomaly_z_threshold")
        if dominance_mad_multiplier < 0.0:
            raise ValueError("dominance_mad_multiplier must be non-negative")
        if not -1.0 <= coherence_cosine_floor <= 1.0:
            raise ValueError("coherence_cosine_floor must be in [-1, 1]")
        if not 0.0 <= coherence_blend <= 1.0:
            raise ValueError("coherence_blend must be in [0, 1]")
        if not 1.0 <= gamma_max <= 1.25:
            raise ValueError(
                "gamma_max is the final-multiplier cap and must be in [1, 1.25]"
            )
        if not 0.0 <= momentum_beta < 1.0:
            raise ValueError("momentum_beta must be in [0, 1)")
        if not -1.0 <= momentum_alignment_threshold <= 1.0:
            raise ValueError("momentum_alignment_threshold must be in [-1, 1]")
        if not 0.0 <= temporal_beta < 1.0:
            raise ValueError("temporal_beta must be in [0, 1)")

        self.client_clip_norm = float(client_clip_norm)
        self.anomaly_z_threshold = float(anomaly_z_threshold)
        self.max_rejection_fraction = float(max_rejection_fraction)
        self.max_rejections = int(max_rejections)
        self.atypical_min_evidence = int(atypical_min_evidence)
        self.atypical_extreme_z = float(atypical_extreme_z)
        self.dominance_mad_multiplier = float(dominance_mad_multiplier)
        self.coherence_cosine_floor = float(coherence_cosine_floor)
        self.coherence_blend = float(coherence_blend)
        # gamma_max caps the final layer norm multiplier, not an increment.
        self.gamma_max = float(gamma_max)
        self.enable_log_norm = bool(enable_log_norm)
        self.enable_head_body_angular = bool(enable_head_body_angular)
        self.enable_spectral_score = bool(enable_spectral_score)
        self.enable_atypical_shield = bool(enable_atypical_shield)
        self.enable_dominance_surgery = bool(enable_dominance_surgery)
        self.enable_coherence_restoration = bool(enable_coherence_restoration)
        self.enable_momentum = bool(enable_momentum)
        self.momentum_beta = float(momentum_beta)
        self.momentum_alignment_threshold = float(momentum_alignment_threshold)
        self.temporal_beta = float(temporal_beta)

        self._temporal_anomaly: Dict[Any, float] = {}
        self._momentum: Dict[str, np.ndarray] = {}
        self._current_round: Optional[int] = None

    def update_round(self, round_idx: int) -> None:
        """Record a round index without clearing client history."""
        self._current_round = int(round_idx)

    def reset_state(self) -> None:
        """Clear temporal anomaly history and optional layer momentum."""
        self._temporal_anomaly.clear()
        self._momentum.clear()
        self._current_round = None

    @staticmethod
    def _ordered_ids(client_ids: Sequence[Any]) -> List[Any]:
        return sorted(client_ids, key=lambda value: (type(value).__name__, repr(value)))

    @staticmethod
    def _float_keys(global_weights: Mapping[str, np.ndarray]) -> List[str]:
        return [
            key
            for key, value in global_weights.items()
            if np.issubdtype(np.asarray(value).dtype, np.floating)
        ]

    @staticmethod
    def _robust_upper_z(values: np.ndarray) -> np.ndarray:
        """Positive robust deviations using a scale floor for zero-MAD cohorts."""
        if values.size == 0:
            return np.zeros(0, dtype=np.float64)
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        scale = max(1.4826 * mad, 0.05 * abs(median), 0.05)
        return np.maximum(0.0, (values - median) / scale)

    @staticmethod
    def _cosine(left: np.ndarray, right: np.ndarray) -> float:
        left_norm = float(np.linalg.norm(left))
        right_norm = float(np.linalg.norm(right))
        if left_norm <= 1e-12 and right_norm <= 1e-12:
            return 1.0
        if left_norm <= 1e-12 or right_norm <= 1e-12:
            return 0.0
        return float(
            np.clip(np.dot(left, right) / (left_norm * right_norm), -1.0, 1.0)
        )

    @staticmethod
    def _head_keys(float_keys: Sequence[str]) -> Set[str]:
        markers = ("classifier", "head", "fc_out", "fc3", "output", "out.")
        matches = {key for key in float_keys if any(m in key.lower() for m in markers)}
        if matches:
            return matches
        return {float_keys[-1]} if float_keys else set()

    @staticmethod
    def _spectral_scores(matrix: np.ndarray) -> np.ndarray:
        """Absolute leading-PC scores from the centered residual Gram matrix."""
        n_clients = matrix.shape[0]
        if n_clients < 2 or matrix.shape[1] == 0:
            return np.zeros(n_clients, dtype=np.float64)
        center = np.median(matrix, axis=0)
        residuals = matrix - center[None, :]
        gram = residuals @ residuals.T
        if not np.all(np.isfinite(gram)):
            return np.zeros(n_clients, dtype=np.float64)
        eig_values, eig_vectors = np.linalg.eigh(gram)
        leading_index = int(np.argmax(eig_values))
        leading_value = max(0.0, float(eig_values[leading_index]))
        if leading_value <= 1e-12:
            return np.zeros(n_clients, dtype=np.float64)
        # Since G = R R^T, this is the per-client magnitude on its leading
        # residual-Gram eigen-direction, normalized to the leading eigenvalue.
        return np.abs(eig_vectors[:, leading_index]) * np.sqrt(leading_value)

    def _restore_layer_coherence(
        self,
        layer_delta: np.ndarray,
        reference_delta: np.ndarray,
    ) -> Tuple[np.ndarray, float, bool]:
        """Blend toward the cohort-median direction and cap final norm multiplier."""
        before_norm = float(np.linalg.norm(layer_delta))
        ref_norm = float(np.linalg.norm(reference_delta))
        if before_norm <= 1e-12 or ref_norm <= 1e-12:
            return layer_delta, 1.0, False
        cosine = self._cosine(layer_delta, reference_delta)
        if cosine >= self.coherence_cosine_floor:
            return layer_delta, 1.0, False

        proposal = (
            (1.0 - self.coherence_blend) * layer_delta
            + self.coherence_blend * reference_delta
        )
        proposal_norm = float(np.linalg.norm(proposal))
        norm_cap = self.gamma_max * before_norm
        if proposal_norm > norm_cap and proposal_norm > 1e-12:
            proposal = proposal * (norm_cap / proposal_norm)
            proposal_norm = norm_cap
        multiplier = float(proposal_norm / before_norm)
        # Guard against round-off making a reported final multiplier exceed the
        # configured strict cap.
        if multiplier > self.gamma_max:
            proposal *= self.gamma_max / multiplier
            multiplier = self.gamma_max
        return proposal, multiplier, True

    def aggregate(
        self,
        client_updates: Dict[Any, Dict[str, np.ndarray]],
        global_weights: Dict[str, np.ndarray],
        client_sample_counts: Optional[Dict[Any, int]] = None,
        server_root_grad: Optional[Dict[str, np.ndarray]] = None,
        server_root_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        class_conditional_grads: Optional[Dict[int, np.ndarray]] = None,
        atypical_client_ids: Optional[Sequence[Any]] = None,
        round_idx: Optional[int] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Validate, score, optionally reject, and aggregate available client updates.

        Client sample counts weight accepted updates. Root-gradient/data inputs and
        class-conditional gradients have no defined role in CR-SAC and are
        deprecated here; use a root-aware defense when those signals are needed.
        """
        unsupported_inputs = [
            name
            for name, value in (
                ("server_root_grad", server_root_grad),
                ("server_root_data", server_root_data),
                ("class_conditional_grads", class_conditional_grads),
            )
            if value is not None
        ]
        if unsupported_inputs:
            warnings.warn(
                "CR-SAC does not use optional input(s): "
                f"{', '.join(unsupported_inputs)}; their semantics are unsupported "
                "and these inputs are deprecated for this aggregator.",
                DeprecationWarning,
                stacklevel=2,
            )
        if round_idx is not None:
            self.update_round(round_idx)

        output = {
            key: np.asarray(value).copy() for key, value in global_weights.items()
        }
        float_keys = self._float_keys(global_weights)
        if any(not np.all(np.isfinite(np.asarray(global_weights[key]))) for key in float_keys):
            raise ValueError("global floating-point weights must be finite")

        client_ids = self._ordered_ids(list(client_updates))
        if not client_ids or not float_keys:
            return output, {
                "cohort_status": "empty" if not client_ids else "no_float_parameters",
                "accepted_clients": [],
                "rejected_clients": [],
                "flagged_clients": [],
                "invalid_clients": [],
                "trust_scores": {},
                "available_client_ids": client_ids,
                "cr_sac": {
                    "round_idx": self._current_round,
                    "rejection_limit": 0,
                    "rejected_for_anomaly": [],
                    "rejected_for_invalid_update": [],
                    "anomaly_scores": {},
                    "stage_flags": self._stage_flags(),
                    "gamma_max_final_multiplier": self.gamma_max,
                    "unsupported_inputs": unsupported_inputs,
                },
            }

        shapes = {key: np.asarray(global_weights[key]).shape for key in float_keys}
        global_flat = np.concatenate(
            [np.asarray(global_weights[key], dtype=np.float64).reshape(-1) for key in float_keys]
        )
        valid_deltas: Dict[Any, np.ndarray] = {}
        invalid_reasons: Dict[Any, str] = {}
        for cid in client_ids:
            update = client_updates[cid]
            if not isinstance(update, Mapping):
                invalid_reasons[cid] = "malformed_mapping"
                continue
            parts: List[np.ndarray] = []
            reason: Optional[str] = None
            for key in float_keys:
                if key not in update:
                    reason = "missing_float_tensor"
                    break
                try:
                    value = np.asarray(update[key])
                except (TypeError, ValueError):
                    reason = "malformed_tensor"
                    break
                if value.shape != shapes[key]:
                    reason = "shape_mismatch"
                    break
                if not np.issubdtype(value.dtype, np.floating):
                    reason = "non_float_client_tensor"
                    break
                if not np.all(np.isfinite(value)):
                    reason = "non_finite_update"
                    break
                parts.append(value.astype(np.float64, copy=False).reshape(-1))
            if reason:
                invalid_reasons[cid] = reason
                continue
            delta = np.concatenate(parts) - global_flat
            if not np.all(np.isfinite(delta)):
                invalid_reasons[cid] = "non_finite_delta"
                continue
            delta_norm = float(np.linalg.norm(delta))
            if delta_norm > self.client_clip_norm:
                delta *= self.client_clip_norm / delta_norm
            valid_deltas[cid] = delta

        valid_ids = [cid for cid in client_ids if cid in valid_deltas]
        if not valid_ids:
            return output, {
                "cohort_status": "no_valid_updates",
                "accepted_clients": [],
                "rejected_clients": client_ids,
                "flagged_clients": client_ids,
                "invalid_clients": client_ids,
                "rejection_reasons": invalid_reasons,
                "trust_scores": {cid: 0.0 for cid in client_ids},
                "available_client_ids": client_ids,
                "cr_sac": {
                    "round_idx": self._current_round,
                    "rejection_limit": 0,
                    "rejected_for_anomaly": [],
                    "rejected_for_invalid_update": client_ids,
                    "anomaly_scores": {},
                    "stage_flags": self._stage_flags(),
                    "gamma_max_final_multiplier": self.gamma_max,
                    "unsupported_inputs": unsupported_inputs,
                },
            }

        matrix = np.stack([valid_deltas[cid] for cid in valid_ids])
        diagnostics: Dict[Any, Dict[str, Any]] = {
            cid: {"invalid_update": invalid_reasons[cid]} for cid in invalid_reasons
        }
        stage_scores: Dict[str, Dict[Any, float]] = {}
        if self.enable_log_norm:
            log_norms = np.log1p(
                np.asarray([np.linalg.norm(valid_deltas[cid]) for cid in valid_ids], dtype=np.float64)
            )
            z = self._robust_upper_z(log_norms)
            stage_scores["log_norm_z"] = dict(zip(valid_ids, z.tolist()))

        if self.enable_head_body_angular:
            head_keys = self._head_keys(float_keys)
            offset = 0
            head_indices: List[int] = []
            body_indices: List[int] = []
            for key in float_keys:
                count = int(np.asarray(global_weights[key]).size)
                selected = head_indices if key in head_keys else body_indices
                selected.extend(range(offset, offset + count))
                offset += count
            centered_median = np.median(matrix, axis=0)
            for part_name, indices in (("head", head_indices), ("body", body_indices)):
                if not indices:
                    continue
                ref = centered_median[indices]
                angle_distances = np.asarray(
                    [
                        1.0 - self._cosine(matrix[row, indices], ref)
                        for row in range(len(valid_ids))
                    ],
                    dtype=np.float64,
                )
                z = self._robust_upper_z(angle_distances)
                stage_scores[f"{part_name}_angular_z"] = dict(zip(valid_ids, z.tolist()))

        if self.enable_spectral_score:
            spectral = self._spectral_scores(matrix)
            z = self._robust_upper_z(spectral)
            stage_scores["spectral_gram_z"] = dict(zip(valid_ids, z.tolist()))

        enabled_stage_names = list(stage_scores)
        anomalous_candidates: List[Tuple[Any, float, int]] = []
        flagged_clients: Set[Any] = set(invalid_reasons)
        atypical_set = set(atypical_client_ids or [])
        shielded_clients: List[Any] = []
        for cid in valid_ids:
            per_stage = {
                name: float(stage_scores[name][cid]) for name in enabled_stage_names
            }
            evidence = sum(
                value >= self.anomaly_z_threshold for value in per_stage.values()
            )
            max_z = max(per_stage.values(), default=0.0)
            instant = 1.0 if evidence > 0 else 0.0
            previous = self._temporal_anomaly.get(cid, 0.0)
            temporal = float(self.temporal_beta * previous + (1.0 - self.temporal_beta) * instant)
            self._temporal_anomaly[cid] = temporal
            has_anomaly_evidence = evidence >= 2 or (
                len(enabled_stage_names) >= 2 and evidence >= 1 and temporal >= 0.5
            )
            anomaly_detected = bool(has_anomaly_evidence)
            rejection_eligible = anomaly_detected
            is_atypical = cid in atypical_set and self.enable_atypical_shield
            if is_atypical and anomaly_detected:
                if evidence < self.atypical_min_evidence and max_z < self.atypical_extreme_z:
                    rejection_eligible = False
                    shielded_clients.append(cid)
            if anomaly_detected:
                flagged_clients.add(cid)
            if rejection_eligible:
                anomalous_candidates.append((cid, float(sum(per_stage.values())), evidence))
            diagnostics[cid] = {
                **per_stage,
                "anomaly_evidence_count": int(evidence),
                "temporal_anomaly_score": temporal,
                "atypical_client": bool(is_atypical),
                "anomaly_flagged": anomaly_detected,
                "rejection_eligible": rejection_eligible,
            }

        max_reject_count = min(
            self.max_rejections,
            int(np.floor(self.max_rejection_fraction * len(valid_ids))),
        )
        anomalous_candidates.sort(key=lambda item: (-item[1], -item[2], repr(item[0])))
        rejected_for_anomaly = [
            cid for cid, _score, _evidence in anomalous_candidates[:max_reject_count]
        ]
        rejected_set = set(rejected_for_anomaly) | set(invalid_reasons)
        accepted_ids = [cid for cid in valid_ids if cid not in rejected_set]

        # The rejection cap is applied only to anomaly-driven exclusions;
        # malformed/non-finite updates are always rejected as invalid inputs.
        if not accepted_ids:
            return output, {
                "cohort_status": "all_updates_rejected",
                "accepted_clients": [],
                "rejected_clients": self._ordered_ids(list(rejected_set)),
                "flagged_clients": self._ordered_ids(list(flagged_clients)),
                "invalid_clients": self._ordered_ids(list(invalid_reasons)),
                "rejection_reasons": invalid_reasons,
                "trust_scores": {cid: 0.0 for cid in client_ids},
                "diagnostics": diagnostics,
                "available_client_ids": client_ids,
                "cr_sac": {
                    "round_idx": self._current_round,
                    "rejection_limit": max_reject_count,
                    "rejected_for_anomaly": rejected_for_anomaly,
                    "rejected_for_invalid_update": self._ordered_ids(list(invalid_reasons)),
                    "anomaly_scores": {
                        cid: float(sum(entry.get(name, 0.0) for name in enabled_stage_names))
                        for cid, entry in diagnostics.items()
                    },
                    "stage_flags": self._stage_flags(),
                    "gamma_max_final_multiplier": self.gamma_max,
                    "unsupported_inputs": unsupported_inputs,
                },
            }

        accepted_matrix = np.stack([valid_deltas[cid] for cid in accepted_ids])
        coordinate_median = np.median(accepted_matrix, axis=0)
        adjusted_deltas: Dict[Any, np.ndarray] = {}
        surgery_count = 0
        if self.enable_dominance_surgery and len(accepted_ids) > 1:
            coordinate_mad = np.median(
                np.abs(accepted_matrix - coordinate_median[None, :]), axis=0
            )
            scale = np.maximum(1.4826 * coordinate_mad, 1e-8)
            bound = self.dominance_mad_multiplier * scale
            for row, cid in enumerate(accepted_ids):
                delta = accepted_matrix[row].copy()
                deviation = delta - coordinate_median
                clipped = np.clip(deviation, -bound, bound)
                surgery_count += int(np.count_nonzero(clipped != deviation))
                adjusted_deltas[cid] = coordinate_median + clipped
        else:
            adjusted_deltas = {
                cid: valid_deltas[cid].copy() for cid in accepted_ids
            }

        if client_sample_counts is None:
            sample_weights = np.full(
                len(accepted_ids), 1.0 / len(accepted_ids), dtype=np.float64
            )
        else:
            accepted_sample_counts: List[int] = []
            for cid in accepted_ids:
                if cid not in client_sample_counts:
                    raise ValueError(
                        f"client_sample_counts missing accepted client {cid!r}"
                    )
                count = client_sample_counts[cid]
                if (
                    isinstance(count, (bool, np.bool_))
                    or not isinstance(count, (int, np.integer))
                    or count < 0
                ):
                    raise ValueError(
                        "client_sample_counts values must be non-negative integers"
                    )
                accepted_sample_counts.append(int(count))
            total_sample_count = sum(accepted_sample_counts)
            if total_sample_count <= 0:
                raise ValueError(
                    "accepted clients must have a positive total sample count"
                )
            sample_weights = np.asarray(
                accepted_sample_counts, dtype=np.float64
            ) / total_sample_count

        # Sample counts weight contributions to the final update. The anomaly
        # scoring and robust cohort statistics above remain client-wise.
        aggregate_delta = np.average(
            np.stack([adjusted_deltas[cid] for cid in accepted_ids]),
            axis=0,
            weights=sample_weights,
        )
        layer_multipliers: Dict[str, float] = {}
        coherence_restored_layers: List[str] = []
        if self.enable_coherence_restoration:
            offset = 0
            for key in float_keys:
                size = int(np.asarray(global_weights[key]).size)
                layer = aggregate_delta[offset : offset + size]
                reference = coordinate_median[offset : offset + size]
                restored, multiplier, changed = self._restore_layer_coherence(
                    layer, reference
                )
                aggregate_delta[offset : offset + size] = restored
                layer_multipliers[key] = float(multiplier)
                if changed:
                    coherence_restored_layers.append(key)
                offset += size

        momentum_alignments: Dict[str, Optional[float]] = {}
        if self.enable_momentum:
            offset = 0
            for key in float_keys:
                size = int(np.asarray(global_weights[key]).size)
                current = aggregate_delta[offset : offset + size].copy()
                previous = self._momentum.get(key)
                if previous is None or previous.shape != current.shape:
                    aligned = current
                    alignment: Optional[float] = None
                else:
                    alignment = self._cosine(current, previous)
                    if alignment >= self.momentum_alignment_threshold:
                        aligned = (
                            (1.0 - self.momentum_beta) * current
                            + self.momentum_beta * previous
                        )
                    else:
                        aligned = current
                aggregate_delta[offset : offset + size] = aligned
                self._momentum[key] = aligned.copy()
                momentum_alignments[key] = alignment
                offset += size
        else:
            self._momentum.clear()

        offset = 0
        for key in float_keys:
            value = np.asarray(global_weights[key])
            size = int(value.size)
            layer_delta = aggregate_delta[offset : offset + size].reshape(value.shape)
            output[key] = (value.astype(np.float64) + layer_delta).astype(value.dtype)
            offset += size

        accepted_set = set(accepted_ids)
        trust_scores = {
            cid: (1.0 if cid in accepted_set else 0.0) for cid in client_ids
        }
        anomaly_score_map = {
            cid: float(
                sum(
                    stage_scores[name].get(cid, 0.0)
                    for name in enabled_stage_names
                )
            )
            for cid in valid_ids
        }
        metadata = {
            "cohort_status": "aggregated",
            "accepted_clients": accepted_ids,
            "rejected_clients": self._ordered_ids(list(rejected_set)),
            "flagged_clients": self._ordered_ids(list(flagged_clients)),
            "invalid_clients": self._ordered_ids(list(invalid_reasons)),
            "rejection_reasons": invalid_reasons,
            "trust_scores": trust_scores,
            "diagnostics": diagnostics,
            "available_client_ids": client_ids,
            "cr_sac": {
                "round_idx": self._current_round,
                "rejection_limit": int(max_reject_count),
                "rejected_for_anomaly": rejected_for_anomaly,
                "rejected_for_invalid_update": self._ordered_ids(list(invalid_reasons)),
                "atypical_shielded_clients": self._ordered_ids(shielded_clients),
                "anomaly_scores": anomaly_score_map,
                "stage_flags": self._stage_flags(),
                "surgery_coordinate_count": int(surgery_count),
                "coherence_restored_layers": coherence_restored_layers,
                "layer_restoration_multipliers": layer_multipliers,
                "gamma_max_final_multiplier": self.gamma_max,
                "momentum_enabled": self.enable_momentum,
                "momentum_alignment": momentum_alignments,
                "aggregation_weights": {
                    cid: float(weight)
                    for cid, weight in zip(accepted_ids, sample_weights)
                },
                "unsupported_inputs": unsupported_inputs,
                "temporal_anomaly_scores": {
                    cid: float(self._temporal_anomaly[cid]) for cid in valid_ids
                },
            },
        }
        return output, metadata

    def _stage_flags(self) -> Dict[str, bool]:
        """Return the active stage switches for per-round reproducibility."""
        return {
            "log_norm_mad": self.enable_log_norm,
            "head_body_angular": self.enable_head_body_angular,
            "centered_residual_gram_spectral": self.enable_spectral_score,
            "atypical_honest_shield": self.enable_atypical_shield,
            "coordinate_dominance_surgery": self.enable_dominance_surgery,
            "per_layer_coherence_restoration": self.enable_coherence_restoration,
            "alignment_gated_momentum": self.enable_momentum,
        }


class CoherenceRestoredSpectralAngularConsensusNoMomentum(
    CoherenceRestoredSpectralAngularConsensus
):
    """CR-SAC ablation with alignment-gated momentum forcibly disabled."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.pop("enable_momentum", None)
        super().__init__(enable_momentum=False, **kwargs)
        self.name = "CR-SAC no momentum"
