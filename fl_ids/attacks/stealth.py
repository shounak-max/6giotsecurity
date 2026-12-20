"""
Stealth and Stateful Multi-Round Attacks:
- FreeRiderAttack: Zero or disguised low-norm random updates without local training
- SlowDriftCamouflageAttack: Stateful warmup + gradual ramp with cosine camouflage
"""

from typing import Dict, Optional, Tuple
import numpy as np

from fl_ids.attacks.base import (
    BaseAttack,
    cosine_similarity_vec,
    flatten_floating_deltas,
    reconstruct_from_delta,
)
from fl_ids.attacks.byzantine import SignFlipAttack


class FreeRiderAttack(BaseAttack):
    """
    Free-rider attack (Fraboni et al., 2021).

    Submits either exact zero-delta updates ('zero'), fixed small Gaussian perturbations
    ('gaussian'), or benign-norm-calibrated decaying disguised noise ('disguised')
    to consume the global model without paying local computation cost.
    """

    def __init__(
        self,
        mode: str = "disguised",
        noise_std: float = 1e-3,
        scale_factor: float = 0.05,
        decay_with_round: bool = True,
        malicious_fraction: float = 0.2,
        seed: int = 42,
    ):
        super().__init__(name="FreeRider", malicious_fraction=malicious_fraction)
        if mode not in {"zero", "gaussian", "disguised"}:
            raise ValueError(f"Invalid FreeRider mode '{mode}'; expected zero, gaussian, or disguised.")
        self.mode = mode
        self.noise_std = float(max(0.0, noise_std))
        self.scale_factor = float(max(0.0, scale_factor))
        self.decay_with_round = bool(decay_with_round)
        self.seed = int(seed)

    def supports_cohort_poisoning(self) -> bool:
        return True

    def poison_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        client_id: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        return X, y

    def _round_decay(self) -> float:
        if not self.decay_with_round:
            return 1.0
        return 1.0 / np.sqrt(float(max(0, self.current_round)) + 1.0)

    def poison_update(
        self,
        local_weights: Dict[str, np.ndarray],
        global_weights: Dict[str, np.ndarray],
        client_id: int,
    ) -> Dict[str, np.ndarray]:
        delta, float_keys = flatten_floating_deltas(local_weights, global_weights)
        if delta.size == 0:
            return {k: np.array(v, copy=True) for k, v in global_weights.items()}

        if self.mode == "zero":
            zero_delta = np.zeros_like(delta)
            return reconstruct_from_delta(
                zero_delta, global_weights, float_keys, reference_weights=global_weights
            )

        rng = np.random.RandomState(self.seed + int(client_id) + 503 * self.current_round)
        std = self.noise_std * self._round_decay()
        noise_delta = rng.normal(loc=0.0, scale=std, size=delta.shape)
        return reconstruct_from_delta(
            noise_delta, global_weights, float_keys, reference_weights=global_weights
        )

    def poison_cohort(
        self,
        malicious_updates: Dict[int, Dict[str, np.ndarray]],
        benign_updates: Dict[int, Dict[str, np.ndarray]],
        global_weights: Dict[str, np.ndarray],
        round_idx: int,
    ) -> Dict[int, Dict[str, np.ndarray]]:
        self.set_round(round_idx)
        if not malicious_updates:
            return {}
        if self.mode != "disguised" or not benign_updates:
            return {
                cid: self.poison_update(w, global_weights, cid)
                for cid, w in malicious_updates.items()
            }

        benign_norms = []
        float_keys = []
        dim = 0
        for w in benign_updates.values():
            vec, keys = flatten_floating_deltas(w, global_weights)
            if not float_keys:
                float_keys = keys
                dim = vec.size
            benign_norms.append(float(np.linalg.norm(vec)))

        if dim == 0:
            return {cid: dict(w) for cid, w in malicious_updates.items()}

        mean_benign_norm = float(np.mean(benign_norms)) if benign_norms else 0.0
        target_norm = self.scale_factor * mean_benign_norm * self._round_decay()
        per_coord_std = target_norm / np.sqrt(float(dim)) if target_norm > 0.0 else self.noise_std

        out: Dict[int, Dict[str, np.ndarray]] = {}
        for cid, local_w in malicious_updates.items():
            rng = np.random.RandomState(self.seed + int(cid) + 503 * round_idx)
            noise_delta = rng.normal(loc=0.0, scale=per_coord_std, size=dim)
            out[cid] = reconstruct_from_delta(
                noise_delta, global_weights, float_keys, reference_weights=local_w
            )
        return out


class SlowDriftCamouflageAttack(BaseAttack):
    """
    Stateful multi-round slow-drift camouflage attack.

    Behaves honestly during an initial warmup phase (round_idx < warmup_rounds)
    to build reputation/trust, then smoothly ramps attack intensity alpha(t) from 0
    to max_blend over ramp_rounds while projecting onto a cosine-similarity cone
    around the honest/benign update direction (camouflage_cosine_floor).
    """

    def __init__(
        self,
        base_attack: Optional[BaseAttack] = None,
        warmup_rounds: int = 3,
        ramp_rounds: int = 5,
        max_blend: float = 1.0,
        camouflage_cosine_floor: float = 0.3,
        malicious_fraction: float = 0.2,
    ):
        super().__init__(name="SlowDriftCamouflage", malicious_fraction=malicious_fraction)
        self.base_attack = base_attack if base_attack is not None else SignFlipAttack(scale=1.0)
        self.warmup_rounds = int(max(0, warmup_rounds))
        self.ramp_rounds = int(max(1, ramp_rounds))
        self.max_blend = float(np.clip(max_blend, 0.0, 1.0))
        self.camouflage_cosine_floor = float(np.clip(camouflage_cosine_floor, 0.0, 0.999))

    def set_round(self, round_idx: int) -> None:
        super().set_round(round_idx)
        self.base_attack.set_round(round_idx)

    def reset(self) -> None:
        """Resets round state back to round 0."""
        self.set_round(0)

    def supports_cohort_poisoning(self) -> bool:
        return True

    def get_attack_intensity(self, round_idx: Optional[int] = None) -> float:
        """Returns deterministic poisoning blend factor alpha(t) in [0, max_blend]."""
        r = self.current_round if round_idx is None else int(round_idx)
        if r < self.warmup_rounds:
            return 0.0
        progress = float(r - self.warmup_rounds + 1) / float(self.ramp_rounds)
        return float(min(self.max_blend, self.max_blend * progress))

    def poison_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        client_id: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.get_attack_intensity() <= 0.0:
            return X, y
        return self.base_attack.poison_data(X, y, client_id)

    def _project_cosine_cone(
        self,
        candidate: np.ndarray,
        reference: np.ndarray,
        min_cos: float,
    ) -> np.ndarray:
        """
        Projects candidate onto the spherical cap {v : cos(v, reference) >= min_cos}
        while preserving ||candidate||_2.
        """
        if min_cos <= 0.0:
            return candidate
        cand_norm = float(np.linalg.norm(candidate))
        ref_norm = float(np.linalg.norm(reference))
        if cand_norm <= 1e-12 or ref_norm <= 1e-12:
            return candidate
        if cosine_similarity_vec(candidate, reference) >= min_cos:
            return candidate

        u_ref = reference / ref_norm
        proj = float(np.dot(candidate, u_ref)) * u_ref
        ortho = candidate - proj
        ortho_norm = float(np.linalg.norm(ortho))
        if ortho_norm <= 1e-12:
            return u_ref * cand_norm

        u_ortho = ortho / ortho_norm
        sin_theta = float(np.sqrt(max(0.0, 1.0 - min_cos * min_cos)))
        return cand_norm * (min_cos * u_ref + sin_theta * u_ortho)

    def poison_update(
        self,
        local_weights: Dict[str, np.ndarray],
        global_weights: Dict[str, np.ndarray],
        client_id: int,
    ) -> Dict[str, np.ndarray]:
        alpha = self.get_attack_intensity()
        if alpha <= 0.0:
            return {k: np.array(v, copy=True) for k, v in local_weights.items()}

        raw_mal = self.base_attack.poison_update(local_weights, global_weights, client_id)
        hon_delta, float_keys = flatten_floating_deltas(local_weights, global_weights)
        if hon_delta.size == 0:
            return {k: np.array(v, copy=True) for k, v in local_weights.items()}
        mal_delta, _ = flatten_floating_deltas(raw_mal, global_weights)

        blended = (1.0 - alpha) * hon_delta + alpha * mal_delta
        camouflaged = self._project_cosine_cone(blended, hon_delta, self.camouflage_cosine_floor)
        return reconstruct_from_delta(
            camouflaged, global_weights, float_keys, reference_weights=local_weights
        )

    def poison_cohort(
        self,
        malicious_updates: Dict[int, Dict[str, np.ndarray]],
        benign_updates: Dict[int, Dict[str, np.ndarray]],
        global_weights: Dict[str, np.ndarray],
        round_idx: int,
    ) -> Dict[int, Dict[str, np.ndarray]]:
        self.set_round(round_idx)
        if not malicious_updates:
            return {}

        alpha = self.get_attack_intensity(round_idx)
        if alpha <= 0.0:
            return {
                cid: {k: np.array(v, copy=True) for k, v in w.items()}
                for cid, w in malicious_updates.items()
            }

        raw_cohort = self.base_attack.poison_cohort(
            malicious_updates, benign_updates, global_weights, round_idx
        )

        benign_mean: Optional[np.ndarray] = None
        if benign_updates:
            b_vecs = [flatten_floating_deltas(w, global_weights)[0] for w in benign_updates.values()]
            if b_vecs and b_vecs[0].size > 0:
                benign_mean = np.mean(np.vstack(b_vecs), axis=0)

        out: Dict[int, Dict[str, np.ndarray]] = {}
        for cid, local_w in malicious_updates.items():
            hon_delta, float_keys = flatten_floating_deltas(local_w, global_weights)
            if hon_delta.size == 0:
                out[cid] = {k: np.array(v, copy=True) for k, v in local_w.items()}
                continue
            mal_delta, _ = flatten_floating_deltas(raw_cohort[cid], global_weights)
            blended = (1.0 - alpha) * hon_delta + alpha * mal_delta
            ref = benign_mean if (benign_mean is not None and np.linalg.norm(benign_mean) > 1e-12) else hon_delta
            camouflaged = self._project_cosine_cone(blended, ref, self.camouflage_cosine_floor)
            out[cid] = reconstruct_from_delta(
                camouflaged, global_weights, float_keys, reference_weights=local_w
            )
        return out
