"""
Coordinated Cohort Byzantine and Collusion Attacks:
- ALIEAttack: A Little Is Enough (Baruch et al., NeurIPS 2019)
- IPMAttack: Inner Product Manipulation (Xie et al., UAI 2020)
- MinMaxAttack: Distance-constrained Max-Deviation (Shejwalkar & Houmansadr, NDSS 2021)
- MinSumAttack: Sum-of-Squared-Distances-constrained Attack (Shejwalkar & Houmansadr, NDSS 2021)
- SybilCollusionAttack: Coordinated Sybil Cohort Collusion with Controlled Jitter
"""

from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

from fl_ids.attacks.base import (
    BaseAttack,
    flatten_floating_deltas,
    reconstruct_from_delta,
)


def _norm_ppf(p: float) -> float:
    """
    Inverse standard normal CDF Phi^{-1}(p).
    Uses scipy.stats.norm.ppf when available, with Acklam's rational fallback.
    """
    p_clipped = float(np.clip(p, 1e-12, 1.0 - 1e-12))
    try:
        from scipy.stats import norm
        return float(norm.ppf(p_clipped))
    except Exception:
        # Peter J. Acklam's rational approximation (max relative error < 1.15e-9)
        a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
             1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
        b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
             6.680131188771972e01, -1.328068155288572e01]
        c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
             -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
        d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
             3.754408661907416e00]
        p_low = 0.02425
        p_high = 1.0 - p_low
        if p_clipped < p_low:
            q = np.sqrt(-2.0 * np.log(p_clipped))
            num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
            return float(num / den)
        if p_clipped > p_high:
            q = np.sqrt(-2.0 * np.log(1.0 - p_clipped))
            num = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
            return float(num / den)
        q = p_clipped - 0.5
        r = q * q
        num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        den = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        return float(num / den)


def _stack_cohort_deltas(
    updates: Dict[int, Dict[str, np.ndarray]],
    global_weights: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, List[int], List[str]]:
    """Stacks flattened parameter deltas for a cohort of clients into shape (M, D)."""
    cids = sorted(updates.keys())
    if not cids:
        return np.zeros((0, 0), dtype=np.float64), [], []
    vecs: List[np.ndarray] = []
    float_keys: List[str] = []
    for cid in cids:
        vec, keys = flatten_floating_deltas(updates[cid], global_weights)
        if not float_keys:
            float_keys = keys
        vecs.append(vec)
    return np.vstack(vecs), cids, float_keys


class ALIEAttack(BaseAttack):
    """
    A Little Is Enough (ALIE) coordinated Byzantine attack (Baruch et al., NeurIPS 2019).

    Estimates coordinate-wise mean mu and std sigma across benign updates and crafts
    malicious updates within mu +/- z_max * sigma so they evade coordinate-wise
    median/trimmed-mean filters while corrupting aggregate convergence:
        Delta_mal = mu + (z_max * scale) * dir * sigma
    """

    def __init__(
        self,
        z_max: Optional[float] = None,
        scale: float = 1.0,
        op_mode: str = "oppose_mean",
        malicious_fraction: float = 0.2,
        seed: int = 42,
    ):
        super().__init__(name="ALIE", malicious_fraction=malicious_fraction)
        if op_mode not in {"oppose_mean", "negative", "positive"}:
            raise ValueError(f"Invalid op_mode '{op_mode}'; expected oppose_mean, negative, or positive.")
        self.z_max = z_max
        self.scale = float(scale)
        self.op_mode = op_mode
        self.seed = int(seed)

    def supports_cohort_poisoning(self) -> bool:
        return True

    def compute_z_max(self, n_total: int, n_malicious: int) -> float:
        """Computes z_max dynamically from active cohort sizes without hardcoding f."""
        if self.z_max is not None:
            return float(self.z_max)
        n_benign = max(1, n_total - n_malicious)
        if n_benign <= 1:
            return 1.5
        s = max(1, (n_total // 2) + 1 - n_malicious)
        p = (n_benign - s) / float(n_benign)
        if p <= 0.5:
            p = 0.55
        return float(max(0.25, _norm_ppf(p)))

    def poison_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        client_id: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        return X, y

    def poison_update(
        self,
        local_weights: Dict[str, np.ndarray],
        global_weights: Dict[str, np.ndarray],
        client_id: int,
    ) -> Dict[str, np.ndarray]:
        """Single-client fallback when benign cohort updates are unavailable."""
        delta, float_keys = flatten_floating_deltas(local_weights, global_weights)
        if delta.size == 0:
            return {k: np.array(v, copy=True) for k, v in local_weights.items()}
        z = float(self.z_max) if self.z_max is not None else 1.5
        sigma = float(np.std(delta))
        if sigma < 1e-12:
            sigma = max(float(np.mean(np.abs(delta))) * 0.1, 1e-6)
        direction = np.where(delta >= 0.0, -1.0, 1.0) if self.op_mode == "oppose_mean" else -1.0
        mal_delta = delta + (z * self.scale) * direction * sigma
        return reconstruct_from_delta(mal_delta, global_weights, float_keys, reference_weights=local_weights)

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
        if not benign_updates:
            return {
                cid: self.poison_update(w, global_weights, cid)
                for cid, w in malicious_updates.items()
            }

        benign_mat, _, float_keys = _stack_cohort_deltas(benign_updates, global_weights)
        if benign_mat.shape[1] == 0:
            return {cid: dict(w) for cid, w in malicious_updates.items()}

        mu = np.mean(benign_mat, axis=0)
        sigma = np.std(benign_mat, axis=0)
        if benign_mat.shape[0] == 1 or np.all(sigma < 1e-12):
            sigma = np.maximum(np.abs(mu) * 0.1, 1e-6)

        n_total = len(benign_updates) + len(malicious_updates)
        z = self.compute_z_max(n_total=n_total, n_malicious=len(malicious_updates))

        if self.op_mode == "oppose_mean":
            direction = np.where(mu >= 0.0, -1.0, 1.0)
        elif self.op_mode == "negative":
            direction = -np.ones_like(mu)
        else:
            direction = np.ones_like(mu)

        mal_delta = mu + (z * self.scale) * direction * sigma
        return {
            cid: reconstruct_from_delta(
                mal_delta, global_weights, float_keys, reference_weights=local_w
            )
            for cid, local_w in malicious_updates.items()
        }


class IPMAttack(BaseAttack):
    """
    Inner Product Manipulation (IPM) attack (Xie et al., UAI 2020).

    Sets each malicious update to -epsilon * mean(Delta_benign) so the inner product
    with the true gradient direction is maximally negative while staying collinear
    with the benign subspace axis.
    """

    def __init__(
        self,
        epsilon: float = 0.5,
        jitter_std: float = 0.0,
        malicious_fraction: float = 0.2,
        seed: int = 42,
    ):
        super().__init__(name="IPM", malicious_fraction=malicious_fraction)
        if epsilon < 0.0:
            raise ValueError(f"epsilon must be non-negative, got {epsilon}")
        self.epsilon = float(epsilon)
        self.jitter_std = float(max(0.0, jitter_std))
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

    def poison_update(
        self,
        local_weights: Dict[str, np.ndarray],
        global_weights: Dict[str, np.ndarray],
        client_id: int,
    ) -> Dict[str, np.ndarray]:
        delta, float_keys = flatten_floating_deltas(local_weights, global_weights)
        if delta.size == 0:
            return {k: np.array(v, copy=True) for k, v in local_weights.items()}
        mal_delta = -self.epsilon * delta
        return reconstruct_from_delta(mal_delta, global_weights, float_keys, reference_weights=local_weights)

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
        if not benign_updates:
            return {
                cid: self.poison_update(w, global_weights, cid)
                for cid, w in malicious_updates.items()
            }

        benign_mat, _, float_keys = _stack_cohort_deltas(benign_updates, global_weights)
        if benign_mat.shape[1] == 0:
            return {cid: dict(w) for cid, w in malicious_updates.items()}

        mean_benign = np.mean(benign_mat, axis=0)
        base_mal_delta = -self.epsilon * mean_benign
        base_norm = float(np.linalg.norm(base_mal_delta))

        result: Dict[int, Dict[str, np.ndarray]] = {}
        for cid, local_w in malicious_updates.items():
            delta_c = base_mal_delta
            if self.jitter_std > 0.0 and base_norm > 1e-12:
                rng = np.random.RandomState(self.seed + int(cid) + 997 * round_idx)
                noise = rng.normal(0.0, self.jitter_std * base_norm / np.sqrt(base_mal_delta.size), size=base_mal_delta.shape)
                delta_c = base_mal_delta + noise
            result[cid] = reconstruct_from_delta(
                delta_c, global_weights, float_keys, reference_weights=local_w
            )
        return result


class _OptimizationByzantineAttack(BaseAttack):
    """
    Shared optimization scaffold for Min-Max and Min-Sum Byzantine attacks
    (Shejwalkar & Houmansadr, NDSS 2021):
        Delta_mal(gamma) = mean_benign + gamma * perturbation_dir
    where gamma >= 0 is maximized via expansion + bisection under a benign geometry bound.
    """

    def __init__(
        self,
        name: str,
        perturbation_type: str = "uv",
        gamma_init: float = 10.0,
        max_iters: int = 35,
        tol: float = 1e-4,
        malicious_fraction: float = 0.2,
    ):
        super().__init__(name=name, malicious_fraction=malicious_fraction)
        if perturbation_type not in {"uv", "std", "sign"}:
            raise ValueError(f"Invalid perturbation_type '{perturbation_type}'; expected uv, std, or sign.")
        self.perturbation_type = perturbation_type
        self.gamma_init = float(max(1e-3, gamma_init))
        self.max_iters = int(max(5, max_iters))
        self.tol = float(max(1e-9, tol))
        self.last_gamma: float = 0.0

    def supports_cohort_poisoning(self) -> bool:
        return True

    def poison_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        client_id: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        return X, y

    def poison_update(
        self,
        local_weights: Dict[str, np.ndarray],
        global_weights: Dict[str, np.ndarray],
        client_id: int,
    ) -> Dict[str, np.ndarray]:
        """Single-client fallback reverses update direction with unit scaling."""
        delta, float_keys = flatten_floating_deltas(local_weights, global_weights)
        if delta.size == 0:
            return {k: np.array(v, copy=True) for k, v in local_weights.items()}
        return reconstruct_from_delta(-delta, global_weights, float_keys, reference_weights=local_weights)

    def _compute_perturbation_vector(self, benign_mat: np.ndarray, mean_b: np.ndarray) -> np.ndarray:
        d = mean_b.size
        if self.perturbation_type == "uv":
            norm = float(np.linalg.norm(mean_b))
            if norm > 1e-12:
                return -mean_b / norm
            return -np.ones(d, dtype=np.float64) / np.sqrt(max(1, d))
        if self.perturbation_type == "std":
            std_b = np.std(benign_mat, axis=0)
            norm = float(np.linalg.norm(std_b))
            if norm > 1e-12:
                return -std_b / norm
            mean_norm = float(np.linalg.norm(mean_b))
            return (-mean_b / mean_norm) if mean_norm > 1e-12 else (-np.ones(d) / np.sqrt(max(1, d)))
        # sign perturbation
        signs = np.where(mean_b >= 0.0, -1.0, 1.0)
        return signs / np.sqrt(max(1, d))

    def _solve_gamma(
        self,
        benign_mat: np.ndarray,
        mean_b: np.ndarray,
        pert_vec: np.ndarray,
        is_feasible: Callable[[np.ndarray], bool],
    ) -> float:
        if benign_mat.shape[0] <= 1:
            return 0.0

        low = 0.0
        high = self.gamma_init
        # Expand upper bracket until infeasible (capped to prevent runaway on degenerate inputs)
        for _ in range(20):
            cand = mean_b + high * pert_vec
            if not is_feasible(cand):
                break
            low = high
            high *= 2.0
            if high > 1e6:
                break

        # Bisection search for tightest feasible gamma
        for _ in range(self.max_iters):
            if (high - low) <= self.tol * max(1.0, low):
                break
            mid = 0.5 * (low + high)
            if is_feasible(mean_b + mid * pert_vec):
                low = mid
            else:
                high = mid
        return float(low)

    def _threshold_and_check(self, benign_mat: np.ndarray) -> Callable[[np.ndarray], bool]:
        raise NotImplementedError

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
        if not benign_updates:
            return {
                cid: self.poison_update(w, global_weights, cid)
                for cid, w in malicious_updates.items()
            }

        benign_mat, _, float_keys = _stack_cohort_deltas(benign_updates, global_weights)
        if benign_mat.shape[1] == 0:
            return {cid: dict(w) for cid, w in malicious_updates.items()}

        mean_b = np.mean(benign_mat, axis=0)
        pert_vec = self._compute_perturbation_vector(benign_mat, mean_b)
        feasible_fn = self._threshold_and_check(benign_mat)
        gamma = self._solve_gamma(benign_mat, mean_b, pert_vec, feasible_fn)
        self.last_gamma = gamma

        mal_delta = mean_b + gamma * pert_vec
        return {
            cid: reconstruct_from_delta(
                mal_delta, global_weights, float_keys, reference_weights=local_w
            )
            for cid, local_w in malicious_updates.items()
        }


class MinMaxAttack(_OptimizationByzantineAttack):
    """
    Min-Max Byzantine attack (Shejwalkar & Houmansadr, NDSS 2021).

    Maximizes gamma such that max_{i in B} ||Delta_mal - Delta_i||_2 <= max_{i,j in B} ||Delta_i - Delta_j||_2.
    """

    def __init__(
        self,
        perturbation_type: str = "uv",
        gamma_init: float = 10.0,
        max_iters: int = 35,
        tol: float = 1e-4,
        malicious_fraction: float = 0.2,
    ):
        super().__init__(
            name="MinMax",
            perturbation_type=perturbation_type,
            gamma_init=gamma_init,
            max_iters=max_iters,
            tol=tol,
            malicious_fraction=malicious_fraction,
        )

    def _threshold_and_check(self, benign_mat: np.ndarray) -> Callable[[np.ndarray], bool]:
        diff = benign_mat[:, None, :] - benign_mat[None, :, :]
        pairwise_dist_sq = np.sum(diff * diff, axis=2)
        max_benign_dist_sq = float(np.max(pairwise_dist_sq))

        def _is_feasible(cand: np.ndarray) -> bool:
            cand_diff = benign_mat - cand[None, :]
            max_cand_dist_sq = float(np.max(np.sum(cand_diff * cand_diff, axis=1)))
            return max_cand_dist_sq <= max_benign_dist_sq + 1e-12

        return _is_feasible


class MinSumAttack(_OptimizationByzantineAttack):
    """
    Min-Sum Byzantine attack (Shejwalkar & Houmansadr, NDSS 2021).

    Maximizes gamma such that sum_{i in B} ||Delta_mal - Delta_i||_2^2 <= max_{j in B} sum_{i in B} ||Delta_j - Delta_i||_2^2.
    """

    def __init__(
        self,
        perturbation_type: str = "uv",
        gamma_init: float = 10.0,
        max_iters: int = 35,
        tol: float = 1e-4,
        malicious_fraction: float = 0.2,
    ):
        super().__init__(
            name="MinSum",
            perturbation_type=perturbation_type,
            gamma_init=gamma_init,
            max_iters=max_iters,
            tol=tol,
            malicious_fraction=malicious_fraction,
        )

    def _threshold_and_check(self, benign_mat: np.ndarray) -> Callable[[np.ndarray], bool]:
        diff = benign_mat[:, None, :] - benign_mat[None, :, :]
        pairwise_dist_sq = np.sum(diff * diff, axis=2)
        max_benign_sum_sq = float(np.max(np.sum(pairwise_dist_sq, axis=1)))

        def _is_feasible(cand: np.ndarray) -> bool:
            cand_diff = benign_mat - cand[None, :]
            cand_sum_sq = float(np.sum(cand_diff * cand_diff))
            return cand_sum_sq <= max_benign_sum_sq + 1e-12

        return _is_feasible


class SybilCollusionAttack(BaseAttack):
    """
    Coordinated Sybil collusion attack.

    Multiple Sybil identities align around a common adversarial centroid direction
    with bounded norm relative to benign updates and small deterministic per-Sybil
    jitter (evading exact-duplicate detectors while preserving high cosine alignment).
    """

    def __init__(
        self,
        target_attack: Optional[BaseAttack] = None,
        mode: str = "oppose_benign",
        collusion_strength: float = 1.0,
        norm_bound_factor: float = 1.5,
        jitter_std: float = 0.01,
        target_class: int = 0,
        trigger_features: Optional[List[int]] = None,
        trigger_magnitude: float = 3.0,
        poison_rate: float = 0.5,
        malicious_fraction: float = 0.2,
        seed: int = 42,
    ):
        super().__init__(name="SybilCollusion", malicious_fraction=malicious_fraction)
        if mode not in {"oppose_benign", "amplify", "backdoor", "label_flip"}:
            raise ValueError(f"Unsupported Sybil mode '{mode}'.")
        self.target_attack = target_attack
        self.mode = mode
        self.collusion_strength = float(max(0.0, collusion_strength))
        self.norm_bound_factor = float(max(0.0, norm_bound_factor))
        self.jitter_std = float(max(0.0, jitter_std))
        self.target_class = int(target_class)
        self.trigger_features = list(trigger_features) if trigger_features is not None else [0, 1, 2]
        self.trigger_magnitude = float(trigger_magnitude)
        self.poison_rate = float(np.clip(poison_rate, 0.0, 1.0))
        self.seed = int(seed)

    def set_round(self, round_idx: int) -> None:
        super().set_round(round_idx)
        if self.target_attack is not None:
            self.target_attack.set_round(round_idx)

    def supports_cohort_poisoning(self) -> bool:
        return True

    def poison_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        client_id: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.target_attack is not None:
            return self.target_attack.poison_data(X, y, client_id)

        X_p = X.copy()
        y_p = y.copy()
        n_samples = len(X)
        if n_samples == 0:
            return X_p, y_p

        if self.mode == "label_flip":
            mask = y_p != self.target_class
            y_p[mask] = self.target_class
            return X_p, y_p

        if self.mode == "backdoor":
            n_poison = int(n_samples * self.poison_rate)
            if n_poison > 0:
                rng = np.random.RandomState(self.seed + 1009 * self.current_round + int(client_id))
                non_target = np.where(y_p != self.target_class)[0]
                pool = non_target if len(non_target) >= n_poison else np.arange(n_samples)
                chosen = rng.choice(pool, size=min(n_poison, len(pool)), replace=False)
                for f in self.trigger_features:
                    if 0 <= f < X_p.shape[1]:
                        X_p[chosen, f] += self.trigger_magnitude
                y_p[chosen] = self.target_class
            return X_p, y_p

        return X_p, y_p

    def poison_update(
        self,
        local_weights: Dict[str, np.ndarray],
        global_weights: Dict[str, np.ndarray],
        client_id: int,
    ) -> Dict[str, np.ndarray]:
        if self.target_attack is not None:
            return self.target_attack.poison_update(local_weights, global_weights, client_id)
        delta, float_keys = flatten_floating_deltas(local_weights, global_weights)
        if delta.size == 0:
            return {k: np.array(v, copy=True) for k, v in local_weights.items()}
        sign = -1.0 if self.mode == "oppose_benign" else 1.0
        mal_delta = sign * self.collusion_strength * delta
        return reconstruct_from_delta(mal_delta, global_weights, float_keys, reference_weights=local_weights)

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

        # First run any wrapped target attack on malicious updates
        if self.target_attack is not None:
            base_mal = self.target_attack.poison_cohort(
                malicious_updates, benign_updates, global_weights, round_idx
            )
        else:
            base_mal = malicious_updates

        mal_mat, _, float_keys = _stack_cohort_deltas(base_mal, global_weights)
        if mal_mat.shape[1] == 0:
            return {cid: dict(w) for cid, w in base_mal.items()}

        benign_median_norm = 0.0
        mean_benign: Optional[np.ndarray] = None
        if benign_updates:
            benign_mat, _, _ = _stack_cohort_deltas(benign_updates, global_weights)
            benign_norms = np.linalg.norm(benign_mat, axis=1)
            benign_median_norm = float(np.median(benign_norms))
            mean_benign = np.mean(benign_mat, axis=0)

        if self.mode == "oppose_benign" and mean_benign is not None:
            mb_norm = float(np.linalg.norm(mean_benign))
            if mb_norm > 1e-12:
                target_norm = self.collusion_strength * (
                    self.norm_bound_factor * benign_median_norm if benign_median_norm > 1e-12 else mb_norm
                )
                centroid = (-mean_benign / mb_norm) * target_norm
            else:
                centroid = np.zeros_like(mean_benign)
        else:
            centroid = self.collusion_strength * np.mean(mal_mat, axis=0)
            c_norm = float(np.linalg.norm(centroid))
            if self.norm_bound_factor > 0.0 and benign_median_norm > 1e-12:
                cap = self.norm_bound_factor * benign_median_norm
                if c_norm > cap and c_norm > 1e-12:
                    centroid = centroid * (cap / c_norm)

        centroid_norm = float(np.linalg.norm(centroid))
        scale_ref = centroid_norm if centroid_norm > 1e-12 else max(benign_median_norm, 1e-6)

        coordinated: Dict[int, Dict[str, np.ndarray]] = {}
        for cid, local_w in base_mal.items():
            if self.jitter_std > 0.0:
                rng = np.random.RandomState(self.seed + int(cid) + 131 * round_idx)
                jitter = rng.normal(
                    0.0,
                    self.jitter_std * scale_ref / np.sqrt(centroid.size),
                    size=centroid.shape,
                )
                delta_c = centroid + jitter
            else:
                delta_c = centroid
            coordinated[cid] = reconstruct_from_delta(
                delta_c, global_weights, float_keys, reference_weights=local_w
            )
        return coordinated
