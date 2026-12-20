"""
Multi-Objective Pareto Optimizer for Federated Defense Hyperparameter Tuning.

Provides:
1. Fast Non-Dominated Sorting (NSGA-II Pareto ranks) over arbitrary min/max objectives.
2. Hypervolume Indicator computation (exact 1D/2D/3D sweep and deterministic seeded
   quasi-Monte-Carlo estimation for >= 4 objectives) plus marginal HV contributions.
3. Knee-Point Selection on the Pareto frontier via utopia-distance minimization,
   extreme-hyperplane perpendicular distance, or marginal hypervolume contribution.
4. Candidate Grid / Random Search evaluation with optional feasibility constraints.
"""

from itertools import product
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np


DEFAULT_OBJECTIVES: Dict[str, str] = {
    "macro_f1": "max",
    "atypical_acceptance": "max",
    "detector_tpr": "max",
    "backdoor_asr": "min",
    "detector_fpr": "min",
}


_PRIVACY_MAGNITUDE_KEYS = frozenset({
    "privacy_cosine_similarity",
    "abs_privacy_cosine_similarity",
})


def _extract_metric(record: Dict[str, Any], key: str) -> float:
    """Extracts a scalar metric from top-level record keys or nested record['metrics']."""
    if key in record and record[key] is not None:
        return float(record[key])
    metrics = record.get("metrics")
    if isinstance(metrics, dict) and key in metrics and metrics[key] is not None:
        return float(metrics[key])
    if key == "abs_privacy_cosine_similarity":
        return abs(_extract_metric(record, "privacy_cosine_similarity"))
    if key == "privacy_cosine_similarity":
        if "abs_privacy_cosine_similarity" in record and record["abs_privacy_cosine_similarity"] is not None:
            return float(record["abs_privacy_cosine_similarity"])
        if isinstance(metrics, dict) and "abs_privacy_cosine_similarity" in metrics and metrics["abs_privacy_cosine_similarity"] is not None:
            return float(metrics["abs_privacy_cosine_similarity"])
    raise KeyError(f"Objective metric '{key}' not found in record.")


def _validate_objectives(objectives: Optional[Dict[str, str]]) -> Dict[str, str]:
    eff = dict(objectives) if objectives is not None else dict(DEFAULT_OBJECTIVES)
    if not eff:
        raise ValueError("objectives must be a non-empty mapping of metric -> 'min'|'max'.")
    for k, direction in eff.items():
        if direction not in ("min", "max", "abs_min", "abs_max"):
            raise ValueError(
                f"Invalid direction '{direction}' for objective '{k}'; "
                "expected 'min', 'max', 'abs_min', or 'abs_max'."
            )
    return eff


def _objective_to_min_value(val: float, key: str, direction: str) -> float:
    """Maps a scalar objective into minimization space, using abs magnitude for privacy similarity."""
    if direction == "abs_min":
        return abs(val)
    if direction == "abs_max":
        return -abs(val)
    if direction == "min":
        return abs(val) if key in _PRIVACY_MAGNITUDE_KEYS else val
    return -val


def _to_minimization_matrix(
    records: Sequence[Dict[str, Any]],
    objectives: Dict[str, str],
) -> Tuple[np.ndarray, List[int]]:
    """
    Converts records into an (N_valid, M) minimization matrix and returns valid indices.
    Records containing NaN or Inf in any objective are excluded from dominance.
    """
    obj_keys = list(objectives.keys())

    rows: List[List[float]] = []
    valid_indices: List[int] = []
    for idx, rec in enumerate(records):
        vals = [
            _objective_to_min_value(_extract_metric(rec, k), k, objectives[k])
            for k in obj_keys
        ]
        arr = np.asarray(vals, dtype=np.float64)
        if np.all(np.isfinite(arr)):
            rows.append(arr.tolist())
            valid_indices.append(idx)

    if not rows:
        return np.zeros((0, len(obj_keys)), dtype=np.float64), []
    return np.asarray(rows, dtype=np.float64), valid_indices


def _dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """Returns True iff minimization vector a dominates b (a <= b everywhere and a < b somewhere)."""
    return bool(np.all(a <= b) and np.any(a < b))


def _hypervolume_2d_min(points: np.ndarray, ref: np.ndarray) -> float:
    """Exact 2D hypervolume for minimization points strictly/weakly dominated by ref."""
    clipped = points[np.all(points < ref[None, :], axis=1)]
    if clipped.shape[0] == 0:
        return 0.0
    order = np.lexsort((clipped[:, 1], clipped[:, 0]))
    pts = clipped[order]

    nd_pts: List[np.ndarray] = []
    min_y = float(ref[1])
    for p in pts:
        if float(p[1]) < min_y:
            nd_pts.append(p)
            min_y = float(p[1])
    if not nd_pts:
        return 0.0

    nd_arr = np.asarray(nd_pts, dtype=np.float64)
    hv_exact = 0.0
    for idx in range(nd_arr.shape[0]):
        x_curr = float(nd_arr[idx, 0])
        y_curr = float(nd_arr[idx, 1])
        x_next = float(nd_arr[idx + 1, 0]) if idx + 1 < nd_arr.shape[0] else float(ref[0])
        hv_exact += max(0.0, x_next - x_curr) * max(0.0, float(ref[1]) - y_curr)
    return float(hv_exact)


def _hypervolume_min(
    points: np.ndarray,
    ref: np.ndarray,
    seed: int = 42,
    n_samples: int = 25000,
) -> float:
    """
    Computes hypervolume dominated by `points` bounded by `ref` (all minimization).
    Exact for 1D, 2D, and 3D (z-slicing); deterministic seeded Monte Carlo for >= 4D.
    """
    if points.shape[0] == 0:
        return 0.0
    valid = points[np.all(points < ref[None, :], axis=1)]
    if valid.shape[0] == 0:
        return 0.0

    m = valid.shape[1]
    if m == 1:
        return float(ref[0] - np.min(valid[:, 0]))
    if m == 2:
        return _hypervolume_2d_min(valid, ref)
    if m == 3:
        z_vals = np.unique(np.concatenate([valid[:, 2], [float(ref[2])]]))
        z_vals = np.sort(z_vals)
        hv = 0.0
        for i in range(len(z_vals) - 1):
            z_low = float(z_vals[i])
            z_high = float(z_vals[i + 1])
            dz = z_high - z_low
            if dz <= 0.0:
                continue
            active = valid[valid[:, 2] <= z_low + 1e-15][:, :2]
            if active.shape[0] > 0:
                hv += dz * _hypervolume_2d_min(active, ref[:2])
        return float(hv)

    lower = np.min(valid, axis=0)
    box_spans = ref - lower
    if np.any(box_spans <= 0.0):
        return 0.0
    box_vol = float(np.prod(box_spans))
    rng = np.random.default_rng(seed)
    samples = lower[None, :] + rng.random((n_samples, m)) * box_spans[None, :]
    dominated = np.zeros(n_samples, dtype=bool)
    for p in valid:
        dominated |= np.all(p[None, :] <= samples, axis=1)
    return float(box_vol * np.mean(dominated))


class MultiObjectiveParetoOptimizer:
    """
    Multi-objective Pareto frontier analyzer and knee-point selector for
    balancing IDS classification utility, rare-class acceptance, adversarial
    detection, backdoor robustness, 6G latency/energy, and privacy leakage.
    """

    def __init__(
        self,
        objectives: Optional[Dict[str, str]] = None,
        reference_point: Optional[Dict[str, float]] = None,
        seed: int = 42,
    ):
        self.objectives = _validate_objectives(objectives)
        self._last_objectives: Optional[Dict[str, str]] = (
            dict(self.objectives) if objectives is not None else None
        )
        self.reference_point = dict(reference_point) if reference_point is not None else None
        self.seed = int(seed)

    def fast_non_dominated_sort(
        self,
        records: Sequence[Dict[str, Any]],
        objectives: Optional[Dict[str, str]] = None,
    ) -> List[List[Dict[str, Any]]]:
        """Returns Pareto fronts [F_0, F_1, ...] via Deb's fast non-dominated sorting."""
        eff_obj = _validate_objectives(objectives if objectives is not None else self.objectives)
        if objectives is not None:
            self._last_objectives = dict(eff_obj)
        if not records:
            return []

        mat, valid_indices = _to_minimization_matrix(records, eff_obj)
        n = len(valid_indices)
        if n == 0:
            return []

        dominates_list: List[List[int]] = [[] for _ in range(n)]
        domination_count = np.zeros(n, dtype=int)
        fronts_idx: List[List[int]] = [[]]

        for p in range(n):
            for q in range(n):
                if p == q:
                    continue
                if _dominates(mat[p], mat[q]):
                    dominates_list[p].append(q)
                elif _dominates(mat[q], mat[p]):
                    domination_count[p] += 1
            if domination_count[p] == 0:
                fronts_idx[0].append(p)

        rank = 0
        while rank < len(fronts_idx) and fronts_idx[rank]:
            next_front: List[int] = []
            for p in fronts_idx[rank]:
                for q in dominates_list[p]:
                    domination_count[q] -= 1
                    if domination_count[q] == 0:
                        next_front.append(q)
            if next_front:
                fronts_idx.append(next_front)
            rank += 1

        fronts: List[List[Dict[str, Any]]] = []
        for f_idx in fronts_idx:
            if f_idx:
                fronts.append([dict(records[valid_indices[i]]) for i in f_idx])
        return fronts

    def compute_pareto_front(
        self,
        records: Sequence[Dict[str, Any]],
        objectives: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, Any]]:
        """Computes the rank-0 non-dominated Pareto front from candidate records."""
        fronts = self.fast_non_dominated_sort(records, objectives=objectives)
        if not fronts:
            return []
        return fronts[0]

    def compute_crowding_distance(
        self,
        front: Sequence[Dict[str, Any]],
        objectives: Optional[Dict[str, str]] = None,
    ) -> List[float]:
        """Computes NSGA-II crowding distances along a Pareto front."""
        eff_obj = _validate_objectives(objectives if objectives is not None else self.objectives)
        n = len(front)
        if n == 0:
            return []
        if n <= 2:
            return [float("inf")] * n

        mat, valid_indices = _to_minimization_matrix(front, eff_obj)
        distances = np.zeros(n, dtype=np.float64)
        if len(valid_indices) <= 2:
            valid_set = set(valid_indices)
            return [float("inf") if i in valid_set else 0.0 for i in range(n)]

        m = mat.shape[1]
        for j in range(m):
            order = np.argsort(mat[:, j], kind="mergesort")
            distances[valid_indices[order[0]]] = float("inf")
            distances[valid_indices[order[-1]]] = float("inf")
            span = float(mat[order[-1], j] - mat[order[0], j])
            if span <= 1e-12:
                continue
            for pos in range(1, len(order) - 1):
                prev_v = float(mat[order[pos - 1], j])
                next_v = float(mat[order[pos + 1], j])
                distances[valid_indices[order[pos]]] += (next_v - prev_v) / span
        return [float(d) for d in distances]

    def _normalized_front_and_ref(
        self,
        front: Sequence[Dict[str, Any]],
        objectives: Dict[str, str],
        reference_point: Optional[Dict[str, float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """Maps front to [0, 1]^M minimization space and computes a reference vector."""
        mat, valid_indices = _to_minimization_matrix(front, objectives)
        if mat.shape[0] == 0:
            return mat, np.zeros(len(objectives), dtype=np.float64), []

        obj_keys = list(objectives.keys())
        mins = np.min(mat, axis=0)
        maxs = np.max(mat, axis=0)
        spans = np.where((maxs - mins) > 1e-12, maxs - mins, 1.0)
        norm_mat = (mat - mins[None, :]) / spans[None, :]

        eff_ref = reference_point if reference_point is not None else self.reference_point
        if eff_ref is not None and all(k in eff_ref for k in obj_keys):
            raw_ref = np.array(
                [
                    _objective_to_min_value(float(eff_ref[k]), k, objectives[k])
                    for k in obj_keys
                ],
                dtype=np.float64,
            )
            norm_ref = (raw_ref - mins) / spans
        else:
            norm_ref = np.full(len(obj_keys), 1.05, dtype=np.float64)

        return norm_mat, norm_ref, valid_indices

    def compute_hypervolume(
        self,
        front: Sequence[Dict[str, Any]],
        objectives: Optional[Dict[str, str]] = None,
        reference_point: Optional[Dict[str, float]] = None,
    ) -> float:
        """Computes normalized hypervolume indicator dominated by the Pareto front."""
        eff_obj = _validate_objectives(objectives if objectives is not None else self.objectives)
        if not front:
            return 0.0
        norm_mat, norm_ref, _ = self._normalized_front_and_ref(front, eff_obj, reference_point)
        if norm_mat.shape[0] == 0:
            return 0.0
        return _hypervolume_min(norm_mat, norm_ref, seed=self.seed)

    def compute_hypervolume_contributions(
        self,
        front: Sequence[Dict[str, Any]],
        objectives: Optional[Dict[str, str]] = None,
        reference_point: Optional[Dict[str, float]] = None,
    ) -> List[float]:
        """Computes exclusive marginal hypervolume contribution of each point on the front."""
        eff_obj = _validate_objectives(objectives if objectives is not None else self.objectives)
        n = len(front)
        if n == 0:
            return []
        norm_mat, norm_ref, valid_indices = self._normalized_front_and_ref(front, eff_obj, reference_point)
        if norm_mat.shape[0] == 0:
            return [0.0] * n

        total_hv = _hypervolume_min(norm_mat, norm_ref, seed=self.seed)
        contribs = [0.0] * n
        for local_i, orig_idx in enumerate(valid_indices):
            mask = np.ones(norm_mat.shape[0], dtype=bool)
            mask[local_i] = False
            sub_hv = _hypervolume_min(norm_mat[mask], norm_ref, seed=self.seed) if np.any(mask) else 0.0
            contribs[orig_idx] = float(max(0.0, total_hv - sub_hv))
        return contribs

    def select_knee_point(
        self,
        front: Sequence[Dict[str, Any]],
        objectives: Optional[Dict[str, str]] = None,
        method: str = "utopia_distance",
    ) -> Optional[Dict[str, Any]]:
        """
        Selects the balanced knee point from a Pareto front.

        Methods:
            - 'utopia_distance': Minimizes normalized Euclidean distance to utopia point 0.
            - 'line_distance': Maximizes perpendicular distance toward utopia from the
              extreme-point hyperplane connecting normalized axis extrema.
            - 'hypervolume': Maximizes exclusive marginal hypervolume contribution.
        """
        if not front:
            return None
        if len(front) == 1:
            return dict(front[0])

        if objectives is not None:
            eff_obj = _validate_objectives(objectives)
        elif self._last_objectives is not None:
            eff_obj = _validate_objectives(self._last_objectives)
        else:
            sample_rec = front[0]
            metrics_sub = sample_rec.get("metrics") if isinstance(sample_rec.get("metrics"), dict) else {}
            present = {
                k: d
                for k, d in self.objectives.items()
                if (k in sample_rec and sample_rec[k] is not None)
                or (k in metrics_sub and metrics_sub[k] is not None)
            }
            eff_obj = _validate_objectives(present if present else self.objectives)
        norm_mat, norm_ref, valid_indices = self._normalized_front_and_ref(front, eff_obj)
        if norm_mat.shape[0] == 0:
            return dict(front[0])

        if method == "hypervolume":
            contribs = self.compute_hypervolume_contributions(front, objectives=eff_obj)
            best_idx = int(np.argmax([contribs[i] for i in valid_indices]))
            return dict(front[valid_indices[best_idx]])

        if method == "line_distance":
            # Normal vector of unit simplex sum(x_j) = 1 is (1, ..., 1) / sqrt(M).
            # Points below the hyperplane (sum(x) < 1) with largest margin toward utopia win.
            m = norm_mat.shape[1]
            signed_margin = (1.0 - np.sum(norm_mat, axis=1)) / np.sqrt(float(m))
            utopia_dists = np.linalg.norm(norm_mat, axis=1)
            # Combine signed margin (maximize) with utopia_dists tie-breaker (minimize)
            best_local = max(
                range(norm_mat.shape[0]),
                key=lambda i: (round(float(signed_margin[i]), 12), -float(utopia_dists[i])),
            )
            return dict(front[valid_indices[best_local]])

        if method == "utopia_distance":
            utopia_dists = np.linalg.norm(norm_mat, axis=1)
            best_local = int(np.argmin(utopia_dists))
            return dict(front[valid_indices[best_local]])

        raise ValueError(f"Unsupported knee selection method '{method}'.")

    @staticmethod
    def build_param_grid(
        param_space: Dict[str, Sequence[Any]],
        max_candidates: Optional[int] = None,
        seed: int = 42,
    ) -> List[Dict[str, Any]]:
        """Builds deterministic grid (or seeded random subsample) of candidate configurations."""
        if not param_space:
            return []
        keys = list(param_space.keys())
        value_lists = [list(param_space[k]) for k in keys]
        combos = [dict(zip(keys, vals)) for vals in product(*value_lists)]
        if max_candidates is not None and max_candidates < len(combos):
            rng = np.random.default_rng(seed)
            chosen = rng.choice(len(combos), size=max_candidates, replace=False)
            return [combos[int(i)] for i in sorted(chosen)]
        return combos

    def compute_pareto_scores(
        self,
        records: Sequence[Dict[str, Any]],
        objectives: Optional[Dict[str, str]] = None,
        weights: Optional[Dict[str, float]] = None,
    ) -> List[float]:
        """
        Computes normalized multi-objective Pareto scores in [0, 1] for all records.
        Higher scores indicate better non-dominated rank and closer proximity to utopia.
        """
        eff_obj = _validate_objectives(objectives if objectives is not None else self.objectives)
        n = len(records)
        if n == 0:
            return []

        mat, valid_indices = _to_minimization_matrix(records, eff_obj)
        if not valid_indices:
            return [0.0] * n

        n_valid = len(valid_indices)
        dominates_list: List[List[int]] = [[] for _ in range(n_valid)]
        domination_count = np.zeros(n_valid, dtype=int)
        fronts_idx: List[List[int]] = [[]]
        for p in range(n_valid):
            for q in range(n_valid):
                if p == q:
                    continue
                if _dominates(mat[p], mat[q]):
                    dominates_list[p].append(q)
                elif _dominates(mat[q], mat[p]):
                    domination_count[p] += 1
            if domination_count[p] == 0:
                fronts_idx[0].append(p)

        ranks = np.zeros(n_valid, dtype=int)
        rank = 0
        while rank < len(fronts_idx) and fronts_idx[rank]:
            next_front: List[int] = []
            for p in fronts_idx[rank]:
                ranks[p] = rank
                for q in dominates_list[p]:
                    domination_count[q] -= 1
                    if domination_count[q] == 0:
                        next_front.append(q)
            if next_front:
                fronts_idx.append(next_front)
            rank += 1

        mins = np.min(mat, axis=0)
        maxs = np.max(mat, axis=0)
        spans = np.where((maxs - mins) > 1e-12, maxs - mins, 1.0)
        norm_mat = (mat - mins[None, :]) / spans[None, :]

        obj_keys = list(eff_obj.keys())
        if weights is not None:
            w_arr = np.array([max(0.0, float(weights.get(k, 1.0))) for k in obj_keys], dtype=np.float64)
            if float(np.sum(w_arr)) <= 1e-12:
                w_arr = np.ones(len(obj_keys), dtype=np.float64)
        else:
            w_arr = np.ones(len(obj_keys), dtype=np.float64)
        w_sum = float(np.sum(w_arr))

        scores = [0.0] * n
        for local_i, orig_idx in enumerate(valid_indices):
            utopia_dist = float(np.sqrt(np.sum(w_arr * (norm_mat[local_i] ** 2)) / w_sum))
            scores[orig_idx] = float(1.0 / (1.0 + float(ranks[local_i]) + utopia_dist))
        return scores

    @staticmethod
    def _satisfies_constraints(
        metrics: Dict[str, Any],
        constraints: Optional[Dict[str, Tuple[str, float]]],
    ) -> bool:
        if not constraints:
            return True
        for key, (op, bound) in constraints.items():
            try:
                val = _extract_metric(metrics, key)
            except KeyError:
                return False
            if not np.isfinite(val):
                return False
            if key == "privacy_cosine_similarity" and op in ("<=", "<") and bound >= 0.0:
                val = abs(val)
            if op == "<=" and not (val <= bound):
                return False
            elif op == "<" and not (val < bound):
                return False
            elif op == ">=" and not (val >= bound):
                return False
            elif op == ">" and not (val > bound):
                return False
            elif op not in ("<=", "<", ">=", ">"):
                raise ValueError(f"Unsupported constraint operator '{op}' for '{key}'.")
        return True

    def evaluate_candidates(
        self,
        candidates: Sequence[Dict[str, Any]],
        evaluator_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
        objectives: Optional[Dict[str, str]] = None,
        constraints: Optional[Dict[str, Tuple[str, float]]] = None,
        knee_method: str = "utopia_distance",
    ) -> Dict[str, Any]:
        """
        Evaluates all candidate hyperparameter configs via `evaluator_fn`, filters
        by optional feasibility constraints, extracts the Pareto front, computes
        normalized hypervolume, and selects the balanced knee point.
        """
        eff_obj = _validate_objectives(objectives if objectives is not None else self.objectives)
        if objectives is not None:
            self._last_objectives = dict(eff_obj)
        records: List[Dict[str, Any]] = []
        feasible_records: List[Dict[str, Any]] = []

        for idx, params in enumerate(candidates):
            metrics = dict(evaluator_fn(dict(params)))
            feasible = self._satisfies_constraints(metrics, constraints)
            rec: Dict[str, Any] = {
                "candidate_id": idx,
                "params": dict(params),
                "metrics": metrics,
                "feasible": feasible,
            }
            for k, v in metrics.items():
                if k not in rec:
                    rec[k] = v
            records.append(rec)
            if feasible:
                feasible_records.append(rec)

        pool = feasible_records if feasible_records else records
        pareto_scores = self.compute_pareto_scores(pool, objectives=eff_obj)
        for rec, p_score in zip(pool, pareto_scores):
            rec["pareto_score"] = p_score
        front = self.compute_pareto_front(pool, objectives=eff_obj)
        hv = self.compute_hypervolume(front, objectives=eff_obj)
        knee = self.select_knee_point(front, objectives=eff_obj, method=knee_method)

        return {
            "records": records,
            "feasible_records": feasible_records,
            "pareto_front": front,
            "knee_point": knee,
            "hypervolume": hv,
            "pareto_scores": pareto_scores,
            "objectives": eff_obj,
            "n_evaluated": len(records),
            "n_feasible": len(feasible_records),
            "n_pareto": len(front),
        }
