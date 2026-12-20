"""Functionally-Anchored Coordinate Surgery with Oracle-Free Rare-Class Shielding (FaCS-FL).

Four-stage Byzantine-resilient federated IDS aggregator:
  Stage 1 — Pre-Clip Dual-View Screening (raw pre-clip log-norm, centered residual-Gram
            spectral score, angular deviation, and functional logit-shift signature s_i).
  Stage 2 — Oracle-Free Asymmetric Benign-Collapse Shield + Beta-Binomial temporal evidence
            for slow-drift attackers (strictly non-oracle, zero oracle leakage).
  Stage 3 — Functional De-Collusion (cosine voter splitting), Shield-Gated Coordinate
            Surgery (median +/- k*MAD on unshielded coordinates only), shielded coherence
            rule, and alignment-gated layer momentum.
  Stage 4 — `topk` Sketch-Native Sparse Mode (CSR Gram + active support union) and
            Adaptive Probing to keep server aggregation CPU time < 0.015s per round.
"""

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import re

import numpy as np
from scipy import sparse as sp
from scipy.special import erf
import torch

from fl_ids.defense.base import BaseAggregator


_RESNET_BLOCK_RE = re.compile(r"^blocks\.(\d+)\.fc1\.weight$")
_MLP_LAYER_RE = re.compile(r"^feature_extractor\.(\d+)\.weight$")


def _logsumexp(logits: np.ndarray, axis: int = -1, keepdims: bool = True) -> np.ndarray:
    """Numerically stable log-sum-exp for arbitrary logit magnitudes."""
    arr = np.asarray(logits, dtype=np.float64)
    finite_mask = np.isfinite(arr)
    safe_arr = np.where(finite_mask, arr, -1e9)
    max_val = np.max(safe_arr, axis=axis, keepdims=True)
    shifted = np.clip(safe_arr - max_val, -80.0, 0.0)
    sum_exp = np.sum(np.exp(shifted), axis=axis, keepdims=True)
    res = max_val + np.log(np.maximum(sum_exp, 1e-30))
    return res if keepdims else np.squeeze(res, axis=axis)


def _softmax_and_entropy(logits: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (probs, log_probs, per_sample_entropy) via logsumexp."""
    arr = np.asarray(logits, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    lse = _logsumexp(arr, axis=-1, keepdims=True)
    log_probs = arr - lse
    probs = np.exp(np.clip(log_probs, -80.0, 0.0))
    row_sums = np.sum(probs, axis=-1, keepdims=True)
    probs = probs / np.maximum(row_sums, 1e-30)
    entropy = -np.sum(
        np.where(probs > 1e-30, probs * log_probs, 0.0),
        axis=-1,
    )
    return probs, log_probs, entropy


def _layer_norm(
    x: np.ndarray,
    weight: Optional[np.ndarray],
    bias: Optional[np.ndarray],
    eps: float = 1e-5,
) -> np.ndarray:
    """Exact PyTorch-compatible LayerNorm along the last axis."""
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    normed = (x - mean) / np.sqrt(var + eps)
    if weight is not None:
        normed = normed * np.asarray(weight, dtype=x.dtype)
    if bias is not None:
        normed = normed + np.asarray(bias, dtype=x.dtype)
    return normed


def _gelu(x: np.ndarray) -> np.ndarray:
    """Exact PyTorch nn.GELU(approximate='none') activation."""
    return 0.5 * x * (1.0 + erf(x * 0.7071067811865475))


def _fast_col_median(mat: np.ndarray) -> np.ndarray:
    """Exact column-wise median using torch.sort on CPU (~2.3x faster than np.median)."""
    n_rows, n_cols = mat.shape
    if n_rows == 0:
        return np.zeros(n_cols, dtype=mat.dtype)
    if n_rows == 1:
        return mat[0].copy()
    if n_cols == 0:
        return np.zeros(0, dtype=mat.dtype)
    t_mat = torch.from_numpy(np.ascontiguousarray(mat))
    sorted_vals = torch.sort(t_mat, dim=0).values
    mid = n_rows // 2
    if n_rows % 2 == 1:
        return sorted_vals[mid].numpy().copy()
    return (0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])).numpy().copy()


def _parse_fast_arch(
    weights_dict: Mapping[str, np.ndarray],
    n_features: int,
) -> Optional[Tuple[str, Any]]:
    """Detects EdgeResidualIDSNet or EdgeIDSMLP topology once for fast NumPy forward passes."""
    if any("running_mean" in k for k in weights_dict):
        return None

    if (
        "input_proj.0.weight" in weights_dict
        and "final_norm.weight" in weights_dict
        and "classifier.weight" in weights_dict
    ):
        w_in = np.asarray(weights_dict["input_proj.0.weight"])
        if w_in.ndim != 2 or w_in.shape[1] != n_features:
            return None
        block_indices: List[int] = []
        for k in weights_dict:
            m = _RESNET_BLOCK_RE.match(k)
            if m is not None:
                block_indices.append(int(m.group(1)))
        sorted_blocks = sorted(set(block_indices))
        for b_idx in sorted_blocks:
            if f"blocks.{b_idx}.fc2.weight" not in weights_dict:
                return None
        return ("resnet", tuple(sorted_blocks))

    if "classifier.weight" in weights_dict:
        layer_indices: List[int] = []
        for k in weights_dict:
            m = _MLP_LAYER_RE.match(k)
            if m is not None:
                layer_indices.append(int(m.group(1)))
        if layer_indices:
            sorted_layers = sorted(set(layer_indices))
            first_w = np.asarray(weights_dict[f"feature_extractor.{sorted_layers[0]}.weight"])
            if first_w.ndim != 2 or first_w.shape[1] != n_features:
                return None
            plan: List[Tuple[str, int, Optional[int]]] = []
            pos = 0
            n_layers = len(sorted_layers)
            prev_dim = n_features
            while pos < n_layers:
                idx = sorted_layers[pos]
                w = np.asarray(weights_dict[f"feature_extractor.{idx}.weight"])
                if w.ndim == 2 and w.shape[1] == prev_dim:
                    prev_dim = int(w.shape[0])
                    ln_idx: Optional[int] = None
                    if pos + 1 < n_layers:
                        next_idx = sorted_layers[pos + 1]
                        next_w = np.asarray(weights_dict[f"feature_extractor.{next_idx}.weight"])
                        if next_w.ndim == 1 and next_w.shape[0] == prev_dim:
                            ln_idx = next_idx
                            pos += 1
                    plan.append(("linear_relu", idx, ln_idx))
                elif w.ndim == 1 and w.shape[0] == prev_dim:
                    plan.append(("ln", idx, None))
                else:
                    return None
                pos += 1
            cls_w = np.asarray(weights_dict["classifier.weight"])
            if cls_w.ndim != 2 or cls_w.shape[1] != prev_dim:
                return None
            return ("mlp", tuple(plan))

    return None


def _eval_fast_arch(
    arch_spec: Tuple[str, Any],
    weights_dict: Mapping[str, np.ndarray],
    X_f32: np.ndarray,
) -> np.ndarray:
    """Runs pure-NumPy forward pass using a pre-parsed architecture specification."""
    kind, spec = arch_spec
    if kind == "resnet":
        w_in = np.asarray(weights_dict["input_proj.0.weight"], dtype=np.float32)
        b_in = weights_dict.get("input_proj.0.bias")
        h = X_f32 @ w_in.T
        if b_in is not None:
            h = h + np.asarray(b_in, dtype=np.float32)
        if "input_proj.1.weight" in weights_dict:
            h = _layer_norm(
                h,
                weights_dict.get("input_proj.1.weight"),
                weights_dict.get("input_proj.1.bias"),
            )
        h = _gelu(h).astype(np.float32, copy=False)

        for b_idx in spec:
            prefix = f"blocks.{b_idx}"
            res = h
            u = h
            if f"{prefix}.norm.weight" in weights_dict:
                u = _layer_norm(
                    u,
                    weights_dict.get(f"{prefix}.norm.weight"),
                    weights_dict.get(f"{prefix}.norm.bias"),
                )
            u = u @ np.asarray(weights_dict[f"{prefix}.fc1.weight"], dtype=np.float32).T
            fc1_b = weights_dict.get(f"{prefix}.fc1.bias")
            if fc1_b is not None:
                u = u + np.asarray(fc1_b, dtype=np.float32)
            u = _gelu(u).astype(np.float32, copy=False)
            u = u @ np.asarray(weights_dict[f"{prefix}.fc2.weight"], dtype=np.float32).T
            fc2_b = weights_dict.get(f"{prefix}.fc2.bias")
            if fc2_b is not None:
                u = u + np.asarray(fc2_b, dtype=np.float32)
            h = res + u

        h = _layer_norm(
            h,
            weights_dict.get("final_norm.weight"),
            weights_dict.get("final_norm.bias"),
        )
        logits = h @ np.asarray(weights_dict["classifier.weight"], dtype=np.float32).T
        cls_b = weights_dict.get("classifier.bias")
        if cls_b is not None:
            logits = logits + np.asarray(cls_b, dtype=np.float32)
        return logits.astype(np.float64)

    # MLP
    h = X_f32
    for op, idx, ln_idx in spec:
        if op == "linear_relu":
            w = np.asarray(weights_dict[f"feature_extractor.{idx}.weight"], dtype=np.float32)
            b = weights_dict.get(f"feature_extractor.{idx}.bias")
            h = h @ w.T
            if b is not None:
                h = h + np.asarray(b, dtype=np.float32)
            if ln_idx is not None:
                h = _layer_norm(
                    h,
                    weights_dict.get(f"feature_extractor.{ln_idx}.weight"),
                    weights_dict.get(f"feature_extractor.{ln_idx}.bias"),
                )
            h = np.maximum(h, 0.0)
        else:
            h = _layer_norm(
                h,
                weights_dict.get(f"feature_extractor.{idx}.weight"),
                weights_dict.get(f"feature_extractor.{idx}.bias"),
            )
    cls_w = np.asarray(weights_dict["classifier.weight"], dtype=np.float32)
    cls_b = weights_dict.get("classifier.bias")
    logits = h @ cls_w.T
    if cls_b is not None:
        logits = logits + np.asarray(cls_b, dtype=np.float32)
    return logits.astype(np.float64)


def _eval_fast_arch_from_delta(
    arch_spec: Tuple[str, Any],
    base_weights: Mapping[str, np.ndarray],
    slice_map: Mapping[str, Tuple[int, int, Tuple[int, ...]]],
    flat_delta: np.ndarray,
    X_f32: np.ndarray,
) -> np.ndarray:
    """Zero-dict-copy pure-NumPy forward pass using base_weights + flat_delta slice views."""
    def _w(key: str) -> np.ndarray:
        base = np.asarray(base_weights[key], dtype=np.float32)
        if key in slice_map:
            s, e, shp = slice_map[key]
            return base + flat_delta[s:e].astype(np.float32, copy=False).reshape(shp)
        return base

    def _opt_w(key: str) -> Optional[np.ndarray]:
        if key not in base_weights:
            return None
        return _w(key)

    kind, spec = arch_spec
    if kind == "resnet":
        h = X_f32 @ _w("input_proj.0.weight").T
        b_in = _opt_w("input_proj.0.bias")
        if b_in is not None:
            h = h + b_in
        if "input_proj.1.weight" in base_weights:
            h = _layer_norm(h, _opt_w("input_proj.1.weight"), _opt_w("input_proj.1.bias"))
        h = _gelu(h).astype(np.float32, copy=False)

        for b_idx in spec:
            prefix = f"blocks.{b_idx}"
            res = h
            u = h
            if f"{prefix}.norm.weight" in base_weights:
                u = _layer_norm(u, _opt_w(f"{prefix}.norm.weight"), _opt_w(f"{prefix}.norm.bias"))
            u = u @ _w(f"{prefix}.fc1.weight").T
            fc1_b = _opt_w(f"{prefix}.fc1.bias")
            if fc1_b is not None:
                u = u + fc1_b
            u = _gelu(u).astype(np.float32, copy=False)
            u = u @ _w(f"{prefix}.fc2.weight").T
            fc2_b = _opt_w(f"{prefix}.fc2.bias")
            if fc2_b is not None:
                u = u + fc2_b
            h = res + u

        h = _layer_norm(h, _opt_w("final_norm.weight"), _opt_w("final_norm.bias"))
        logits = h @ _w("classifier.weight").T
        cls_b = _opt_w("classifier.bias")
        if cls_b is not None:
            logits = logits + cls_b
        return logits.astype(np.float64)

    # MLP
    h = X_f32
    for op, idx, ln_idx in spec:
        if op == "linear_relu":
            h = h @ _w(f"feature_extractor.{idx}.weight").T
            b = _opt_w(f"feature_extractor.{idx}.bias")
            if b is not None:
                h = h + b
            if ln_idx is not None:
                h = _layer_norm(
                    h,
                    _opt_w(f"feature_extractor.{ln_idx}.weight"),
                    _opt_w(f"feature_extractor.{ln_idx}.bias"),
                )
            h = np.maximum(h, 0.0)
        else:
            h = _layer_norm(
                h,
                _opt_w(f"feature_extractor.{idx}.weight"),
                _opt_w(f"feature_extractor.{idx}.bias"),
            )
    logits = h @ _w("classifier.weight").T
    cls_b = _opt_w("classifier.bias")
    if cls_b is not None:
        logits = logits + cls_b
    return logits.astype(np.float64)


def _fast_eval_logits(
    weights_dict: Mapping[str, np.ndarray],
    X: np.ndarray,
) -> Optional[np.ndarray]:
    """Pure-NumPy fast forward pass for EdgeResidualIDSNet and EdgeIDSMLP.

    Returns logits `(N, K)` in float64, or `None` if `weights_dict` does not
    match either known architecture or feature dimensions disagree.
    """
    if X.ndim != 2 or X.shape[0] == 0:
        return None
    arch_spec = _parse_fast_arch(weights_dict, X.shape[1])
    if arch_spec is None:
        return None
    return _eval_fast_arch(arch_spec, weights_dict, np.asarray(X, dtype=np.float32))


class FaCSFL(BaseAggregator):
    """Functionally-Anchored Coordinate Surgery with Oracle-Free Rare-Class Shielding."""

    def __init__(
        self,
        client_clip_norm: float = 10.0,
        probe_batch_size: int = 24,
        anomaly_z_threshold: float = 2.8,
        max_rejection_fraction: float = 0.25,
        max_rejections: int = 2,
        benign_collapse_max: float = 0.08,
        benign_collapse_reject_thresh: float = 0.18,
        loss_explosion_max: float = 0.35,
        margin_gain_thresh: float = 0.02,
        entropy_drop_thresh: float = 0.02,
        dominance_mad_multiplier: float = 3.0,
        temporal_beta_decay: float = 0.85,
        temporal_reject_prob: float = 0.72,
        momentum_beta: float = 0.7,
        momentum_alignment_threshold: float = 0.2,
        gram_dispersion_thresh: float = 0.45,
        rep_entropy_delta_thresh: float = 0.08,
        probe_refresh_interval: int = 3,
        sparsity_threshold: float = 0.25,
        # Stage ablation switches:
        enable_stage1_screening: bool = True,
        enable_stage2_shield: bool = True,
        enable_stage3_surgery: bool = True,
        enable_stage4_adaptive_probe: bool = True,
    ) -> None:
        super().__init__(name="FaCS-FL")

        numeric = (
            client_clip_norm,
            anomaly_z_threshold,
            max_rejection_fraction,
            benign_collapse_max,
            benign_collapse_reject_thresh,
            loss_explosion_max,
            margin_gain_thresh,
            entropy_drop_thresh,
            dominance_mad_multiplier,
            temporal_beta_decay,
            temporal_reject_prob,
            momentum_beta,
            momentum_alignment_threshold,
            gram_dispersion_thresh,
            rep_entropy_delta_thresh,
            sparsity_threshold,
        )
        if not all(np.isfinite(val) for val in numeric):
            raise ValueError("FaCS-FL numeric parameters must be finite")
        if client_clip_norm <= 0.0:
            raise ValueError("client_clip_norm must be positive")
        if int(probe_batch_size) < 1:
            raise ValueError("probe_batch_size must be >= 1")
        if anomaly_z_threshold <= 0.0:
            raise ValueError("anomaly_z_threshold must be positive")
        if not 0.0 <= max_rejection_fraction <= 1.0:
            raise ValueError("max_rejection_fraction must be in [0, 1]")
        if int(max_rejections) < 0:
            raise ValueError("max_rejections must be non-negative")
        if dominance_mad_multiplier < 0.0:
            raise ValueError("dominance_mad_multiplier must be non-negative")
        if not 0.0 < temporal_beta_decay <= 1.0:
            raise ValueError("temporal_beta_decay must be in (0, 1]")
        if not 0.0 <= temporal_reject_prob <= 1.0:
            raise ValueError("temporal_reject_prob must be in [0, 1]")
        if not 0.0 <= momentum_beta < 1.0:
            raise ValueError("momentum_beta must be in [0, 1)")
        if not -1.0 <= momentum_alignment_threshold <= 1.0:
            raise ValueError("momentum_alignment_threshold must be in [-1, 1]")
        if int(probe_refresh_interval) < 1:
            raise ValueError("probe_refresh_interval must be >= 1")
        if not 0.0 <= sparsity_threshold <= 1.0:
            raise ValueError("sparsity_threshold must be in [0, 1]")

        self.client_clip_norm = float(client_clip_norm)
        self.probe_batch_size = int(probe_batch_size)
        self.anomaly_z_threshold = float(anomaly_z_threshold)
        self.max_rejection_fraction = float(max_rejection_fraction)
        self.max_rejections = int(max_rejections)
        self.benign_collapse_max = float(benign_collapse_max)
        self.benign_collapse_reject_thresh = float(benign_collapse_reject_thresh)
        self.loss_explosion_max = float(loss_explosion_max)
        self.margin_gain_thresh = float(margin_gain_thresh)
        self.entropy_drop_thresh = float(entropy_drop_thresh)
        self.dominance_mad_multiplier = float(dominance_mad_multiplier)
        self.temporal_beta_decay = float(temporal_beta_decay)
        self.temporal_reject_prob = float(temporal_reject_prob)
        self.momentum_beta = float(momentum_beta)
        self.momentum_alignment_threshold = float(momentum_alignment_threshold)
        self.gram_dispersion_thresh = float(gram_dispersion_thresh)
        self.rep_entropy_delta_thresh = float(rep_entropy_delta_thresh)
        self.probe_refresh_interval = int(probe_refresh_interval)
        self.sparsity_threshold = float(sparsity_threshold)

        self.enable_stage1_screening = bool(enable_stage1_screening)
        self.enable_stage2_shield = bool(enable_stage2_shield)
        self.enable_stage3_surgery = bool(enable_stage3_surgery)
        self.enable_stage4_adaptive_probe = bool(enable_stage4_adaptive_probe)

        self._beta_alpha: Dict[Any, float] = {}
        self._beta_beta: Dict[Any, float] = {}
        self._momentum: Dict[str, np.ndarray] = {}
        self._prev_rep_entropy: Optional[float] = None
        self._current_round: Optional[int] = None
        self._round_counter: int = 0

    def update_round(self, round_idx: int) -> None:
        """Record current federated round index without clearing temporal state."""
        self._current_round = int(round_idx)

    def reset_state(self) -> None:
        """Clear cross-round Beta-Binomial posteriors, momentum, and entropy history."""
        self._beta_alpha.clear()
        self._beta_beta.clear()
        self._momentum.clear()
        self._prev_rep_entropy = None
        self._current_round = None
        self._round_counter = 0

    @staticmethod
    def _ordered_ids(client_ids: Sequence[Any]) -> List[Any]:
        return sorted(client_ids, key=lambda val: (type(val).__name__, repr(val)))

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
    def _eval_logits(
        weights_dict: Mapping[str, np.ndarray],
        X_probe: np.ndarray,
        forward_fn: Optional[Callable[[Dict[str, np.ndarray], np.ndarray], np.ndarray]] = None,
    ) -> Optional[np.ndarray]:
        logits = _fast_eval_logits(weights_dict, X_probe)
        if logits is not None:
            return logits
        if forward_fn is not None:
            raw = np.asarray(forward_fn(dict(weights_dict), X_probe), dtype=np.float64)
            if raw.ndim == 2 and raw.shape[0] == X_probe.shape[0]:
                return raw
        return None

    @staticmethod
    def _select_probe_indices(
        X_root: np.ndarray,
        y_root: np.ndarray,
        base_logits: Optional[np.ndarray],
        probe_batch_size: int,
    ) -> np.ndarray:
        """Deterministically selects boundary & rare/extreme-flow probe indices."""
        n_root = len(X_root)
        if n_root <= probe_batch_size:
            return np.arange(n_root, dtype=np.int64)

        x_norms = np.linalg.norm(np.asarray(X_root, dtype=np.float64), axis=1)
        if base_logits is not None and base_logits.shape[0] == n_root:
            n_classes = base_logits.shape[1]
            margins = np.zeros(n_root, dtype=np.float64)
            if n_classes > 1:
                y_arr = np.asarray(y_root, dtype=np.int64)
                valid_m = (y_arr >= 0) & (y_arr < n_classes)
                if np.any(valid_m):
                    v_idx = np.flatnonzero(valid_m)
                    v_cls = y_arr[v_idx]
                    tmp = base_logits[v_idx].copy()
                    tmp[np.arange(v_idx.size), v_cls] = -np.inf
                    margins[v_idx] = base_logits[v_idx, v_cls] - np.max(tmp, axis=1)
                if not np.all(valid_m):
                    inv_idx = np.flatnonzero(~valid_m)
                    s_rows = np.sort(base_logits[inv_idx], axis=1)
                    margins[inv_idx] = s_rows[:, -1] - s_rows[:, -2]
        else:
            margins = np.zeros(n_root, dtype=np.float64)

        unique_classes = sorted(set(int(c) for c in np.unique(y_root)))
        # Prioritize rare classes (>=9), DDoS(1), DoS(2), MQTT(7,8), Benign(0), then others
        priority_classes: List[int] = (
            [c for c in unique_classes if c >= 9]
            + [c for c in (1, 2, 7, 8) if c in unique_classes]
            + ([0] if 0 in unique_classes else [])
            + [c for c in unique_classes if c < 9 and c not in (0, 1, 2, 7, 8)]
        )

        selected: List[int] = []
        selected_set = set()

        # Pass 1: 1 representative sample per class (largest norm - 0.5*margin)
        for cls in priority_classes:
            if len(selected) >= probe_batch_size:
                break
            cls_indices = np.flatnonzero(y_root == cls)
            if cls_indices.size == 0:
                continue
            scores = x_norms[cls_indices] - 0.5 * margins[cls_indices]
            best_pos = int(np.argmax(scores))
            chosen = int(cls_indices[best_pos])
            selected.append(chosen)
            selected_set.add(chosen)

        # Pass 2: 1 additional boundary sample for rare/key attack classes
        for cls in [c for c in priority_classes if c != 0]:
            if len(selected) >= probe_batch_size:
                break
            cls_indices = [int(i) for i in np.flatnonzero(y_root == cls) if int(i) not in selected_set]
            if not cls_indices:
                continue
            cls_indices.sort(key=lambda idx: (margins[idx], -x_norms[idx], idx))
            chosen = cls_indices[0]
            selected.append(chosen)
            selected_set.add(chosen)

        # Pass 3: fill remaining slots with lowest-margin boundary samples
        if len(selected) < probe_batch_size:
            remaining = [i for i in range(n_root) if i not in selected_set]
            remaining.sort(key=lambda idx: (margins[idx], -x_norms[idx], idx))
            for idx in remaining[: probe_batch_size - len(selected)]:
                selected.append(idx)

        return np.asarray(selected, dtype=np.int64)

    @staticmethod
    def _reconstruct_weights_from_flat(
        global_weights: Mapping[str, np.ndarray],
        float_keys: Sequence[str],
        global_flat: np.ndarray,
        flat_delta: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        reconstructed: Dict[str, np.ndarray] = {}
        offset = 0
        float_set = set(float_keys)
        for key, arr in global_weights.items():
            if key in float_set:
                val = np.asarray(arr)
                size = int(val.size)
                delta_slice = flat_delta[offset : offset + size].reshape(val.shape)
                reconstructed[key] = (
                    global_flat[offset : offset + size].reshape(val.shape) + delta_slice
                ).astype(val.dtype)
                offset += size
            else:
                reconstructed[key] = np.asarray(arr).copy()
        return reconstructed

    @staticmethod
    def _reconstruct_weights_from_sparse(
        global_weights: Mapping[str, np.ndarray],
        float_keys: Sequence[str],
        key_slices: Sequence[Tuple[str, int, int, Tuple[int, ...], np.dtype]],
        nz_idx: np.ndarray,
        nz_val: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """Reconstructs theta + sparse_delta cleanly without full flat copy where small."""
        reconstructed: Dict[str, np.ndarray] = {
            k: np.asarray(v).copy() for k, v in global_weights.items()
        }
        if nz_idx.size == 0:
            return reconstructed
        for key, start, end, shape, dtype in key_slices:
            mask = (nz_idx >= start) & (nz_idx < end)
            if np.any(mask):
                local_idx = nz_idx[mask] - start
                flat_view = reconstructed[key].astype(np.float64, copy=True).reshape(-1)
                flat_view[local_idx] += nz_val[mask]
                reconstructed[key] = flat_view.reshape(shape).astype(dtype)
        return reconstructed

    @staticmethod
    def _restore_layer_coherence(
        layer_delta: np.ndarray,
        reference_delta: np.ndarray,
        cosine_floor: float = 0.25,
        blend: float = 0.25,
        gamma_max: float = 1.25,
    ) -> Tuple[np.ndarray, float, bool]:
        before_norm = float(np.linalg.norm(layer_delta))
        ref_norm = float(np.linalg.norm(reference_delta))
        if before_norm <= 1e-12 or ref_norm <= 1e-12:
            return layer_delta, 1.0, False
        cos_val = float(
            np.clip(np.dot(layer_delta, reference_delta) / (before_norm * ref_norm), -1.0, 1.0)
        )
        if cos_val >= cosine_floor:
            return layer_delta, 1.0, False
        proposal = (1.0 - blend) * layer_delta + blend * reference_delta
        proposal_norm = float(np.linalg.norm(proposal))
        norm_cap = gamma_max * before_norm
        if proposal_norm > norm_cap and proposal_norm > 1e-12:
            proposal = proposal * (norm_cap / proposal_norm)
            proposal_norm = norm_cap
        mult = float(proposal_norm / before_norm)
        if mult > gamma_max:
            proposal = proposal * (gamma_max / mult)
            mult = gamma_max
        return proposal, mult, True

    def _stage_flags(self) -> Dict[str, bool]:
        return {
            "stage1_screening": self.enable_stage1_screening,
            "stage2_shield": self.enable_stage2_shield,
            "stage3_surgery": self.enable_stage3_surgery,
            "stage4_adaptive_probe": self.enable_stage4_adaptive_probe,
        }

    def _reputation_entropy(self, client_ids: Sequence[Any]) -> float:
        if not client_ids:
            return 0.0
        probs = np.asarray(
            [
                self._beta_alpha.get(cid, 1.0)
                / max(self._beta_alpha.get(cid, 1.0) + self._beta_beta.get(cid, 1.0), 1e-12)
                for cid in client_ids
            ],
            dtype=np.float64,
        )
        total = float(np.sum(probs))
        if total <= 1e-12:
            return float(np.log(max(len(client_ids), 1)))
        q = probs / total
        return float(-np.sum(np.where(q > 1e-30, q * np.log(q), 0.0)))

    def aggregate(
        self,
        client_updates: Dict[Any, Union[Dict[str, np.ndarray], Dict[str, Any]]],
        global_weights: Dict[str, np.ndarray],
        client_sample_counts: Optional[Dict[Any, int]] = None,
        server_root_grad: Optional[Dict[str, np.ndarray]] = None,
        server_root_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        class_conditional_grads: Optional[Dict[int, np.ndarray]] = None,
        round_idx: Optional[int] = None,
        forward_fn: Optional[Callable[[Dict[str, np.ndarray], np.ndarray], np.ndarray]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Validate, screen, shield rare-class outliers, apply coordinate surgery, and aggregate."""
        del client_sample_counts, class_conditional_grads
        if round_idx is not None:
            self.update_round(int(round_idx))
            effective_round = int(round_idx)
        else:
            self._round_counter += 1
            effective_round = (
                self._current_round if self._current_round is not None else self._round_counter
            )

        output: Dict[str, np.ndarray] = {
            key: np.asarray(value).copy() for key, value in global_weights.items()
        }
        float_keys = self._float_keys(global_weights)
        if any(not np.all(np.isfinite(np.asarray(global_weights[k]))) for k in float_keys):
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
                "facs_fl": {
                    "round_idx": effective_round,
                    "stage_flags": self._stage_flags(),
                    "probed": False,
                    "sparse_mode": False,
                    "shielded_clients": [],
                },
            }

        key_slices: List[Tuple[str, int, int, Tuple[int, ...], np.dtype]] = []
        slice_map: Dict[str, Tuple[int, int, Tuple[int, ...]]] = {}
        offset = 0
        for key in float_keys:
            arr = np.asarray(global_weights[key])
            size = int(arr.size)
            key_slices.append((key, offset, offset + size, arr.shape, arr.dtype))
            slice_map[key] = (offset, offset + size, arr.shape)
            offset += size
        total_dim = offset

        global_flat_f32 = np.concatenate(
            [np.asarray(global_weights[k], dtype=np.float32).reshape(-1) for k in float_keys]
        )

        # ------------------------------------------------------------------
        # Step 1: Input Validation & Pre-Clip Deltas (Dense or Explicit Sparse)
        # ------------------------------------------------------------------
        valid_dense_ids: List[Any] = []
        dense_rows_f32: List[np.ndarray] = []
        valid_sparse: Dict[Any, Tuple[np.ndarray, np.ndarray]] = {}
        raw_norms: Dict[Any, float] = {}
        nnz_counts: Dict[Any, int] = {}
        invalid_reasons: Dict[Any, str] = {}
        has_explicit_sparse = False

        for cid in client_ids:
            update = client_updates[cid]
            if not isinstance(update, Mapping):
                invalid_reasons[cid] = "malformed_mapping"
                continue

            # Explicit sparse sketch: {"indices": ..., "values": ..., "original_len": ...}
            if {"indices", "values", "original_len"}.issubset(update.keys()):
                has_explicit_sparse = True
                try:
                    idx_arr = np.asarray(update["indices"], dtype=np.int64).reshape(-1)
                    val_arr = np.asarray(update["values"], dtype=np.float64).reshape(-1)
                    orig_len = int(update["original_len"])
                except (TypeError, ValueError):
                    invalid_reasons[cid] = "malformed_sparse_sketch"
                    continue
                if orig_len != total_dim:
                    invalid_reasons[cid] = "shape_mismatch"
                    continue
                if idx_arr.shape[0] != val_arr.shape[0]:
                    invalid_reasons[cid] = "malformed_sparse_sketch"
                    continue
                if not np.all(np.isfinite(val_arr)):
                    invalid_reasons[cid] = "non_finite_update"
                    continue
                if idx_arr.size > 0 and (np.min(idx_arr) < 0 or np.max(idx_arr) >= total_dim):
                    invalid_reasons[cid] = "sparse_index_out_of_bounds"
                    continue

                raw_norm = float(np.linalg.norm(val_arr))
                clip_scale = min(1.0, self.client_clip_norm / max(raw_norm, 1e-12))
                clipped_vals = val_arr * clip_scale
                nz_mask = clipped_vals != 0.0
                nz_idx = idx_arr[nz_mask]
                nz_val = clipped_vals[nz_mask]
                if nz_idx.size > 1 and np.unique(nz_idx).size != nz_idx.size:
                    u_idx, inv = np.unique(nz_idx, return_inverse=True)
                    u_val = np.zeros(u_idx.shape[0], dtype=np.float64)
                    np.add.at(u_val, inv, nz_val)
                    keep = u_val != 0.0
                    nz_idx, nz_val = u_idx[keep], u_val[keep]

                raw_norms[cid] = raw_norm
                nnz_counts[cid] = int(nz_idx.size)
                valid_sparse[cid] = (nz_idx, nz_val)
                continue

            # Standard weight-dict update: validate and compute delta directly into float32 buffer
            delta_buf = np.empty(total_dim, dtype=np.float32)
            reason: Optional[str] = None
            for key, s_idx, e_idx, expected_shape, _dtype in key_slices:
                if key not in update:
                    reason = "missing_float_tensor"
                    break
                try:
                    val = np.asarray(update[key])
                except (TypeError, ValueError):
                    reason = "malformed_tensor"
                    break
                if val.shape != expected_shape:
                    reason = "shape_mismatch"
                    break
                if not np.issubdtype(val.dtype, np.floating):
                    reason = "non_float_client_tensor"
                    break
                if not np.all(np.isfinite(val)):
                    reason = "non_finite_update"
                    break
                delta_buf[s_idx:e_idx] = (
                    val.astype(np.float32, copy=False).reshape(-1) - global_flat_f32[s_idx:e_idx]
                )
            if reason is not None:
                invalid_reasons[cid] = reason
                continue

            if not np.all(np.isfinite(delta_buf)):
                invalid_reasons[cid] = "non_finite_delta"
                continue

            raw_norm = float(np.linalg.norm(delta_buf))
            if raw_norm > self.client_clip_norm:
                delta_buf *= np.float32(self.client_clip_norm / raw_norm)
            raw_norms[cid] = raw_norm
            nnz_counts[cid] = int(np.count_nonzero(delta_buf))
            valid_dense_ids.append(cid)
            dense_rows_f32.append(delta_buf)

        valid_ids = [cid for cid in client_ids if cid in raw_norms]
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
                "facs_fl": {
                    "round_idx": effective_round,
                    "stage_flags": self._stage_flags(),
                    "probed": False,
                    "sparse_mode": False,
                    "shielded_clients": [],
                },
            }

        n_valid = len(valid_ids)
        avg_density = float(np.mean([nnz_counts[cid] for cid in valid_ids]) / max(total_dim, 1))
        sparse_mode = bool(
            has_explicit_sparse
            or (self.enable_stage4_adaptive_probe and avg_density <= self.sparsity_threshold and total_dim > 0)
        )

        dense_by_cid = dict(zip(valid_dense_ids, dense_rows_f32))
        if sparse_mode:
            for cid in valid_ids:
                if cid not in valid_sparse:
                    d = dense_by_cid[cid]
                    nz_idx = np.flatnonzero(d)
                    valid_sparse[cid] = (
                        nz_idx.astype(np.int64, copy=False),
                        d[nz_idx].astype(np.float64, copy=False),
                    )
        else:
            dense_matrix = np.empty((n_valid, total_dim), dtype=np.float32)
            for row, cid in enumerate(valid_ids):
                if cid in dense_by_cid:
                    dense_matrix[row] = dense_by_cid[cid]
                else:
                    row_arr = np.zeros(total_dim, dtype=np.float32)
                    idx_arr, val_arr = valid_sparse[cid]
                    if idx_arr.size > 0:
                        row_arr[idx_arr] = val_arr.astype(np.float32, copy=False)
                    dense_matrix[row] = row_arr

        # ------------------------------------------------------------------
        # Step 2: Fast Gram, Spectral Dispersion, Parameter Screening & Adaptive Probe Check
        # ------------------------------------------------------------------
        if sparse_mode:
            indptr = [0]
            indices_list: List[np.ndarray] = []
            data_list: List[np.ndarray] = []
            for cid in valid_ids:
                idx_arr, val_arr = valid_sparse[cid]
                indices_list.append(idx_arr)
                data_list.append(val_arr)
                indptr.append(indptr[-1] + int(idx_arr.size))
            all_indices = np.concatenate(indices_list) if indices_list else np.zeros(0, dtype=np.int64)
            all_data = np.concatenate(data_list) if data_list else np.zeros(0, dtype=np.float64)
            csr_mat = sp.csr_matrix(
                (all_data, all_indices, np.asarray(indptr, dtype=np.int64)),
                shape=(n_valid, total_dim),
                dtype=np.float64,
            )
            gram_raw = (csr_mat @ csr_mat.T).toarray()
            active_union = np.unique(all_indices)
            if active_union.size > 0:
                active_submatrix = csr_mat[:, active_union].toarray()
            else:
                active_submatrix = np.zeros((n_valid, 0), dtype=np.float64)
            cohort_med_active = _fast_col_median(active_submatrix)
            med_dot_rows = active_submatrix @ cohort_med_active if active_union.size > 0 else np.zeros(n_valid, dtype=np.float64)
            med_norm_sq = float(np.dot(cohort_med_active, cohort_med_active))
            gram_centered = (
                gram_raw
                - med_dot_rows[:, None]
                - med_dot_rows[None, :]
                + med_norm_sq
            )
        else:
            gram_raw = (dense_matrix @ dense_matrix.T).astype(np.float64)
            cohort_med_full = _fast_col_median(dense_matrix)
            med_dot_rows = (dense_matrix @ cohort_med_full).astype(np.float64)
            med_norm_sq = float(np.dot(cohort_med_full.astype(np.float64), cohort_med_full.astype(np.float64)))
            gram_centered = (
                gram_raw
                - med_dot_rows[:, None]
                - med_dot_rows[None, :]
                + med_norm_sq
            )

        # Spectral dispersion & leading-PC residual-Gram scores
        spectral_dispersion = 0.0
        spectral_raw = np.zeros(n_valid, dtype=np.float64)
        if n_valid >= 2 and total_dim > 0 and np.all(np.isfinite(gram_centered)):
            eig_vals, eig_vecs = np.linalg.eigh(gram_centered)
            lead_idx = int(np.argmax(eig_vals))
            lead_val = max(0.0, float(eig_vals[lead_idx]))
            trace_val = max(float(np.sum(np.maximum(eig_vals, 0.0))), 1e-12)
            spectral_dispersion = float(lead_val / trace_val)
            if lead_val > 1e-12:
                spectral_raw = np.abs(eig_vecs[:, lead_idx]) * np.sqrt(lead_val)

        # Pre-clip log-norm z-scores, spectral z-scores, and angular z-scores
        raw_log_norms = np.log1p(np.asarray([raw_norms[cid] for cid in valid_ids], dtype=np.float64))
        z_norm_arr = self._robust_upper_z(raw_log_norms)
        z_spec_arr = self._robust_upper_z(spectral_raw)

        med_norm = float(np.sqrt(max(0.0, med_norm_sq)))
        row_norms = np.sqrt(np.maximum(0.0, np.diag(gram_raw)))
        ang_dists = np.zeros(n_valid, dtype=np.float64)
        for row in range(n_valid):
            c_norm = float(row_norms[row])
            if c_norm <= 1e-12 and med_norm <= 1e-12:
                cos_v = 1.0
            elif c_norm <= 1e-12 or med_norm <= 1e-12:
                cos_v = 0.0
            else:
                cos_v = float(np.clip(med_dot_rows[row] / (c_norm * med_norm), -1.0, 1.0))
            ang_dists[row] = 1.0 - cos_v
        z_ang_arr = self._robust_upper_z(ang_dists)

        # Optional server_root_grad alignment (only when server_root_grad is provided)
        root_cosines: Dict[Any, float] = {}
        has_neg_root_cos = False
        if server_root_grad is not None:
            root_parts = [
                np.asarray(
                    server_root_grad.get(k, np.zeros(shape, dtype=np.float32)),
                    dtype=np.float32,
                ).reshape(-1)
                for k, _s, _e, shape, _dt in key_slices
            ]
            g_root_flat = np.concatenate(root_parts) if root_parts else np.zeros(0, dtype=np.float32)
            g_root_norm = float(np.linalg.norm(g_root_flat))
            if g_root_norm > 1e-12 and g_root_flat.size == total_dim:
                if sparse_mode:
                    for row, cid in enumerate(valid_ids):
                        c_norm = float(row_norms[row])
                        if c_norm <= 1e-12:
                            rcos = 0.0
                        else:
                            idx_arr, val_arr = valid_sparse[cid]
                            dot_r = float(np.dot(val_arr, g_root_flat[idx_arr])) if idx_arr.size > 0 else 0.0
                            rcos = float(np.clip(dot_r / (c_norm * g_root_norm), -1.0, 1.0))
                        root_cosines[cid] = rcos
                        if rcos < -1e-6:
                            has_neg_root_cos = True
                else:
                    dots_root = (dense_matrix @ g_root_flat).astype(np.float64)
                    for row, cid in enumerate(valid_ids):
                        c_norm = float(row_norms[row])
                        if c_norm <= 1e-12:
                            rcos = 0.0
                        else:
                            rcos = float(np.clip(dots_root[row] / (c_norm * g_root_norm), -1.0, 1.0))
                        root_cosines[cid] = rcos
                        if rcos < -1e-6:
                            has_neg_root_cos = True

        # Reputation entropy before current round update
        h_rep = self._reputation_entropy(valid_ids)
        rep_entropy_delta = (
            abs(h_rep - self._prev_rep_entropy)
            if self._prev_rep_entropy is not None
            else 0.0
        )

        # Stage 4 Adaptive Probing + Cross-Stage Guard
        can_probe = (
            server_root_data is not None
            and len(server_root_data) == 2
            and server_root_data[0] is not None
            and server_root_data[1] is not None
            and len(server_root_data[0]) > 0
        )
        cross_stage_trigger = bool(
            (np.max(z_spec_arr) >= 1.5 if z_spec_arr.size > 0 else False)
            or (np.max(z_ang_arr) >= self.anomaly_z_threshold if z_ang_arr.size > 0 else False)
            or has_neg_root_cos
        )
        if not can_probe:
            run_probe = False
        elif not self.enable_stage4_adaptive_probe:
            run_probe = True
        else:
            run_probe = bool(
                effective_round <= 1
                or spectral_dispersion > self.gram_dispersion_thresh
                or (np.max(z_norm_arr) >= self.anomaly_z_threshold)
                or cross_stage_trigger
                or rep_entropy_delta > self.rep_entropy_delta_thresh
                or (effective_round % self.probe_refresh_interval == 0)
            )

        # ------------------------------------------------------------------
        # Step 3: Functional Probe Evaluation (Stage 1 Functional View + Stage 2 Metrics)
        # ------------------------------------------------------------------
        probe_ran = False
        func_vectors: Dict[Any, np.ndarray] = {}
        func_norms = np.zeros(n_valid, dtype=np.float64)
        probe_loss_deltas = np.zeros(n_valid, dtype=np.float64)
        bc_shifts = np.zeros(n_valid, dtype=np.float64)
        margin_gains = np.zeros(n_valid, dtype=np.float64)
        entropy_drops = np.zeros(n_valid, dtype=np.float64)

        if run_probe and can_probe:
            X_root_all = np.asarray(server_root_data[0], dtype=np.float32)
            y_root_all = np.asarray(server_root_data[1], dtype=np.int64).reshape(-1)
            arch_spec = _parse_fast_arch(global_weights, X_root_all.shape[1]) if X_root_all.ndim == 2 else None
            if arch_spec is not None:
                base_root_logits = _eval_fast_arch(arch_spec, global_weights, X_root_all)
            else:
                base_root_logits = self._eval_logits(global_weights, X_root_all, forward_fn=forward_fn)
            if base_root_logits is not None and base_root_logits.shape[0] == len(X_root_all):
                probe_idx = self._select_probe_indices(
                    X_root_all, y_root_all, base_root_logits, self.probe_batch_size
                )
                X_probe = X_root_all[probe_idx]
                y_probe = y_root_all[probe_idx]
                L0 = base_root_logits[probe_idx]
                n_probe, n_classes = L0.shape
                p0, log_p0, H0 = _softmax_and_entropy(L0)
                valid_y_mask = (y_probe >= 0) & (y_probe < n_classes)
                valid_y_idx = np.flatnonzero(valid_y_mask)
                valid_y_vals = y_probe[valid_y_idx]
                if valid_y_idx.size > 0:
                    ell0 = float(np.mean(-log_p0[valid_y_idx, valid_y_vals]))
                else:
                    ell0 = 0.0

                atk_mask = (y_probe != 0) & valid_y_mask
                class_indices_map: Dict[int, np.ndarray] = {}
                for cls_id in np.unique(y_probe[atk_mask]):
                    class_indices_map[int(cls_id)] = np.flatnonzero(y_probe == int(cls_id))

                # Vectorized baseline margins per probe sample
                base_margins = np.zeros(n_probe, dtype=np.float64)
                if n_classes > 1 and valid_y_idx.size > 0:
                    tmp0 = L0[valid_y_idx].copy()
                    tmp0[np.arange(valid_y_idx.size), valid_y_vals] = -np.inf
                    base_margins[valid_y_idx] = L0[valid_y_idx, valid_y_vals] - np.max(tmp0, axis=1)

                all_eval_ok = True
                for row, cid in enumerate(valid_ids):
                    if arch_spec is not None and (not sparse_mode):
                        Li = _eval_fast_arch_from_delta(
                            arch_spec, global_weights, slice_map, dense_matrix[row], X_probe
                        )
                    elif arch_spec is not None and sparse_mode:
                        nz_idx, nz_val = valid_sparse[cid]
                        w_i = self._reconstruct_weights_from_sparse(
                            global_weights, float_keys, key_slices, nz_idx, nz_val
                        )
                        Li = _eval_fast_arch(arch_spec, w_i, X_probe)
                    else:
                        if sparse_mode:
                            nz_idx, nz_val = valid_sparse[cid]
                            w_i = self._reconstruct_weights_from_sparse(
                                global_weights, float_keys, key_slices, nz_idx, nz_val
                            )
                        else:
                            w_i = self._reconstruct_weights_from_flat(
                                global_weights,
                                float_keys,
                                global_flat_f32.astype(np.float64),
                                dense_matrix[row].astype(np.float64),
                            )
                        Li = self._eval_logits(w_i, X_probe, forward_fn=forward_fn)
                    if Li is None or Li.shape != L0.shape:
                        all_eval_ok = False
                        break
                    Si = Li - L0
                    s_flat = Si.reshape(-1)
                    func_vectors[cid] = s_flat
                    func_norms[row] = float(np.linalg.norm(s_flat))

                    pi, log_pi, Hi = _softmax_and_entropy(Li)
                    if valid_y_idx.size > 0:
                        elli = float(np.mean(-log_pi[valid_y_idx, valid_y_vals]))
                    else:
                        elli = 0.0
                    probe_loss_deltas[row] = elli - ell0

                    if np.any(atk_mask):
                        bc_shifts[row] = float(
                            np.mean(np.maximum(0.0, pi[atk_mask, 0] - p0[atk_mask, 0]))
                        )

                    if class_indices_map and n_classes > 1:
                        tmp_i = Li.copy()
                        if valid_y_idx.size > 0:
                            tmp_i[valid_y_idx, valid_y_vals] = -np.inf
                            margins_i = Li[valid_y_idx, valid_y_vals] - np.max(tmp_i[valid_y_idx], axis=1)
                            all_m_gains = np.zeros(n_probe, dtype=np.float64)
                            all_m_gains[valid_y_idx] = margins_i - base_margins[valid_y_idx]
                        else:
                            all_m_gains = np.zeros(n_probe, dtype=np.float64)

                        best_mg = -np.inf
                        best_er = -np.inf
                        for c_indices in class_indices_map.values():
                            mg_k = float(np.mean(all_m_gains[c_indices]))
                            er_k = float(np.mean(H0[c_indices] - Hi[c_indices]))
                            if mg_k > best_mg:
                                best_mg = mg_k
                            if er_k > best_er:
                                best_er = er_k
                        margin_gains[row] = best_mg if np.isfinite(best_mg) else 0.0
                        entropy_drops[row] = best_er if np.isfinite(best_er) else 0.0

                probe_ran = all_eval_ok
                if not probe_ran:
                    func_vectors.clear()
                    func_norms.fill(0.0)
                    probe_loss_deltas.fill(0.0)
                    bc_shifts.fill(0.0)
                    margin_gains.fill(0.0)
                    entropy_drops.fill(0.0)

        z_func_arr = (
            self._robust_upper_z(func_norms) if probe_ran else np.zeros(n_valid, dtype=np.float64)
        )
        z_loss_arr = (
            self._robust_upper_z(np.maximum(0.0, probe_loss_deltas))
            if probe_ran
            else np.zeros(n_valid, dtype=np.float64)
        )
        z_bc_arr = (
            self._robust_upper_z(bc_shifts) if probe_ran else np.zeros(n_valid, dtype=np.float64)
        )

        # ------------------------------------------------------------------
        # Step 4: Stage 1 Outlier Flagging + Stage 2 Oracle-Free Shield & Beta-Binomial
        # ------------------------------------------------------------------
        diagnostics: Dict[Any, Dict[str, Any]] = {
            cid: {"invalid_update": invalid_reasons[cid]} for cid in invalid_reasons
        }
        shielded_clients: List[Any] = []
        flagged_clients = set(invalid_reasons)
        instant_mal_candidates: List[Tuple[Any, float]] = []
        temporal_mal_candidates: List[Tuple[Any, float]] = []

        for row, cid in enumerate(valid_ids):
            z_norm = float(z_norm_arr[row])
            z_spec = float(z_spec_arr[row])
            z_ang = float(z_ang_arr[row])
            z_func = float(z_func_arr[row])
            z_loss = float(z_loss_arr[row])
            z_bc = float(z_bc_arr[row])
            bc_i = float(bc_shifts[row])
            d_loss_i = float(probe_loss_deltas[row])
            mg_i = float(margin_gains[row])
            er_i = float(entropy_drops[row])
            rcos = root_cosines.get(cid)

            if self.enable_stage1_screening:
                param_votes = int(
                    (z_norm >= self.anomaly_z_threshold)
                    + (z_spec >= self.anomaly_z_threshold)
                    + (z_ang >= self.anomaly_z_threshold)
                )
                max_param_z = max(z_norm, z_spec, z_ang)
                param_outlier = bool(
                    param_votes >= 2 or max_param_z >= 2.0 * self.anomaly_z_threshold
                )
                func_outlier = bool(
                    probe_ran
                    and (
                        z_func >= self.anomaly_z_threshold
                        and z_loss >= self.anomaly_z_threshold
                    )
                )
            else:
                param_votes = 0
                max_param_z = 0.0
                param_outlier = False
                func_outlier = False

            shield_eligible = False
            bc_mal = False
            if probe_ran:
                shield_eligible = bool(
                    (mg_i >= self.margin_gain_thresh or er_i >= self.entropy_drop_thresh)
                    and (bc_i <= self.benign_collapse_max)
                    and (d_loss_i <= self.loss_explosion_max)
                )
                bc_mal = bool(
                    (bc_i > self.benign_collapse_reject_thresh)
                    or (d_loss_i > self.loss_explosion_max)
                    or (z_bc >= self.anomaly_z_threshold and bc_i > 0.03)
                )

            is_shielded = False
            instant_mal = False

            if self.enable_stage2_shield:
                if (param_outlier or func_outlier) and (not bc_mal) and shield_eligible:
                    is_shielded = True
                    shielded_clients.append(cid)
                elif bc_mal or param_outlier or func_outlier:
                    instant_mal = True

                # Cross-round Beta-Binomial temporal evidence for slow_drift.
                # Partial suspicion from z_spec >= 1.5 / neg root cos / persistent BC > 0.02
                # is restricted strictly to probed rounds where `not shield_eligible` was verified.
                non_iso_spec = spectral_dispersion > max(0.18, 1.5 / max(n_valid - 1, 1))
                if instant_mal:
                    obs = 1.0
                elif probe_ran and (not shield_eligible):
                    partial_signals = 0
                    if z_spec >= 1.5 and (non_iso_spec or (rcos is not None and rcos < -1e-6) or bc_i > 0.02):
                        partial_signals += 1
                    if rcos is not None and rcos < -1e-6:
                        partial_signals += 1
                    if bc_i > 0.02:
                        partial_signals += 1
                    if partial_signals >= 2:
                        obs = 0.90
                    elif partial_signals == 1:
                        obs = 0.78
                    else:
                        obs = 0.0
                else:
                    obs = 0.0

                alpha_prev = self._beta_alpha.get(cid, 1.0)
                beta_prev = self._beta_beta.get(cid, 1.0)
                alpha_new = self.temporal_beta_decay * alpha_prev + obs
                beta_new = self.temporal_beta_decay * beta_prev + (1.0 - obs)
                self._beta_alpha[cid] = float(alpha_new)
                self._beta_beta[cid] = float(beta_new)
                post_prob = float(alpha_new / max(alpha_new + beta_new, 1e-12))

                if instant_mal:
                    flagged_clients.add(cid)
                    score = float(z_norm + z_spec + z_ang + z_func + z_loss + 5.0 * bc_i + max(0.0, d_loss_i))
                    instant_mal_candidates.append((cid, score))
                elif (not is_shielded) and post_prob >= self.temporal_reject_prob:
                    flagged_clients.add(cid)
                    temporal_mal_candidates.append((cid, post_prob + 0.1 * z_spec))
                elif is_shielded:
                    flagged_clients.add(cid)
            else:
                # Stage 2 disabled (ablation): reject parameter/functional outliers directly
                post_prob = 0.5
                if param_outlier or func_outlier or bc_mal:
                    instant_mal = True
                    flagged_clients.add(cid)
                    score = float(z_norm + z_spec + z_ang + z_func + z_loss)
                    instant_mal_candidates.append((cid, score))

            diagnostics[cid] = {
                "raw_norm": float(raw_norms[cid]),
                "log_norm_z": z_norm,
                "spectral_gram_z": z_spec,
                "angular_z": z_ang,
                "func_shift_z": z_func,
                "probe_loss_z": z_loss,
                "benign_collapse_shift": bc_i,
                "benign_collapse_z": z_bc,
                "probe_loss_delta": d_loss_i,
                "minority_margin_gain": mg_i,
                "minority_entropy_drop": er_i,
                "root_grad_cosine": rcos,
                "param_outlier": param_outlier,
                "func_outlier": func_outlier,
                "shield_eligible": shield_eligible,
                "shielded": is_shielded,
                "bc_mal": bc_mal,
                "beta_posterior_prob": float(post_prob),
                "anomaly_score": float(
                    max(z_norm, z_spec, z_ang, z_func, z_loss, z_bc)
                    if self.enable_stage1_screening
                    else float(z_bc)
                ),
            }

        self._prev_rep_entropy = self._reputation_entropy(valid_ids)

        max_reject_count = min(
            self.max_rejections,
            int(np.floor(self.max_rejection_fraction * n_valid)),
        )
        instant_mal_candidates.sort(key=lambda item: (-item[1], repr(item[0])))
        temporal_mal_candidates.sort(key=lambda item: (-item[1], repr(item[0])))
        combined_candidates = instant_mal_candidates + [
            item
            for item in temporal_mal_candidates
            if item[0] not in {c for c, _ in instant_mal_candidates}
        ]
        rejected_for_anomaly = [cid for cid, _ in combined_candidates[:max_reject_count]]
        rejected_set = set(rejected_for_anomaly) | set(invalid_reasons)
        accepted_ids = [cid for cid in valid_ids if cid not in rejected_set]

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
                "facs_fl": {
                    "round_idx": effective_round,
                    "rejection_limit": int(max_reject_count),
                    "rejected_for_anomaly": rejected_for_anomaly,
                    "rejected_for_invalid_update": self._ordered_ids(list(invalid_reasons)),
                    "shielded_clients": self._ordered_ids(shielded_clients),
                    "probed": probe_ran,
                    "sparse_mode": sparse_mode,
                    "spectral_dispersion": float(spectral_dispersion),
                    "stage_flags": self._stage_flags(),
                },
            }

        # ------------------------------------------------------------------
        # Step 5: Stage 3 — Functional De-Collusion, Shield-Gated Coordinate Surgery,
        #                   Shielded Coherence Rule, and Alignment-Gated Momentum
        # ------------------------------------------------------------------
        n_acc = len(accepted_ids)
        accepted_rows = [valid_ids.index(cid) for cid in accepted_ids]
        shielded_set = set(shielded_clients) & set(accepted_ids)

        if self.enable_stage3_surgery:
            # 5a. Functional Cosine Voter Splitting
            if n_acc == 1:
                weights = np.ones(1, dtype=np.float64)
            else:
                if probe_ran and all(cid in func_vectors for cid in accepted_ids):
                    f_mat = np.stack([func_vectors[cid] for cid in accepted_ids], axis=0)
                    f_norms = np.linalg.norm(f_mat, axis=1)
                    f_gram = f_mat @ f_mat.T
                    denom = np.outer(f_norms, f_norms)
                    cos_mat = np.where(denom > 1e-12, f_gram / np.maximum(denom, 1e-12), 0.0)
                    zero_norms = f_norms <= 1e-12
                    if np.any(zero_norms):
                        both_zero = np.outer(zero_norms, zero_norms)
                        cos_mat = np.where(both_zero, 1.0, cos_mat)
                else:
                    sub_gram = gram_raw[np.ix_(accepted_rows, accepted_rows)]
                    p_norms = np.sqrt(np.maximum(0.0, np.diag(sub_gram)))
                    denom = np.outer(p_norms, p_norms)
                    cos_mat = np.where(denom > 1e-12, sub_gram / np.maximum(denom, 1e-12), 0.0)
                    zero_norms = p_norms <= 1e-12
                    if np.any(zero_norms):
                        both_zero = np.outer(zero_norms, zero_norms)
                        cos_mat = np.where(both_zero, 1.0, cos_mat)

                np.fill_diagonal(cos_mat, 1.0)
                pos_cos = np.clip(cos_mat, 0.0, 1.0)
                voter_sums = np.maximum(1.0, np.sum(pos_cos, axis=1))
                raw_w = 1.0 / voter_sums
                weights = raw_w / np.sum(raw_w)

            # 5b. Shield-Gated Coordinate Surgery (on active union in sparse mode)
            surgery_count = 0
            if sparse_mode:
                if len(accepted_ids) == n_valid:
                    acc_union = active_union
                    acc_sub = active_submatrix
                    acc_med_sub = cohort_med_active
                else:
                    acc_idx_list = [valid_sparse[cid][0] for cid in accepted_ids]
                    acc_union = (
                        np.unique(np.concatenate(acc_idx_list))
                        if acc_idx_list
                        else np.zeros(0, dtype=np.int64)
                    )
                    if acc_union.size > 0:
                        acc_sub = csr_mat[accepted_rows, :][:, acc_union].toarray()
                        acc_med_sub = _fast_col_median(acc_sub)
                    else:
                        acc_sub = np.zeros((n_acc, 0), dtype=np.float64)
                        acc_med_sub = np.zeros(0, dtype=np.float64)

                if acc_union.size > 0 and n_acc > 1 and self.dominance_mad_multiplier >= 0.0:
                    acc_mad_sub = _fast_col_median(np.abs(acc_sub - acc_med_sub[None, :]))
                    bound_sub = self.dominance_mad_multiplier * np.maximum(
                        1.4826 * acc_mad_sub, 1e-8
                    )
                    surg_sub = np.empty_like(acc_sub)
                    for pos, cid in enumerate(accepted_ids):
                        if cid in shielded_set:
                            surg_sub[pos] = acc_sub[pos]
                        else:
                            dev = acc_sub[pos] - acc_med_sub
                            clipped_dev = np.clip(dev, -bound_sub, bound_sub)
                            surgery_count += int(np.count_nonzero(clipped_dev != dev))
                            surg_sub[pos] = acc_med_sub + clipped_dev
                    agg_sub = weights @ surg_sub
                else:
                    agg_sub = weights @ acc_sub if acc_union.size > 0 else np.zeros(0, dtype=np.float64)

                aggregate_delta = np.zeros(total_dim, dtype=np.float64)
                if acc_union.size > 0:
                    aggregate_delta[acc_union] = agg_sub
                cohort_median_full = np.zeros(total_dim, dtype=np.float64)
                if acc_union.size > 0:
                    cohort_median_full[acc_union] = acc_med_sub
            else:
                if n_acc == n_valid:
                    acc_mat = dense_matrix
                    acc_med = cohort_med_full
                else:
                    acc_mat = dense_matrix[accepted_rows]
                    acc_med = _fast_col_median(acc_mat)

                if n_acc > 1:
                    acc_mad = _fast_col_median(np.abs(acc_mat - acc_med[None, :]))
                    bound = self.dominance_mad_multiplier * np.maximum(1.4826 * acc_mad, 1e-8)
                    surg_mat = np.empty_like(acc_mat)
                    for pos, cid in enumerate(accepted_ids):
                        if cid in shielded_set:
                            surg_mat[pos] = acc_mat[pos]
                        else:
                            dev = acc_mat[pos] - acc_med
                            clipped_dev = np.clip(dev, -bound, bound)
                            surgery_count += int(np.count_nonzero(clipped_dev != dev))
                            surg_mat[pos] = acc_med + clipped_dev
                    aggregate_delta = (weights.astype(np.float32) @ surg_mat).astype(np.float64)
                else:
                    aggregate_delta = acc_mat[0].astype(np.float64)
                cohort_median_full = acc_med.astype(np.float64)

            # 5c. Shielded Coherence Rule: skip coherence restoration on shielded minority rounds
            coherence_restored_layers: List[str] = []
            coherence_skipped_for_shield = bool(len(shielded_set) > 0)
            if not coherence_skipped_for_shield and n_acc > 1:
                for key, start, end, _shape, _dt in key_slices:
                    layer_d = aggregate_delta[start:end]
                    ref_d = cohort_median_full[start:end]
                    restored, _mult, changed = self._restore_layer_coherence(layer_d, ref_d)
                    if changed:
                        aggregate_delta[start:end] = restored
                        coherence_restored_layers.append(key)

            # 5d. Alignment-Gated Layer Momentum
            momentum_alignments: Dict[str, Optional[float]] = {}
            for key, start, end, _shape, _dt in key_slices:
                current = aggregate_delta[start:end].copy()
                prev = self._momentum.get(key)
                if prev is None or prev.shape != current.shape:
                    aligned = current
                    alignment: Optional[float] = None
                else:
                    alignment = self._cosine(current, prev)
                    if alignment >= self.momentum_alignment_threshold:
                        aligned = (
                            (1.0 - self.momentum_beta) * current
                            + self.momentum_beta * prev
                        )
                    else:
                        aligned = current
                aggregate_delta[start:end] = aligned
                self._momentum[key] = aligned.copy()
                momentum_alignments[key] = alignment
        else:
            # Stage 3 disabled (ablation): uniform averaging, no surgery, no momentum
            weights = np.full(n_acc, 1.0 / n_acc, dtype=np.float64)
            surgery_count = 0
            coherence_restored_layers = []
            coherence_skipped_for_shield = False
            momentum_alignments = {}
            self._momentum.clear()
            if sparse_mode:
                aggregate_delta = np.zeros(total_dim, dtype=np.float64)
                for pos, cid in enumerate(accepted_ids):
                    idx_arr, val_arr = valid_sparse[cid]
                    if idx_arr.size > 0:
                        aggregate_delta[idx_arr] += weights[pos] * val_arr
            else:
                acc_mat = dense_matrix[accepted_rows]
                aggregate_delta = (weights.astype(np.float32) @ acc_mat).astype(np.float64)

        # Apply aggregate delta to global weights (preserving non-floating buffers & dtypes)
        for key, start, end, shape, dtype in key_slices:
            layer_delta = aggregate_delta[start:end].reshape(shape)
            base_arr = np.asarray(global_weights[key], dtype=np.float64)
            output[key] = (base_arr + layer_delta).astype(dtype)

        accepted_weight_map = {cid: float(weights[pos]) for pos, cid in enumerate(accepted_ids)}
        trust_scores = {
            cid: accepted_weight_map.get(cid, 0.0) for cid in client_ids
        }
        anomaly_scores_map = {
            cid: float(diagnostics[cid].get("anomaly_score", 0.0)) for cid in valid_ids
        }

        metadata: Dict[str, Any] = {
            "cohort_status": "aggregated",
            "accepted_clients": accepted_ids,
            "rejected_clients": self._ordered_ids(list(rejected_set)),
            "flagged_clients": self._ordered_ids(list(flagged_clients)),
            "invalid_clients": self._ordered_ids(list(invalid_reasons)),
            "pardoned_clients": self._ordered_ids(list(shielded_set)),
            "rejection_reasons": invalid_reasons,
            "trust_scores": trust_scores,
            "anomaly_scores": anomaly_scores_map,
            "diagnostics": diagnostics,
            "available_client_ids": client_ids,
            "facs_fl": {
                "round_idx": effective_round,
                "rejection_limit": int(max_reject_count),
                "rejected_for_anomaly": rejected_for_anomaly,
                "rejected_for_invalid_update": self._ordered_ids(list(invalid_reasons)),
                "shielded_clients": self._ordered_ids(list(shielded_set)),
                "probed": probe_ran,
                "sparse_mode": sparse_mode,
                "avg_nonzero_density": float(avg_density),
                "spectral_dispersion": float(spectral_dispersion),
                "voter_weights": accepted_weight_map,
                "surgery_coordinate_count": int(surgery_count),
                "coherence_restored_layers": coherence_restored_layers,
                "coherence_restoration_skipped_for_shield": coherence_skipped_for_shield,
                "momentum_alignment": momentum_alignments,
                "beta_posterior_probs": {
                    cid: float(
                        self._beta_alpha.get(cid, 1.0)
                        / max(self._beta_alpha.get(cid, 1.0) + self._beta_beta.get(cid, 1.0), 1e-12)
                    )
                    for cid in valid_ids
                },
                "stage_flags": self._stage_flags(),
            },
        }
        return output, metadata
