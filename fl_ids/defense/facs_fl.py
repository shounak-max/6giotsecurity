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
import math
import re

import numpy as np
from scipy import sparse as sp
from scipy.special import erf

try:
    import torch as _torch

    _HAS_TORCH_GELU = hasattr(_torch.nn.functional, "gelu")
except Exception:  # pragma: no cover
    _torch = None
    _HAS_TORCH_GELU = False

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
    if not np.all(np.isfinite(arr)):
        arr = np.where(np.isfinite(arr), arr, 0.0)
    max_val = np.max(arr, axis=-1, keepdims=True)
    shifted = np.clip(arr - max_val, -80.0, 0.0)
    exp_s = np.exp(shifted)
    sum_exp = np.maximum(np.sum(exp_s, axis=-1, keepdims=True), 1e-30)
    lse = max_val + np.log(sum_exp)
    log_probs = arr - lse
    probs = exp_s / sum_exp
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
    xc = x - mean
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    normed = xc / np.sqrt(var + np.float32(eps))
    if weight is not None:
        normed = normed * np.asarray(weight, dtype=x.dtype)
    if bias is not None:
        normed = normed + np.asarray(bias, dtype=x.dtype)
    return normed


_SQRT1_2_F32 = np.float32(0.7071067811865475)
_HALF_F32 = np.float32(0.5)
_ONE_F32 = np.float32(1.0)


def _gelu(x: np.ndarray) -> np.ndarray:
    """Exact PyTorch nn.GELU(approximate='none') activation."""
    if _HAS_TORCH_GELU and x.dtype == np.float32:
        arr = np.ascontiguousarray(x)
        return _torch.nn.functional.gelu(_torch.from_numpy(arr)).numpy()
    if x.dtype == np.float32:
        return _HALF_F32 * x * (_ONE_F32 + erf(x * _SQRT1_2_F32))
    return 0.5 * x * (1.0 + erf(x * 0.7071067811865475))


def _batcher_sort_pairs(n: int) -> Tuple[Tuple[int, int], ...]:
    """Generates exact Batcher odd-even mergesort compare-and-swap pairs for n items."""
    pow2 = 1
    while pow2 < n:
        pow2 *= 2
    pairs: List[Tuple[int, int]] = []

    def _oe_merge(lo: int, m: int, r: int) -> None:
        step = r * 2
        if step < m:
            _oe_merge(lo, m, step)
            _oe_merge(lo + r, m, step)
            for i in range(lo + r, lo + m - r, step):
                if i + r < n:
                    pairs.append((i, i + r))
        elif lo + r < n:
            pairs.append((lo, lo + r))

    def _oe_sort(lo: int, m: int) -> None:
        if m > 1:
            half = m // 2
            _oe_sort(lo, half)
            _oe_sort(lo + half, half)
            _oe_merge(lo, m, 1)

    _oe_sort(0, pow2)
    # Prune trailing compare-and-swap pairs that cannot influence median wire(s)
    mid_lo = (n - 1) // 2
    mid_hi = n // 2
    needed = {mid_lo, mid_hi}
    kept_rev: List[Tuple[int, int]] = []
    for i, j in reversed(pairs):
        if i in needed or j in needed:
            kept_rev.append((i, j))
            needed.add(i)
            needed.add(j)
    kept_rev.reverse()
    return tuple(kept_rev)


_SORT_NETWORKS: Dict[int, Tuple[Tuple[int, int], ...]] = {
    n: _batcher_sort_pairs(n) for n in range(2, 17)
}


def _fast_col_median(
    mat: np.ndarray,
    inplace: bool = False,
    work_buf: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact column-wise median using vectorized SIMD Batcher sorting networks for n <= 16."""
    n_rows, n_cols = mat.shape
    if n_rows == 0:
        return np.zeros(n_cols, dtype=mat.dtype)
    if n_rows == 1:
        return mat[0] if inplace else mat[0].copy()
    if n_cols == 0:
        return np.zeros(0, dtype=mat.dtype)
    if n_rows in _SORT_NETWORKS:
        if work_buf is not None and work_buf.shape[0] > n_rows and work_buf.shape[1] >= n_cols and work_buf.dtype == mat.dtype:
            if inplace:
                rows = [mat[i] for i in range(n_rows)]
            else:
                wb = work_buf[:n_rows, :n_cols]
                np.copyto(wb, mat)
                rows = [wb[i] for i in range(n_rows)]
            tmp = work_buf[n_rows, :n_cols]
        else:
            rows = [mat[i] if inplace else mat[i].copy() for i in range(n_rows)]
            tmp = np.empty_like(rows[0])
        for i, j in _SORT_NETWORKS[n_rows]:
            a = rows[i]
            b = rows[j]
            np.minimum(a, b, out=tmp)
            np.maximum(a, b, out=rows[j])
            rows[i], tmp = tmp, rows[i]
        mid = n_rows // 2
        if n_rows % 2 == 1:
            return rows[mid]
        return (
            np.float32(0.5) * (rows[mid - 1] + rows[mid])
            if mat.dtype == np.float32
            else 0.5 * (rows[mid - 1] + rows[mid])
        )
    sorted_t = np.sort(np.ascontiguousarray(mat.T), axis=1)
    mid = n_rows // 2
    if n_rows % 2 == 1:
        return sorted_t[:, mid].copy()
    return (0.5 * (sorted_t[:, mid - 1] + sorted_t[:, mid])).copy()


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


def _eval_fast_arch_chunk(
    arch_spec: Tuple[str, Any],
    weights_dict: Mapping[str, np.ndarray],
    X_f32: np.ndarray,
) -> np.ndarray:
    """Runs forward pass on a small batch (<=64 rows)."""
    kind, spec = arch_spec
    if _HAS_TORCH_GELU:
        _F = _torch.nn.functional

        def _tw(key: str) -> "_torch.Tensor":
            return _torch.from_numpy(np.ascontiguousarray(weights_dict[key], dtype=np.float32))

        def _topt(key: str) -> Optional["_torch.Tensor"]:
            if key not in weights_dict:
                return None
            return _tw(key)

        with _torch.inference_mode():
            h = _torch.from_numpy(np.ascontiguousarray(X_f32, dtype=np.float32))
            if kind == "resnet":
                h = _F.linear(h, _tw("input_proj.0.weight"), _topt("input_proj.0.bias"))
                if "input_proj.1.weight" in weights_dict:
                    w1 = _tw("input_proj.1.weight")
                    h = _F.layer_norm(h, (h.shape[-1],), w1, _topt("input_proj.1.bias"), 1e-5)
                h = _F.gelu(h)
                for b_idx in spec:
                    prefix = f"blocks.{b_idx}"
                    res = h
                    u = h
                    if f"{prefix}.norm.weight" in weights_dict:
                        nw = _tw(f"{prefix}.norm.weight")
                        u = _F.layer_norm(u, (u.shape[-1],), nw, _topt(f"{prefix}.norm.bias"), 1e-5)
                    u = _F.linear(u, _tw(f"{prefix}.fc1.weight"), _topt(f"{prefix}.fc1.bias"))
                    u = _F.gelu(u)
                    u = _F.linear(u, _tw(f"{prefix}.fc2.weight"), _topt(f"{prefix}.fc2.bias"))
                    h = res + u
                fn_w = _topt("final_norm.weight")
                if fn_w is not None:
                    h = _F.layer_norm(h, (h.shape[-1],), fn_w, _topt("final_norm.bias"), 1e-5)
                else:
                    h = _F.layer_norm(h, (h.shape[-1],), None, None, 1e-5)
                logits = _F.linear(h, _tw("classifier.weight"), _topt("classifier.bias"))
                return logits.numpy().astype(np.float64)

            for op, idx, ln_idx in spec:
                if op == "linear_relu":
                    h = _F.linear(
                        h,
                        _tw(f"feature_extractor.{idx}.weight"),
                        _topt(f"feature_extractor.{idx}.bias"),
                    )
                    if ln_idx is not None:
                        h = _F.layer_norm(
                            h,
                            (h.shape[-1],),
                            _tw(f"feature_extractor.{ln_idx}.weight"),
                            _topt(f"feature_extractor.{ln_idx}.bias"),
                            1e-5,
                        )
                    h = _F.relu(h)
                else:
                    h = _F.layer_norm(
                        h,
                        (h.shape[-1],),
                        _tw(f"feature_extractor.{idx}.weight"),
                        _topt(f"feature_extractor.{idx}.bias"),
                        1e-5,
                    )
            logits = _F.linear(h, _tw("classifier.weight"), _topt("classifier.bias"))
            return logits.numpy().astype(np.float64)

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


def _eval_fast_arch(
    arch_spec: Tuple[str, Any],
    weights_dict: Mapping[str, np.ndarray],
    X_f32: np.ndarray,
) -> np.ndarray:
    """Chunks >64-row batches into <=64-row slices to limit OpenBLAS thread overhead."""
    n = X_f32.shape[0]
    if n <= 64:
        return _eval_fast_arch_chunk(arch_spec, weights_dict, X_f32)
    return np.vstack(
        [_eval_fast_arch_chunk(arch_spec, weights_dict, X_f32[i : i + 64]) for i in range(0, n, 64)]
    )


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


def _eval_fast_arch_batch_deltas(
    arch_spec: Tuple[str, Any],
    base_weights: Mapping[str, np.ndarray],
    slice_map: Mapping[str, Tuple[int, int, Tuple[int, ...]]],
    deltas_f32: np.ndarray,
    X_f32: np.ndarray,
) -> np.ndarray:
    """Batched 3D forward pass over all N clients simultaneously."""
    n_clients = deltas_f32.shape[0]
    kind, spec = arch_spec

    def _wb(key: str) -> np.ndarray:
        raw_w = base_weights[key]
        if isinstance(raw_w, np.ndarray) and raw_w.dtype == np.float32:
            base = raw_w[None, ...]
        else:
            base = np.asarray(raw_w, dtype=np.float32)[None, ...]
        if key in slice_map:
            s, e, shp = slice_map[key]
            return base + deltas_f32[:, s:e].reshape((n_clients,) + shp)
        return np.broadcast_to(base, (n_clients,) + base.shape[1:])

    def _opt_wb(key: str) -> Optional[np.ndarray]:
        if key not in base_weights:
            return None
        return _wb(key)

    kind, spec = arch_spec
    X_b = X_f32[None, :, :]
    if kind == "resnet":
        h = np.matmul(X_b, np.swapaxes(_wb("input_proj.0.weight"), -1, -2))
        b_in = _opt_wb("input_proj.0.bias")
        if b_in is not None:
            h = h + b_in[:, None, :]
        if "input_proj.1.weight" in base_weights:
            ln_w = _opt_wb("input_proj.1.weight")
            ln_b = _opt_wb("input_proj.1.bias")
            h = _layer_norm(
                h,
                ln_w[:, None, :] if ln_w is not None else None,
                ln_b[:, None, :] if ln_b is not None else None,
            )
        h = _gelu(h).astype(np.float32, copy=False)

        for b_idx in spec:
            prefix = f"blocks.{b_idx}"
            res = h
            u = h
            if f"{prefix}.norm.weight" in base_weights:
                ln_w = _opt_wb(f"{prefix}.norm.weight")
                ln_b = _opt_wb(f"{prefix}.norm.bias")
                u = _layer_norm(
                    u,
                    ln_w[:, None, :] if ln_w is not None else None,
                    ln_b[:, None, :] if ln_b is not None else None,
                )
            u = np.matmul(u, np.swapaxes(_wb(f"{prefix}.fc1.weight"), -1, -2))
            fc1_b = _opt_wb(f"{prefix}.fc1.bias")
            if fc1_b is not None:
                u = u + fc1_b[:, None, :]
            u = _gelu(u).astype(np.float32, copy=False)
            u = np.matmul(u, np.swapaxes(_wb(f"{prefix}.fc2.weight"), -1, -2))
            fc2_b = _opt_wb(f"{prefix}.fc2.bias")
            if fc2_b is not None:
                u = u + fc2_b[:, None, :]
            h = res + u

        fn_w = _opt_wb("final_norm.weight")
        fn_b = _opt_wb("final_norm.bias")
        h = _layer_norm(
            h,
            fn_w[:, None, :] if fn_w is not None else None,
            fn_b[:, None, :] if fn_b is not None else None,
        )
        logits = np.matmul(h, np.swapaxes(_wb("classifier.weight"), -1, -2))
        cls_b = _opt_wb("classifier.bias")
        if cls_b is not None:
            logits = logits + cls_b[:, None, :]
        return logits.astype(np.float64)

    # MLP
    h = np.broadcast_to(X_b, (n_clients, X_f32.shape[0], X_f32.shape[1]))
    for op, idx, ln_idx in spec:
        if op == "linear_relu":
            h = np.matmul(h, np.swapaxes(_wb(f"feature_extractor.{idx}.weight"), -1, -2))
            b = _opt_wb(f"feature_extractor.{idx}.bias")
            if b is not None:
                h = h + b[:, None, :]
            if ln_idx is not None:
                ln_w = _opt_wb(f"feature_extractor.{ln_idx}.weight")
                ln_b = _opt_wb(f"feature_extractor.{ln_idx}.bias")
                h = _layer_norm(
                    h,
                    ln_w[:, None, :] if ln_w is not None else None,
                    ln_b[:, None, :] if ln_b is not None else None,
                )
            h = np.maximum(h, np.float32(0.0))
        else:
            ln_w = _opt_wb(f"feature_extractor.{idx}.weight")
            ln_b = _opt_wb(f"feature_extractor.{idx}.bias")
            h = _layer_norm(
                h,
                ln_w[:, None, :] if ln_w is not None else None,
                ln_b[:, None, :] if ln_b is not None else None,
            )
    logits = np.matmul(h, np.swapaxes(_wb("classifier.weight"), -1, -2))
    cls_b = _opt_wb("classifier.bias")
    if cls_b is not None:
        logits = logits + cls_b[:, None, :]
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
        probe_batch_size: int = 16,
        anomaly_z_threshold: float = 2.8,
        max_rejection_fraction: float = 0.25,
        max_rejections: int = 2,
        benign_collapse_max: float = 0.08,
        benign_collapse_reject_thresh: float = 0.18,
        loss_explosion_max: float = 0.35,
        margin_gain_thresh: float = 0.02,
        entropy_drop_thresh: float = 0.02,
        dominance_mad_multiplier: float = 3.0,
        temporal_beta_decay: float = 0.80,
        temporal_reject_prob: float = 0.72,
        momentum_beta: float = 0.30,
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
        self._momentum_flat: Optional[np.ndarray] = None
        self._prev_rep_entropy: Optional[float] = None
        self._current_round: Optional[int] = None
        self._round_counter: int = 0
        self._cached_probe_idx: Optional[np.ndarray] = None
        self._cached_root_sig: Optional[Tuple[int, int, float]] = None
        self._cached_schema_sig: Optional[Tuple[Any, ...]] = None
        self._cached_schema: Optional[Any] = None
        self._cached_arch_sig: Optional[Tuple[Any, int]] = None
        self._cached_arch_spec: Optional[Any] = None
        self._buf_dense: Optional[np.ndarray] = None
        self._buf_work: Optional[np.ndarray] = None
        self._buf_dev: Optional[np.ndarray] = None
        self._buf_abs: Optional[np.ndarray] = None
        self._buf_med: Optional[np.ndarray] = None
        self._buf_agg: Optional[np.ndarray] = None
        self._buf_global: Optional[np.ndarray] = None
        self._buf_root: Optional[np.ndarray] = None
        self._buf_floor: Optional[np.ndarray] = None
        self._buf_cmed: Optional[np.ndarray] = None
        self._buf_acc_med: Optional[np.ndarray] = None

    def update_round(self, round_idx: int) -> None:
        """Record current federated round index without clearing temporal state."""
        self._current_round = int(round_idx)

    def reset_state(self) -> None:
        """Clear cross-round Beta-Binomial posteriors, momentum, and entropy history."""
        self._beta_alpha.clear()
        self._beta_beta.clear()
        self._momentum.clear()
        self._momentum_flat = None
        self._prev_rep_entropy = None
        self._current_round = None
        self._round_counter = 0
        self._cached_probe_idx = None
        self._cached_root_sig = None
        self._cached_schema_sig = None
        self._cached_schema = None
        self._cached_arch_sig = None
        self._cached_arch_spec = None
        self._buf_dense = None
        self._buf_work = None
        self._buf_dev = None
        self._buf_abs = None
        self._buf_med = None
        self._buf_agg = None
        self._buf_global = None
        self._buf_root = None
        self._buf_floor = None
        self._buf_cmed = None
        self._buf_acc_med = None

    def _get_scratch_buf(self, attr: str, shape: Tuple[int, int]) -> np.ndarray:
        buf = getattr(self, attr)
        if buf is None or buf.shape != shape or buf.dtype != np.float32:
            buf = np.empty(shape, dtype=np.float32)
            setattr(self, attr, buf)
        return buf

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
        """Positive robust deviations using a small scale floor for bounded-signal cohorts."""
        n = int(values.size)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        s = np.sort(values)
        mid = n // 2
        median = float(s[mid]) if (n & 1) else 0.5 * (float(s[mid - 1]) + float(s[mid]))
        abs_dev = np.sort(np.abs(values - median))
        mad = float(abs_dev[mid]) if (n & 1) else 0.5 * (float(abs_dev[mid - 1]) + float(abs_dev[mid]))
        scale = max(1.4826 * mad, 0.05 * abs(median), 1e-3)
        return np.maximum(0.0, (values - median) / scale)

    @staticmethod
    def _cosine(left: np.ndarray, right: np.ndarray) -> float:
        l_sq = float(np.dot(left, left))
        r_sq = float(np.dot(right, right))
        if l_sq <= 1e-24 and r_sq <= 1e-24:
            return 1.0
        if l_sq <= 1e-24 or r_sq <= 1e-24:
            return 0.0
        return float(
            np.clip(float(np.dot(left, right)) / math.sqrt(l_sq * r_sq), -1.0, 1.0)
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
        b_sq = float(np.dot(layer_delta, layer_delta))
        r_sq = float(np.dot(reference_delta, reference_delta))
        if b_sq <= 1e-24 or r_sq <= 1e-24:
            return layer_delta, 1.0, False
        before_norm = math.sqrt(b_sq)
        cos_val = float(
            np.clip(float(np.dot(layer_delta, reference_delta)) / math.sqrt(b_sq * r_sq), -1.0, 1.0)
        )
        if cos_val >= cosine_floor:
            return layer_delta, 1.0, False
        proposal = (1.0 - blend) * layer_delta + blend * reference_delta
        p_sq = float(np.dot(proposal, proposal))
        proposal_norm = math.sqrt(p_sq)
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

        output: Dict[str, np.ndarray] = {}
        schema_sig = tuple(
            (key, getattr(value, "shape", None), getattr(value, "dtype", None))
            for key, value in global_weights.items()
        )
        if schema_sig == self._cached_schema_sig and self._cached_schema is not None:
            float_keys, nonfloat_keys, key_slices, slice_map, total_dim = self._cached_schema
            for key in nonfloat_keys:
                output[key] = np.asarray(global_weights[key]).copy()
        else:
            float_keys = []
            nonfloat_keys: List[str] = []
            key_slices = []
            slice_map = {}
            offset = 0
            for key, value in global_weights.items():
                arr = np.asarray(value)
                if arr.dtype.kind == "f":
                    float_keys.append(key)
                    size = int(arr.size)
                    key_slices.append((key, offset, offset + size, arr.shape, arr.dtype))
                    slice_map[key] = (offset, offset + size, arr.shape)
                    offset += size
                else:
                    nonfloat_keys.append(key)
                    output[key] = arr.copy()
            total_dim = offset
            self._cached_schema_sig = schema_sig
            self._cached_schema = (float_keys, nonfloat_keys, key_slices, slice_map, total_dim)

        client_ids = self._ordered_ids(list(client_updates))
        if not client_ids or not float_keys:
            if any(not np.all(np.isfinite(np.asarray(global_weights[k]))) for k in float_keys):
                raise ValueError("global floating-point weights must be finite")
            for key in float_keys:
                output[key] = np.asarray(global_weights[key]).copy()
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

        global_flat_f32 = getattr(self, "_buf_global", None)
        if global_flat_f32 is None or global_flat_f32.shape != (total_dim,) or global_flat_f32.dtype != np.float32:
            global_flat_f32 = np.empty(total_dim, dtype=np.float32)
            self._buf_global = global_flat_f32
        fast_slices: List[Tuple[str, int, int, Tuple[int, ...], np.dtype, np.ndarray]] = []
        for key, s_idx, e_idx, shp, dt in key_slices:
            raw_g = global_weights[key]
            g_arr = raw_g if isinstance(raw_g, np.ndarray) else np.asarray(raw_g)
            g_view = global_flat_f32[s_idx:e_idx]
            if g_arr.dtype == np.float32:
                g_view[:] = g_arr.reshape(-1)
            else:
                if not np.all(np.isfinite(g_arr)):
                    raise ValueError("global floating-point weights must be finite")
                g_view[:] = g_arr.astype(np.float32, copy=False).reshape(-1)
            fast_slices.append((key, s_idx, e_idx, shp, dt, g_view))
        if not np.isfinite(global_flat_f32).all():
            raise ValueError("global floating-point weights must be finite")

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

        dense_pool = self._get_scratch_buf("_buf_dense", (len(client_ids), total_dim))
        dense_pool_pos = 0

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

            # Standard weight-dict update: validate and compute delta directly into preallocated float32 buffer
            delta_buf = dense_pool[dense_pool_pos]
            reason: Optional[str] = None
            for key, s_idx, e_idx, expected_shape, _dtype, g_view in fast_slices:
                if key not in update:
                    reason = "missing_float_tensor"
                    break
                raw_val = update[key]
                if isinstance(raw_val, np.ndarray):
                    val = raw_val
                else:
                    try:
                        val = np.asarray(raw_val)
                    except (TypeError, ValueError):
                        reason = "malformed_tensor"
                        break
                if val.shape != expected_shape:
                    reason = "shape_mismatch"
                    break
                if val.dtype.kind != "f":
                    reason = "non_float_client_tensor"
                    break
                if val.dtype == np.float32:
                    np.subtract(val.reshape(-1), g_view, out=delta_buf[s_idx:e_idx])
                else:
                    delta_buf[s_idx:e_idx] = (
                        val.astype(np.float32, copy=False).reshape(-1) - g_view
                    )
            if reason is not None:
                invalid_reasons[cid] = reason
                continue

            raw_norm_sq = float(np.dot(delta_buf, delta_buf))
            if not math.isfinite(raw_norm_sq):
                if not np.all(np.isfinite(delta_buf)):
                    invalid_reasons[cid] = "non_finite_update"
                    continue
                raw_norm = float(np.linalg.norm(delta_buf.astype(np.float64)))
            else:
                raw_norm = math.sqrt(raw_norm_sq)
            if raw_norm > self.client_clip_norm:
                delta_buf *= np.float32(self.client_clip_norm / raw_norm)
            raw_norms[cid] = raw_norm
            if total_dim > 4096:
                step_nz = max(1, total_dim // 1024)
                nnz_counts[cid] = int(np.count_nonzero(delta_buf[::step_nz]) * step_nz)
            else:
                nnz_counts[cid] = int(np.count_nonzero(delta_buf))
            valid_dense_ids.append(cid)
            dense_rows_f32.append(delta_buf)
            dense_pool_pos += 1

        valid_ids = [cid for cid in client_ids if cid in raw_norms]
        if not valid_ids:
            for key in float_keys:
                output[key] = np.asarray(global_weights[key]).copy()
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
        all_from_dense_pool = bool(len(valid_dense_ids) == n_valid and dense_pool_pos == n_valid)
        if all_from_dense_pool:
            dense_matrix = dense_pool[:n_valid]
        elif not sparse_mode:
            dense_matrix = self._get_scratch_buf("_buf_work", (n_valid, total_dim))
            for row, cid in enumerate(valid_ids):
                if cid in dense_by_cid:
                    dense_matrix[row] = dense_by_cid[cid]
                else:
                    row_arr = dense_matrix[row]
                    row_arr.fill(0.0)
                    idx_arr, val_arr = valid_sparse[cid]
                    if idx_arr.size > 0:
                        row_arr[idx_arr] = val_arr.astype(np.float32, copy=False)

        # ------------------------------------------------------------------
        # Step 2: Fast Gram, Spectral Dispersion, Parameter Screening & Adaptive Probe Check
        # ------------------------------------------------------------------
        use_sparse_csr = bool(sparse_mode and (not all_from_dense_pool))
        if use_sparse_csr:
            for cid in valid_ids:
                if cid not in valid_sparse:
                    d = dense_by_cid[cid]
                    nz_idx = np.flatnonzero(d)
                    valid_sparse[cid] = (
                        nz_idx.astype(np.int64, copy=False),
                        d[nz_idx],
                    )
            indptr = [0]
            indices_list: List[np.ndarray] = []
            data_list: List[np.ndarray] = []
            for cid in valid_ids:
                idx_arr, val_arr = valid_sparse[cid]
                indices_list.append(idx_arr)
                data_list.append(val_arr.astype(np.float32, copy=False))
                indptr.append(indptr[-1] + int(idx_arr.size))
            all_indices = np.concatenate(indices_list) if indices_list else np.zeros(0, dtype=np.int64)
            all_data = np.concatenate(data_list) if data_list else np.zeros(0, dtype=np.float32)
            csr_mat = sp.csr_matrix(
                (all_data, all_indices, np.asarray(indptr, dtype=np.int64)),
                shape=(n_valid, total_dim),
                dtype=np.float32,
            )
            gram_raw = (csr_mat @ csr_mat.T).toarray().astype(np.float64)
            if all_indices.size > 0 and total_dim > 0:
                union_mask = np.zeros(total_dim, dtype=bool)
                union_mask[all_indices] = True
                active_union = np.flatnonzero(union_mask)
            else:
                active_union = np.zeros(0, dtype=np.int64)
            if active_union.size > 0:
                active_submatrix = np.zeros((n_valid, active_union.size), dtype=np.float32)
                for row, cid in enumerate(valid_ids):
                    idx_arr, val_arr = valid_sparse[cid]
                    if idx_arr.size > 0:
                        local_cols = np.searchsorted(active_union, idx_arr)
                        active_submatrix[row, local_cols] = val_arr.astype(np.float32, copy=False)
            else:
                active_submatrix = np.zeros((n_valid, 0), dtype=np.float32)
            cohort_med_active = _fast_col_median(active_submatrix)
            med_dot_rows = (
                (active_submatrix @ cohort_med_active).astype(np.float64)
                if active_union.size > 0
                else np.zeros(n_valid, dtype=np.float64)
            )
            med_norm_sq = float(np.dot(cohort_med_active.astype(np.float64), cohort_med_active.astype(np.float64)))
            gram_centered = (
                gram_raw
                - med_dot_rows[:, None]
                - med_dot_rows[None, :]
                + med_norm_sq
            )
        else:
            gram_raw = (dense_matrix @ dense_matrix.T).astype(np.float64)
            med_buf = self._get_scratch_buf("_buf_med", (len(client_ids) + 1, min(total_dim, 131072) if total_dim > 131072 else total_dim))
            cohort_med_full = getattr(self, "_buf_cmed", None)
            if cohort_med_full is None or cohort_med_full.shape != (total_dim,) or cohort_med_full.dtype != np.float32:
                cohort_med_full = np.empty(total_dim, dtype=np.float32)
                self._buf_cmed = cohort_med_full
            if total_dim <= 131072:
                np.copyto(cohort_med_full, _fast_col_median(dense_matrix, work_buf=med_buf))
            else:
                np.copyto(cohort_med_full, _fast_col_median(dense_matrix))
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
                cos_v = min(1.0, max(-1.0, float(med_dot_rows[row]) / (c_norm * med_norm)))
            ang_dists[row] = 1.0 - cos_v
        z_ang_arr = self._robust_upper_z(ang_dists)

        # Input-layer feature-column concentration on first 2D input projection matrix W0
        can_probe = (
            server_root_data is not None
            and len(server_root_data) == 2
            and server_root_data[0] is not None
            and server_root_data[1] is not None
            and len(server_root_data[0]) > 0
        )
        w0_key: Optional[str] = None
        if "input_proj.0.weight" in slice_map and len(slice_map["input_proj.0.weight"][2]) == 2:
            w0_key = "input_proj.0.weight"
        elif "feature_extractor.0.weight" in slice_map and len(slice_map["feature_extractor.0.weight"][2]) == 2:
            w0_key = "feature_extractor.0.weight"
        else:
            root_in_dim = (
                int(np.asarray(server_root_data[0]).shape[1])
                if can_probe and np.ndim(server_root_data[0]) == 2
                else None
            )
            for k_w0, _s_w0, _e_w0, shp_w0, _dt_w0 in key_slices:
                if len(shp_w0) == 2 and (root_in_dim is None or shp_w0[1] == root_in_dim):
                    w0_key = k_w0
                    break

        conc_arr = np.ones(n_valid, dtype=np.float64)
        z_col_conc_arr = np.zeros(n_valid, dtype=np.float64)
        if w0_key is not None and n_valid >= 4:
            w0_s, w0_e, w0_shp = slice_map[w0_key]
            w0_cols = int(w0_shp[1])
            if w0_cols >= 4:
                if use_sparse_csr:
                    col_norms_w0 = np.zeros((n_valid, w0_cols), dtype=np.float64)
                    for row, cid in enumerate(valid_ids):
                        idx_arr, val_arr = valid_sparse[cid]
                        m_w0 = (idx_arr >= w0_s) & (idx_arr < w0_e)
                        if np.any(m_w0):
                            local_w0 = idx_arr[m_w0] - w0_s
                            cols_w0 = local_w0 % w0_cols
                            v_w0 = val_arr[m_w0]
                            np.add.at(col_norms_w0[row], cols_w0, v_w0 * v_w0)
                            col_norms_w0[row] = np.sqrt(col_norms_w0[row])
                else:
                    w0_deltas = dense_matrix[:, w0_s:w0_e].reshape(n_valid, w0_shp[0], w0_cols)
                    col_norms_w0 = np.sqrt(
                        np.sum(w0_deltas * w0_deltas, axis=1, dtype=np.float32)
                    ).astype(np.float64)
                w0_frob = np.linalg.norm(col_norms_w0, axis=1)
                if int(np.count_nonzero(w0_frob > 1e-8)) >= 4:
                    col_max = np.max(col_norms_w0, axis=1)
                    col_med = np.median(col_norms_w0, axis=1)
                    col_mean = np.mean(col_norms_w0, axis=1)
                    col_denom = np.maximum(np.maximum(col_med, 0.25 * col_mean), 1e-8)
                    conc_arr = col_max / col_denom
                    raw_z_col = self._robust_upper_z(conc_arr)
                    z_col_conc_arr = np.where((conc_arr > 2.5) & (col_med > 1e-6), raw_z_col, 0.0)

        # Optional server_root_grad alignment (only when server_root_grad is provided)
        root_cosines: Dict[Any, float] = {}
        has_neg_root_cos = False
        g_root_flat: Optional[np.ndarray] = None
        g_root_norm = 0.0
        if server_root_grad is not None:
            g_root_flat = getattr(self, "_buf_root", None)
            if g_root_flat is None or g_root_flat.shape != (total_dim,) or g_root_flat.dtype != np.float32:
                g_root_flat = np.empty(total_dim, dtype=np.float32)
                self._buf_root = g_root_flat
            for k, s_idx, e_idx, _shp, _dt in key_slices:
                if k in server_root_grad:
                    g_root_flat[s_idx:e_idx] = np.asarray(server_root_grad[k], dtype=np.float32).reshape(-1)
                else:
                    g_root_flat[s_idx:e_idx] = 0.0
            g_root_norm = math.sqrt(float(np.dot(g_root_flat, g_root_flat)))
            if g_root_norm > 1e-12 and g_root_flat.size == total_dim:
                if use_sparse_csr:
                    for row, cid in enumerate(valid_ids):
                        c_norm = float(row_norms[row])
                        if c_norm <= 1e-12:
                            rcos = 0.0
                        else:
                            idx_arr, val_arr = valid_sparse[cid]
                            dot_r = float(np.dot(val_arr, g_root_flat[idx_arr])) if idx_arr.size > 0 else 0.0
                            rcos = float(np.clip(dot_r / (c_norm * g_root_norm), -1.0, 1.0))
                        root_cosines[cid] = rcos
                        if rcos < -0.05:
                            has_neg_root_cos = True
                else:
                    dots_root = (dense_matrix @ g_root_flat).astype(np.float64)
                    for row, cid in enumerate(valid_ids):
                        c_norm = float(row_norms[row])
                        if c_norm <= 1e-12:
                            rcos = 0.0
                        else:
                            rcos = min(1.0, max(-1.0, float(dots_root[row]) / (c_norm * g_root_norm)))
                        root_cosines[cid] = rcos
                        if rcos < -0.05:
                            has_neg_root_cos = True

        # Reputation entropy before current round update
        h_rep = self._reputation_entropy(valid_ids)
        rep_entropy_delta = (
            abs(h_rep - self._prev_rep_entropy)
            if self._prev_rep_entropy is not None
            else 0.0
        )

        # Stage 4 Adaptive Probing + Cross-Stage Guard
        non_iso_spec = spectral_dispersion > max(0.35, 2.0 / max(n_valid - 1, 1))
        cross_stage_trigger = bool(
            (np.max(z_spec_arr) >= self.anomaly_z_threshold if z_spec_arr.size > 0 else False)
            or (np.max(z_ang_arr) >= self.anomaly_z_threshold if z_ang_arr.size > 0 else False)
            or (
                np.any((z_col_conc_arr >= self.anomaly_z_threshold) & (conc_arr > 3.0))
                if z_col_conc_arr.size > 0
                else False
            )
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
        func_devs = np.zeros(n_valid, dtype=np.float64)
        func_root_cosines: Dict[Any, float] = {}
        s_root: Optional[np.ndarray] = None
        probe_loss_deltas = np.zeros(n_valid, dtype=np.float64)
        bc_shifts = np.zeros(n_valid, dtype=np.float64)
        max_cls_bc = np.zeros(n_valid, dtype=np.float64)
        margin_gains = np.zeros(n_valid, dtype=np.float64)
        entropy_drops = np.zeros(n_valid, dtype=np.float64)

        has_valid_root_grad = bool(
            g_root_flat is not None and g_root_norm > 1e-12 and g_root_flat.size == total_dim
        )
        scale_root_norm = (
            med_norm
            if med_norm > 1e-12
            else (float(np.median(row_norms)) if row_norms.size > 0 else 0.0)
        )
        eta_root = (
            float(scale_root_norm / max(g_root_norm, 1e-12))
            if (has_valid_root_grad and scale_root_norm > 1e-12)
            else 0.0
        )

        if run_probe and can_probe:
            X_root_all = np.asarray(server_root_data[0], dtype=np.float32)
            y_root_all = np.asarray(server_root_data[1], dtype=np.int64).reshape(-1)
            in_dim_probe = int(X_root_all.shape[1]) if X_root_all.ndim == 2 else 0
            if X_root_all.ndim == 2:
                arch_sig = (schema_sig, in_dim_probe)
                if arch_sig == self._cached_arch_sig:
                    arch_spec = self._cached_arch_spec
                else:
                    arch_spec = _parse_fast_arch(global_weights, in_dim_probe)
                    self._cached_arch_sig = arch_sig
                    self._cached_arch_spec = arch_spec
            else:
                arch_spec = None
            root_sig = (
                int(X_root_all.shape[0]),
                int(X_root_all.shape[1]) if X_root_all.ndim == 2 else 0,
                float(X_root_all[0, 0]) if X_root_all.size > 0 else 0.0,
            )
            need_probe_refresh = (
                self._cached_probe_idx is None
                or self._cached_root_sig != root_sig
                or effective_round <= 1
                or (effective_round % max(4 * self.probe_refresh_interval, 12) == 0)
            )
            L_root: Optional[np.ndarray] = None
            precomputed_batched_logits: Optional[np.ndarray] = None
            if need_probe_refresh:
                if len(X_root_all) > 24:
                    # Deterministic class-balanced subset <= 24 rows for fast probe refresh
                    sel_parts: List[np.ndarray] = []
                    per_cls = max(2, 24 // max(len(np.unique(y_root_all)), 1))
                    for c_val in np.unique(y_root_all):
                        c_idx = np.flatnonzero(y_root_all == c_val)
                        sel_parts.append(c_idx[:per_cls])
                    cand_root_idx = np.unique(np.concatenate(sel_parts))[:24]
                    if cand_root_idx.size < 24:
                        extra = np.setdiff1d(np.arange(len(X_root_all)), cand_root_idx, assume_unique=True)
                        cand_root_idx = np.concatenate([cand_root_idx, extra[: 24 - cand_root_idx.size]])
                else:
                    cand_root_idx = np.arange(len(X_root_all), dtype=np.int64)
                X_cand = X_root_all[cand_root_idx]
                y_cand = y_root_all[cand_root_idx]
                if arch_spec is not None:
                    base_root_logits = _eval_fast_arch(arch_spec, global_weights, X_cand)
                else:
                    base_root_logits = self._eval_logits(global_weights, X_cand, forward_fn=forward_fn)
                if base_root_logits is not None and base_root_logits.shape[0] == len(X_cand):
                    local_probe_idx = self._select_probe_indices(
                        X_cand, y_cand, base_root_logits, self.probe_batch_size
                    )
                    probe_idx = cand_root_idx[local_probe_idx]
                    self._cached_probe_idx = probe_idx
                    self._cached_root_sig = root_sig
                    X_probe = X_root_all[probe_idx]
                    y_probe = y_root_all[probe_idx]
                    L0 = base_root_logits[local_probe_idx]
                else:
                    L0 = None
            else:
                probe_idx = self._cached_probe_idx
                X_probe = X_root_all[probe_idx]
                y_probe = y_root_all[probe_idx]
                L0 = None
                if arch_spec is not None and (not use_sparse_csr):
                    # Evaluate L0, all client logits, and optional L_root in one batched forward pass
                    extra_root = 1 if eta_root > 0.0 else 0
                    deltas_with_zero = np.empty((1 + n_valid + extra_root, total_dim), dtype=np.float32)
                    deltas_with_zero[0].fill(0.0)
                    np.copyto(deltas_with_zero[1 : 1 + n_valid], dense_matrix)
                    if extra_root:
                        deltas_with_zero[1 + n_valid] = (eta_root * g_root_flat).astype(np.float32, copy=False)
                    combined_logits = _eval_fast_arch_batch_deltas(
                        arch_spec, global_weights, slice_map, deltas_with_zero, X_probe
                    )
                    L0 = combined_logits[0]
                    precomputed_batched_logits = combined_logits[1 : 1 + n_valid]
                    if extra_root:
                        L_root = combined_logits[1 + n_valid]
                else:
                    if arch_spec is not None:
                        L0 = _eval_fast_arch(arch_spec, global_weights, X_probe)
                    else:
                        L0 = self._eval_logits(global_weights, X_probe, forward_fn=forward_fn)

            if L0 is not None and L0.shape[0] == len(X_probe):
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

                # Prioritize rare/low-margin attack classes in L0 when n_classes >= 6
                shield_class_indices_map = class_indices_map
                if n_classes >= 6 and len(class_indices_map) >= 3:
                    cls_mean_m = {
                        c: float(np.mean(base_margins[idx_c]))
                        for c, idx_c in class_indices_map.items()
                    }
                    med_cls_m = float(np.median(list(cls_mean_m.values())))
                    low_margin_map = {
                        c: idx_c
                        for c, idx_c in class_indices_map.items()
                        if cls_mean_m[c] <= med_cls_m + 0.1
                    }
                    if low_margin_map:
                        shield_class_indices_map = low_margin_map

                all_eval_ok = True
                batched_logits: Optional[np.ndarray] = precomputed_batched_logits
                if batched_logits is None and arch_spec is not None and (not use_sparse_csr):
                    if eta_root > 0.0:
                        deltas_plus_root = np.empty((n_valid + 1, total_dim), dtype=np.float32)
                        np.copyto(deltas_plus_root[:n_valid], dense_matrix)
                        deltas_plus_root[n_valid] = (eta_root * g_root_flat).astype(np.float32, copy=False)
                        combined_r = _eval_fast_arch_batch_deltas(
                            arch_spec, global_weights, slice_map, deltas_plus_root, X_probe
                        )
                        batched_logits = combined_r[:n_valid]
                        L_root = combined_r[n_valid]
                    else:
                        batched_logits = _eval_fast_arch_batch_deltas(
                            arch_spec, global_weights, slice_map, dense_matrix, X_probe
                        )

                S_mat: Optional[np.ndarray] = None
                if batched_logits is not None and batched_logits.shape == (n_valid, n_probe, n_classes):
                    # Fully vectorized across all N clients
                    S_all = batched_logits - L0[None, :, :]
                    S_mat = S_all.reshape(n_valid, -1)
                    func_norms = np.linalg.norm(S_mat, axis=1)
                    for row, cid in enumerate(valid_ids):
                        func_vectors[cid] = S_mat[row]
                    p_all, log_p_all, H_all = _softmax_and_entropy(batched_logits)
                    if valid_y_idx.size > 0:
                        ell_all = np.mean(
                            -log_p_all[:, valid_y_idx, valid_y_vals], axis=1
                        )
                    else:
                        ell_all = np.zeros(n_valid, dtype=np.float64)
                    probe_loss_deltas = ell_all - ell0
                    if np.any(atk_mask):
                        atk_idx = np.flatnonzero(atk_mask)
                        bc_per_sample = np.maximum(0.0, p_all[:, :, 0] - p0[None, :, 0])
                        bc_shifts = np.mean(bc_per_sample[:, atk_idx], axis=1)
                        if class_indices_map:
                            n_all_atk = len(class_indices_map)
                            w_all_cls = np.zeros((n_all_atk, n_probe), dtype=np.float64)
                            for c_pos, c_indices in enumerate(class_indices_map.values()):
                                w_all_cls[c_pos, c_indices] = 1.0 / max(c_indices.size, 1)
                            cls_bc_mat = bc_per_sample @ w_all_cls.T
                            max_cls_bc = np.max(cls_bc_mat, axis=1)
                    if shield_class_indices_map and n_classes > 1:
                        if valid_y_idx.size > 0:
                            tmp_all = batched_logits[:, valid_y_idx, :].copy()
                            tmp_all[:, np.arange(valid_y_idx.size), valid_y_vals] = -np.inf
                            margins_all = (
                                batched_logits[:, valid_y_idx, valid_y_vals]
                                - np.max(tmp_all, axis=2)
                            )
                            all_m_gains = np.zeros((n_valid, n_probe), dtype=np.float64)
                            all_m_gains[:, valid_y_idx] = (
                                margins_all - base_margins[None, valid_y_idx]
                            )
                        else:
                            all_m_gains = np.zeros((n_valid, n_probe), dtype=np.float64)

                        n_atk_cls = len(shield_class_indices_map)
                        w_cls = np.zeros((n_atk_cls, n_probe), dtype=np.float64)
                        for c_pos, c_indices in enumerate(shield_class_indices_map.values()):
                            w_cls[c_pos, c_indices] = 1.0 / max(c_indices.size, 1)
                        w_cls_t = w_cls.T
                        mg_mat = all_m_gains @ w_cls_t
                        er_mat = (H0[None, :] - H_all) @ w_cls_t
                        margin_gains = np.max(mg_mat, axis=1)
                        entropy_drops = np.max(er_mat, axis=1)
                else:
                    if eta_root > 0.0 and L_root is None:
                        w_root = self._reconstruct_weights_from_flat(
                            global_weights,
                            float_keys,
                            global_flat_f32.astype(np.float64),
                            (eta_root * g_root_flat).astype(np.float64),
                        )
                        L_root = (
                            _eval_fast_arch(arch_spec, w_root, X_probe)
                            if arch_spec is not None
                            else self._eval_logits(w_root, X_probe, forward_fn=forward_fn)
                        )
                    for row, cid in enumerate(valid_ids):
                        if arch_spec is not None and use_sparse_csr:
                            nz_idx, nz_val = valid_sparse[cid]
                            w_i = self._reconstruct_weights_from_sparse(
                                global_weights, float_keys, key_slices, nz_idx, nz_val
                            )
                            Li = _eval_fast_arch(arch_spec, w_i, X_probe)
                        else:
                            if use_sparse_csr:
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
                        func_norms[row] = math.sqrt(float(np.dot(s_flat, s_flat)))

                        pi, log_pi, Hi = _softmax_and_entropy(Li)
                        if valid_y_idx.size > 0:
                            elli = float(np.mean(-log_pi[valid_y_idx, valid_y_vals]))
                        else:
                            elli = 0.0
                        probe_loss_deltas[row] = elli - ell0

                        if np.any(atk_mask):
                            bc_per_s = np.maximum(0.0, pi[:, 0] - p0[:, 0])
                            bc_shifts[row] = float(np.mean(bc_per_s[atk_mask]))
                            if class_indices_map:
                                max_cls_bc[row] = max(
                                    float(np.mean(bc_per_s[c_indices]))
                                    for c_indices in class_indices_map.values()
                                )

                        if shield_class_indices_map and n_classes > 1:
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
                            for c_indices in shield_class_indices_map.values():
                                mg_k = float(np.mean(all_m_gains[c_indices]))
                                er_k = float(np.mean(H0[c_indices] - Hi[c_indices]))
                                if mg_k > best_mg:
                                    best_mg = mg_k
                                if er_k > best_er:
                                    best_er = er_k
                            margin_gains[row] = best_mg if np.isfinite(best_mg) else 0.0
                            entropy_drops[row] = best_er if np.isfinite(best_er) else 0.0
                    if all_eval_ok and n_valid > 0:
                        S_mat = np.stack([func_vectors[cid] for cid in valid_ids], axis=0)

                probe_ran = all_eval_ok
                if probe_ran and S_mat is not None:
                    if L_root is not None and L_root.shape == L0.shape:
                        s_root_cand = (L_root - L0).reshape(-1)
                        if float(np.linalg.norm(s_root_cand)) > 1e-12:
                            s_root = s_root_cand
                    s_med = _fast_col_median(S_mat)
                    func_devs = np.linalg.norm(S_mat - s_med[None, :], axis=1)
                    anchor_s = s_root if s_root is not None else s_med
                    anchor_norm = float(np.linalg.norm(anchor_s))
                    if anchor_norm > 1e-12:
                        dots_f = (S_mat @ anchor_s).astype(np.float64)
                        for row, cid in enumerate(valid_ids):
                            fn = float(func_norms[row])
                            func_root_cosines[cid] = (
                                float(np.clip(dots_f[row] / (fn * anchor_norm), -1.0, 1.0))
                                if fn > 1e-12
                                else 0.0
                            )
                    else:
                        for cid in valid_ids:
                            func_root_cosines[cid] = 0.0
                else:
                    func_vectors.clear()
                    func_norms.fill(0.0)
                    func_devs.fill(0.0)
                    func_root_cosines.clear()
                    s_root = None
                    probe_loss_deltas.fill(0.0)
                    bc_shifts.fill(0.0)
                    max_cls_bc.fill(0.0)
                    margin_gains.fill(0.0)
                    entropy_drops.fill(0.0)

        if probe_ran:
            bc_med = float(np.median(bc_shifts))
            cls_bc_med = float(np.median(max_cls_bc))
            loss_med = float(np.median(probe_loss_deltas))
            bc_base = max(0.02, bc_med)
            cls_bc_base = max(0.02, cls_bc_med)
            loss_base = max(0.0, loss_med)
            mad_bc = float(np.median(np.abs(bc_shifts - bc_med)))
            mad_cls_bc = float(np.median(np.abs(max_cls_bc - cls_bc_med)))
            mad_loss = float(np.median(np.abs(probe_loss_deltas - loss_med)))
            eff_bc_shield = max(self.benign_collapse_max, 2.0 * 1.4826 * mad_bc)
            eff_bc_reject = max(self.benign_collapse_reject_thresh, 2.0 * 1.4826 * mad_bc)
            eff_cls_bc_reject = max(0.30, self.benign_collapse_reject_thresh, 2.0 * 1.4826 * mad_cls_bc)
            eff_loss_max = max(0.60, self.loss_explosion_max, 2.5 * 1.4826 * mad_loss)
            eff_loss_shield = max(
                self.loss_explosion_max * (1.25 if sparse_mode else 1.0),
                2.0 * 1.4826 * mad_loss,
            )
            bc_excess_arr = np.maximum(0.0, bc_shifts - bc_base)
            cls_bc_excess_arr = np.maximum(0.0, max_cls_bc - cls_bc_base)
            loss_excess_arr = np.maximum(0.0, probe_loss_deltas - loss_base)
            z_func_arr = self._robust_upper_z(func_norms)
            z_func_dev_arr = self._robust_upper_z(func_devs)
            z_loss_arr = self._robust_upper_z(probe_loss_deltas)
            z_bc_arr = self._robust_upper_z(bc_shifts)
            z_cls_bc_arr = self._robust_upper_z(max_cls_bc)
        else:
            eff_bc_shield = self.benign_collapse_max
            eff_bc_reject = self.benign_collapse_reject_thresh
            eff_cls_bc_reject = self.benign_collapse_reject_thresh
            eff_loss_max = max(0.60, self.loss_explosion_max)
            eff_loss_shield = self.loss_explosion_max
            bc_excess_arr = np.zeros(n_valid, dtype=np.float64)
            cls_bc_excess_arr = np.zeros(n_valid, dtype=np.float64)
            loss_excess_arr = np.zeros(n_valid, dtype=np.float64)
            z_func_arr = np.zeros(n_valid, dtype=np.float64)
            z_func_dev_arr = np.zeros(n_valid, dtype=np.float64)
            z_loss_arr = np.zeros(n_valid, dtype=np.float64)
            z_bc_arr = np.zeros(n_valid, dtype=np.float64)
            z_cls_bc_arr = np.zeros(n_valid, dtype=np.float64)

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
            conc_i = float(conc_arr[row])
            z_col_conc = float(z_col_conc_arr[row])
            z_func = float(z_func_arr[row])
            z_func_dev = float(z_func_dev_arr[row])
            z_loss = float(z_loss_arr[row])
            z_bc = float(z_bc_arr[row])
            z_cls_bc = float(z_cls_bc_arr[row])
            bc_i = float(bc_shifts[row])
            bc_excess_i = float(bc_excess_arr[row])
            cls_bc_i = float(max_cls_bc[row])
            cls_bc_excess_i = float(cls_bc_excess_arr[row])
            d_loss_i = float(probe_loss_deltas[row])
            loss_excess_i = float(loss_excess_arr[row])
            mg_i = float(margin_gains[row])
            er_i = float(entropy_drops[row])
            rcos = root_cosines.get(cid)
            f_rcos = func_root_cosines.get(cid)

            cos_med = 1.0 - float(ang_dists[row])
            if self.enable_stage1_screening:
                neg_dir_vote = int((cos_med < -0.10) or (rcos is not None and rcos < -0.05))
                param_votes = int(
                    (z_norm >= self.anomaly_z_threshold)
                    + (z_spec >= self.anomaly_z_threshold)
                    + (z_ang >= self.anomaly_z_threshold)
                    + neg_dir_vote
                )
                max_param_z = max(z_norm, z_spec, z_ang)
                param_outlier = bool(
                    param_votes >= 2 or max_param_z >= 2.0 * self.anomaly_z_threshold
                )
                col_outlier = bool(
                    n_valid >= 4
                    and z_col_conc >= self.anomaly_z_threshold
                    and conc_i > (4.5 if sparse_mode else 3.0)
                )
                func_outlier = bool(
                    probe_ran
                    and (
                        (
                            z_func_dev >= self.anomaly_z_threshold
                            and (z_loss >= 2.0 or (bc_excess_i > eff_bc_shield and z_bc >= 2.0))
                        )
                        or (z_loss >= self.anomaly_z_threshold and bc_excess_i > max(0.05, eff_bc_shield))
                        or (max(z_func_dev, z_loss) >= 2.0 * self.anomaly_z_threshold)
                        or (
                            s_root is not None
                            and f_rcos is not None
                            and f_rcos < -0.05
                            and rcos is not None
                            and rcos < -0.05
                        )
                    )
                )
            else:
                param_votes = 0
                max_param_z = 0.0
                param_outlier = False
                col_outlier = False
                func_outlier = False

            shield_eligible = False
            bc_mal = False
            if probe_ran:
                shield_eligible = bool(
                    mg_i >= 0.0
                    and (mg_i >= self.margin_gain_thresh or er_i >= self.entropy_drop_thresh)
                    and (bc_excess_i <= eff_bc_shield)
                    and (
                        cls_bc_excess_i <= 0.08
                        or (
                            z_cls_bc < self.anomaly_z_threshold
                            and cls_bc_excess_i <= max(0.35, 2.0 * 1.4826 * mad_cls_bc)
                        )
                        or (
                            cls_bc_excess_i <= 0.25
                            and loss_excess_i <= 0.10
                            and (f_rcos is None or f_rcos >= 0.0)
                        )
                    )
                    and (loss_excess_i <= eff_loss_shield)
                    and (not col_outlier)
                    and (cos_med >= -0.10)
                    and (rcos is None or rcos >= -0.05)
                    and (
                        s_root is None
                        or f_rcos is None
                        or rcos is None
                        or not (f_rcos < -0.05 and rcos < -0.05)
                    )
                )
                bc_mal = bool(
                    (bc_excess_i > eff_bc_reject)
                    or (cls_bc_excess_i > eff_cls_bc_reject and z_cls_bc >= self.anomaly_z_threshold)
                    or (loss_excess_i > eff_loss_max and z_loss >= self.anomaly_z_threshold)
                    or (loss_excess_i > max(0.60, 3.0 * 1.4826 * mad_loss))
                    or (z_bc >= self.anomaly_z_threshold and bc_excess_i > max(self.benign_collapse_max, 0.15))
                    or (z_cls_bc >= self.anomaly_z_threshold and cls_bc_excess_i > max(self.benign_collapse_max, 0.20))
                )

            is_shielded = False
            instant_mal = False

            if self.enable_stage2_shield:
                if (param_outlier or func_outlier) and (not bc_mal) and shield_eligible:
                    is_shielded = True
                    shielded_clients.append(cid)
                elif bc_mal or param_outlier or func_outlier or col_outlier:
                    instant_mal = True

                # Cross-round Beta-Binomial temporal evidence for slow_drift.
                # Freeze (alpha, beta) on skipped-probe rounds unless instant_mal fired.
                alpha_prev = self._beta_alpha.get(cid, 1.0)
                beta_prev = self._beta_beta.get(cid, 1.0)
                if instant_mal:
                    obs = 1.0
                    alpha_new = self.temporal_beta_decay * alpha_prev + obs
                    beta_new = self.temporal_beta_decay * beta_prev + (1.0 - obs)
                elif probe_ran:
                    if not shield_eligible:
                        partial_signals = 0
                        if z_spec >= 1.5:
                            partial_signals += 1
                        if rcos is not None and rcos < -0.05:
                            partial_signals += 1
                        if (
                            s_root is not None
                            and f_rcos is not None
                            and f_rcos < -0.05
                            and (z_func_dev >= 1.0 or (rcos is not None and rcos < -0.05))
                        ):
                            partial_signals += 1
                        if col_outlier:
                            partial_signals += 1
                        if (z_bc >= 1.5 and bc_excess_i > 0.03) or (
                            z_cls_bc >= 1.5 and cls_bc_excess_i > 0.05
                        ):
                            partial_signals += 1
                        if partial_signals >= 2:
                            obs = 0.90
                        elif partial_signals == 1:
                            obs = 0.78
                        else:
                            obs = 0.0
                    else:
                        obs = 0.0
                    alpha_new = self.temporal_beta_decay * alpha_prev + obs
                    beta_new = self.temporal_beta_decay * beta_prev + (1.0 - obs)
                else:
                    alpha_new = alpha_prev
                    beta_new = beta_prev

                self._beta_alpha[cid] = float(alpha_new)
                self._beta_beta[cid] = float(beta_new)
                post_prob = float(alpha_new / max(alpha_new + beta_new, 1e-12))

                if instant_mal:
                    flagged_clients.add(cid)
                    score = float(
                        z_norm
                        + z_spec
                        + z_ang
                        + z_func_dev
                        + z_loss
                        + z_col_conc
                        + 5.0 * bc_excess_i
                        + max(0.0, loss_excess_i)
                    )
                    instant_mal_candidates.append((cid, score))
                elif (not is_shielded) and post_prob >= self.temporal_reject_prob:
                    flagged_clients.add(cid)
                    temporal_mal_candidates.append((cid, post_prob + 0.1 * z_spec))
                elif is_shielded:
                    flagged_clients.add(cid)
            else:
                # Stage 2 disabled (ablation): reject parameter/functional outliers directly
                post_prob = 0.5
                if param_outlier or func_outlier or col_outlier or bc_mal:
                    instant_mal = True
                    flagged_clients.add(cid)
                    score = float(z_norm + z_spec + z_ang + z_func_dev + z_loss + z_col_conc)
                    instant_mal_candidates.append((cid, score))

            diagnostics[cid] = {
                "raw_norm": float(raw_norms[cid]),
                "log_norm_z": z_norm,
                "spectral_gram_z": z_spec,
                "angular_z": z_ang,
                "col_conc": conc_i,
                "col_conc_z": z_col_conc,
                "col_outlier": col_outlier,
                "func_shift_z": z_func,
                "func_dev_z": z_func_dev,
                "probe_loss_z": z_loss,
                "benign_collapse_shift": bc_i,
                "bc_excess": bc_excess_i,
                "benign_collapse_z": z_bc,
                "cls_bc_max": cls_bc_i,
                "cls_bc_excess": cls_bc_excess_i,
                "cls_bc_z": z_cls_bc,
                "probe_loss_delta": d_loss_i,
                "loss_excess": loss_excess_i,
                "minority_margin_gain": mg_i,
                "minority_entropy_drop": er_i,
                "root_grad_cosine": rcos,
                "func_root_cosine": f_rcos,
                "param_outlier": param_outlier,
                "func_outlier": func_outlier,
                "shield_eligible": shield_eligible,
                "shielded": is_shielded,
                "bc_mal": bc_mal,
                "beta_posterior_prob": float(post_prob),
                "anomaly_score": float(
                    max(z_norm, z_spec, z_ang, z_func_dev, z_loss, z_bc, z_col_conc)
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
            for key in float_keys:
                output[key] = np.asarray(global_weights[key]).copy()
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
            # 5a. Functionally-Anchored De-Collusion (Root-Anchored Trust / High-Threshold Redundancy)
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
                excess_cos = np.maximum(0.0, (cos_mat - 0.85) / 0.15)
                np.fill_diagonal(excess_cos, 0.0)
                redundancy = 1.0 + np.sum(excess_cos, axis=1)

                tau = np.empty(n_acc, dtype=np.float64)
                for pos, (cid, row_idx) in enumerate(zip(accepted_ids, accepted_rows)):
                    if probe_ran and (s_root is not None):
                        f_rc = max(0.0, float(func_root_cosines.get(cid, 0.0)))
                        p_rc = max(0.0, float(root_cosines.get(cid, 0.0)))
                        t_val = 0.5 * f_rc + 0.5 * p_rc
                    elif probe_ran:
                        t_val = max(0.05, float(func_root_cosines.get(cid, 0.0)))
                    else:
                        t_val = max(0.05, 1.0 - float(ang_dists[row_idx]))
                    tau[pos] = t_val

                if shielded_set:
                    unsh_vals = [
                        tau[pos] for pos, cid in enumerate(accepted_ids) if cid not in shielded_set
                    ]
                    med_unsh = float(np.median(unsh_vals)) if unsh_vals else 0.15
                    shield_floor = min(0.30, max(0.10, med_unsh))
                    for pos, cid in enumerate(accepted_ids):
                        if cid in shielded_set:
                            tau[pos] = max(tau[pos], shield_floor)

                raw_w = tau / redundancy
                w_sum = float(np.sum(raw_w))
                if w_sum <= 1e-12:
                    raw_w = 1.0 / redundancy
                    w_sum = float(np.sum(raw_w))
                weights = raw_w / w_sum

            # Soft-cap unshielded surviving client norms to 1.15 * median(norm_acc)
            acc_norms = np.asarray([float(row_norms[r]) for r in accepted_rows], dtype=np.float64)
            med_acc_norm = float(np.median(acc_norms)) if acc_norms.size > 0 else 0.0
            soft_cap = 1.15 * med_acc_norm
            soft_scales = np.ones(n_acc, dtype=np.float32)
            need_soft_cap = False
            if n_acc > 1 and med_acc_norm > 1e-12:
                for pos, cid in enumerate(accepted_ids):
                    if cid not in shielded_set and acc_norms[pos] > soft_cap:
                        soft_scales[pos] = np.float32(soft_cap / acc_norms[pos])
                        need_soft_cap = True

            # 5b. Shield-Gated Coordinate Surgery (sparsity-safe layer floors in sparse_mode)
            surgery_count = 0
            if use_sparse_csr:
                if len(accepted_ids) == n_valid:
                    acc_union = active_union
                    acc_sub = active_submatrix.copy() if need_soft_cap else active_submatrix
                    acc_med_sub = cohort_med_active
                else:
                    acc_idx_list = [valid_sparse[cid][0] for cid in accepted_ids]
                    if acc_idx_list and total_dim > 0:
                        u_mask = np.zeros(total_dim, dtype=bool)
                        for idx_a in acc_idx_list:
                            if idx_a.size > 0:
                                u_mask[idx_a] = True
                        acc_union = np.flatnonzero(u_mask)
                    else:
                        acc_union = np.zeros(0, dtype=np.int64)
                    if acc_union.size > 0:
                        acc_sub = np.zeros((n_acc, acc_union.size), dtype=np.float32)
                        for pos, cid in enumerate(accepted_ids):
                            idx_arr, val_arr = valid_sparse[cid]
                            if idx_arr.size > 0:
                                local_cols = np.searchsorted(acc_union, idx_arr)
                                acc_sub[pos, local_cols] = val_arr.astype(np.float32, copy=False)
                        acc_med_sub = _fast_col_median(acc_sub)
                    else:
                        acc_sub = np.zeros((n_acc, 0), dtype=np.float32)
                        acc_med_sub = np.zeros(0, dtype=np.float32)

                if need_soft_cap and acc_union.size > 0:
                    acc_sub *= soft_scales[:, None]
                    acc_med_sub = _fast_col_median(acc_sub)

                if acc_union.size > 0 and n_acc > 1 and self.dominance_mad_multiplier >= 0.0:
                    n_u = int(acc_union.size)
                    layer_floor_sub = np.full(n_u, np.float32(1e-4), dtype=np.float32)
                    for _k, start, end, _shp, _dt in key_slices:
                        u_s = int(np.searchsorted(acc_union, start, side="left"))
                        u_e = int(np.searchsorted(acc_union, end, side="left"))
                        if u_e > u_s:
                            sub_k = acc_sub[:, u_s:u_e]
                            nz_k = np.abs(sub_k[sub_k != 0.0])
                            if nz_k.size > 0:
                                mid_k = nz_k.size // 2
                                lf_val = float(np.partition(nz_k, mid_k)[mid_k])
                                layer_floor_sub[u_s:u_e] = np.float32(max(lf_val, 1e-6))

                    agg_sub = np.empty(n_u, dtype=np.float64)
                    w_f32 = weights.astype(np.float32)
                    k_mad = np.float32(self.dominance_mad_multiplier)
                    k_scale = np.float32(1.4826)
                    shielded_pos = [
                        pos for pos, cid in enumerate(accepted_ids) if cid in shielded_set
                    ]
                    unshielded_pos = [
                        pos for pos, cid in enumerate(accepted_ids) if cid not in shielded_set
                    ]
                    for s_col in range(0, n_u, 131072):
                        e_col = min(n_u, s_col + 131072)
                        med_t = acc_med_sub[s_col:e_col]
                        dev_t = acc_sub[:, s_col:e_col] - med_t[None, :]
                        abs_t = np.abs(dev_t)
                        mad_t = _fast_col_median(abs_t, inplace=(not shielded_pos))
                        b_t = k_mad * np.maximum(k_scale * mad_t, layer_floor_sub[s_col:e_col])
                        if not shielded_pos:
                            surgery_count += int(np.count_nonzero(abs_t > b_t[None, :]))
                            np.minimum(dev_t, b_t[None, :], out=dev_t)
                            np.maximum(dev_t, -b_t[None, :], out=dev_t)
                        else:
                            saved = {pos: dev_t[pos].copy() for pos in shielded_pos}
                            surgery_count += int(np.count_nonzero(abs_t[unshielded_pos] > b_t[None, :]))
                            np.minimum(dev_t, b_t[None, :], out=dev_t)
                            np.maximum(dev_t, -b_t[None, :], out=dev_t)
                            for pos, orig_d in saved.items():
                                dev_t[pos] = orig_d
                        agg_sub[s_col:e_col] = med_t.astype(np.float64) + (w_f32 @ dev_t).astype(np.float64)
                else:
                    agg_sub = (weights.astype(np.float32) @ acc_sub).astype(np.float64) if acc_union.size > 0 else np.zeros(0, dtype=np.float64)

                aggregate_delta = np.zeros(total_dim, dtype=np.float64)
                if acc_union.size > 0:
                    aggregate_delta[acc_union] = agg_sub
                cohort_median_full = np.zeros(total_dim, dtype=np.float64)
                if acc_union.size > 0:
                    cohort_median_full[acc_union] = acc_med_sub
            else:
                med_buf_s3 = self._get_scratch_buf("_buf_med", (len(client_ids) + 1, min(total_dim, 131072)))
                if n_acc == n_valid:
                    if need_soft_cap:
                        acc_mat = self._get_scratch_buf("_buf_work", dense_matrix.shape)
                        np.copyto(acc_mat, dense_matrix)
                        acc_med = None
                    else:
                        acc_mat = dense_matrix
                        acc_med = cohort_med_full
                else:
                    acc_mat = dense_matrix[accepted_rows]
                    acc_med = None

                if need_soft_cap:
                    acc_mat *= soft_scales[:, None]
                    acc_med = None
                if acc_med is None:
                    acc_med_buf = getattr(self, "_buf_acc_med", None)
                    if acc_med_buf is None or acc_med_buf.shape != (total_dim,) or acc_med_buf.dtype != np.float32:
                        acc_med_buf = np.empty(total_dim, dtype=np.float32)
                        self._buf_acc_med = acc_med_buf
                    if total_dim <= 131072:
                        np.copyto(acc_med_buf, _fast_col_median(acc_mat, work_buf=med_buf_s3))
                    else:
                        np.copyto(acc_med_buf, _fast_col_median(acc_mat))
                    acc_med = acc_med_buf

                if n_acc > 1:
                    if sparse_mode:
                        layer_floor_full = getattr(self, "_buf_floor", None)
                        if layer_floor_full is None or layer_floor_full.shape != (total_dim,) or layer_floor_full.dtype != np.float32:
                            layer_floor_full = np.empty(total_dim, dtype=np.float32)
                            self._buf_floor = layer_floor_full
                        layer_floor_full.fill(np.float32(1e-4))
                        for _k, start, end, _shp, _dt in key_slices:
                            width_k = end - start
                            stride_k = max(1, width_k // 128)
                            sub_k = acc_mat[:, start:end:stride_k] if stride_k > 1 else acc_mat[:, start:end]
                            flat_k = sub_k.ravel()
                            nz_raw = flat_k[flat_k != 0.0]
                            if nz_raw.size > 0:
                                nz_k = np.abs(nz_raw)
                                nz_k.sort()
                                lf_val = float(nz_k[nz_k.size // 2])
                                layer_floor_full[start:end] = np.float32(max(lf_val, 1e-6))

                    aggregate_delta = getattr(self, "_buf_agg", None)
                    if aggregate_delta is None or aggregate_delta.shape != (total_dim,) or aggregate_delta.dtype != np.float32:
                        aggregate_delta = np.empty(total_dim, dtype=np.float32)
                        self._buf_agg = aggregate_delta
                    w_f32 = weights.astype(np.float32)
                    k_mad = np.float32(self.dominance_mad_multiplier)
                    k_scale = np.float32(1.4826)
                    eps_f32 = np.float32(1e-8)
                    shielded_pos = [
                        pos for pos, cid in enumerate(accepted_ids) if cid in shielded_set
                    ]
                    unshielded_pos = [
                        pos for pos, cid in enumerate(accepted_ids) if cid not in shielded_set
                    ]
                    for s_col in range(0, total_dim, 131072):
                        e_col = min(total_dim, s_col + 131072)
                        chunk_w = e_col - s_col
                        med_t = acc_med[s_col:e_col]
                        src_chunk = acc_mat if chunk_w == total_dim else acc_mat[:, s_col:e_col]
                        dev_t = self._get_scratch_buf("_buf_dev", (n_acc, chunk_w))
                        abs_t = self._get_scratch_buf("_buf_abs", (n_acc, chunk_w))
                        np.subtract(src_chunk, med_t[None, :], out=dev_t)
                        np.abs(dev_t, out=abs_t)
                        mad_t = _fast_col_median(
                            abs_t,
                            inplace=(not shielded_pos),
                            work_buf=med_buf_s3,
                        )
                        mad_t *= k_scale
                        if sparse_mode:
                            np.maximum(mad_t, layer_floor_full[s_col:e_col], out=mad_t)
                        else:
                            np.maximum(mad_t, eps_f32, out=mad_t)
                        mad_t *= k_mad
                        b_t = mad_t
                        neg_b = -b_t
                        if not shielded_pos:
                            np.minimum(dev_t, b_t[None, :], out=dev_t)
                            np.maximum(dev_t, neg_b[None, :], out=dev_t)
                        else:
                            w0_bounds = slice_map.get(w0_key) if w0_key is not None else None
                            saved = {pos: dev_t[pos].copy() for pos in shielded_pos}
                            surgery_count += int(np.count_nonzero(abs_t[unshielded_pos] > b_t[None, :]))
                            np.minimum(dev_t, b_t[None, :], out=dev_t)
                            np.maximum(dev_t, neg_b[None, :], out=dev_t)
                            for pos, orig_d in saved.items():
                                if w0_bounds is not None:
                                    w0_s_c, w0_e_c, _ = w0_bounds
                                    if w0_s_c < e_col and w0_e_c > s_col:
                                        lo_w = max(0, w0_s_c - s_col)
                                        hi_w = min(chunk_w, w0_e_c - s_col)
                                        clipped_w0 = dev_t[pos, lo_w:hi_w].copy()
                                        dev_t[pos] = orig_d
                                        dev_t[pos, lo_w:hi_w] = clipped_w0
                                        continue
                                dev_t[pos] = orig_d
                        aggregate_delta[s_col:e_col] = med_t + (w_f32 @ dev_t)
                else:
                    aggregate_delta = acc_mat[0].astype(np.float32, copy=True)
                cohort_median_full = acc_med

            # 5c + 5d + output: merged single-pass Shielded Coherence, Alignment-Gated Momentum & weight update
            coherence_restored_layers: List[str] = []
            coherence_skipped_for_shield = bool(len(shielded_set) > 0)
            do_coherence = (not coherence_skipped_for_shield) and (n_acc > 1)
            momentum_alignments: Dict[str, Optional[float]] = {}
            beta_m = np.float32(self.momentum_beta)
            one_minus_beta = np.float32(1.0 - self.momentum_beta)
            thresh_m = self.momentum_alignment_threshold
            agg_f32 = aggregate_delta if aggregate_delta.dtype == np.float32 else aggregate_delta.astype(np.float32, copy=False)
            prev_mom = self._momentum_flat
            has_prev_mom = bool(
                prev_mom is not None
                and prev_mom.shape == (total_dim,)
                and prev_mom.dtype == np.float32
                and len(self._momentum) == len(key_slices)
            )
            if not has_prev_mom:
                new_mom = agg_f32.copy()
                self._momentum_flat = new_mom
                for key, start, end, shape, dtype, g_view in fast_slices:
                    aligned = new_mom[start:end]
                    self._momentum[key] = aligned.reshape(shape)
                    momentum_alignments[key] = None
                    if dtype == np.float32:
                        output[key] = (g_view + aligned).reshape(shape)
                    else:
                        output[key] = (np.asarray(global_weights[key], dtype=np.float64) + aligned.astype(np.float64).reshape(shape)).astype(dtype)
            else:
                tmp_mom_buf = getattr(self, "_buf_floor", None)
                if tmp_mom_buf is None or tmp_mom_buf.shape != (total_dim,) or tmp_mom_buf.dtype != np.float32:
                    tmp_mom_buf = np.empty(total_dim, dtype=np.float32)
                    self._buf_floor = tmp_mom_buf
                for key, start, end, shape, dtype, g_view in fast_slices:
                    layer_d = agg_f32[start:end]
                    l_sq: Optional[float] = None
                    if do_coherence:
                        ref_d = cohort_median_full[start:end]
                        b_sq = float(np.dot(layer_d, layer_d))
                        l_sq = b_sq
                        r_sq = float(np.dot(ref_d, ref_d))
                        if b_sq > 1e-24 and r_sq > 1e-24:
                            cos_v = float(np.dot(layer_d, ref_d)) / math.sqrt(b_sq * r_sq)
                            if cos_v < 0.25:
                                restored, _mult, changed = self._restore_layer_coherence(
                                    layer_d.astype(np.float64), ref_d.astype(np.float64)
                                )
                                if changed:
                                    layer_d = restored.astype(np.float32)
                                    coherence_restored_layers.append(key)
                                    l_sq = None

                    prev = prev_mom[start:end]
                    if l_sq is None:
                        l_sq = float(np.dot(layer_d, layer_d))
                    r_sq = float(np.dot(prev, prev))
                    if l_sq <= 1e-24 and r_sq <= 1e-24:
                        alignment: Optional[float] = 1.0
                    elif l_sq <= 1e-24 or r_sq <= 1e-24:
                        alignment = 0.0
                    else:
                        alignment = min(1.0, max(-1.0, float(np.dot(layer_d, prev)) / math.sqrt(l_sq * r_sq)))
                    if alignment >= thresh_m:
                        tmp_view = tmp_mom_buf[start:end]
                        np.multiply(layer_d, one_minus_beta, out=tmp_view)
                        prev *= beta_m
                        prev += tmp_view
                    else:
                        prev[:] = layer_d
                    self._momentum[key] = prev.reshape(shape)
                    momentum_alignments[key] = alignment

                    if dtype == np.float32:
                        output[key] = (g_view + prev).reshape(shape)
                    else:
                        output[key] = (np.asarray(global_weights[key], dtype=np.float64) + prev.astype(np.float64).reshape(shape)).astype(dtype)
        else:
            # Stage 3 disabled (ablation): uniform averaging, no surgery, no momentum
            weights = np.full(n_acc, 1.0 / n_acc, dtype=np.float64)
            surgery_count = 0
            coherence_restored_layers = []
            coherence_skipped_for_shield = False
            momentum_alignments = {}
            self._momentum.clear()
            self._momentum_flat = None
            if use_sparse_csr:
                aggregate_delta = np.zeros(total_dim, dtype=np.float64)
                for pos, cid in enumerate(accepted_ids):
                    idx_arr, val_arr = valid_sparse[cid]
                    if idx_arr.size > 0:
                        aggregate_delta[idx_arr] += weights[pos] * val_arr
            else:
                acc_mat = dense_matrix[accepted_rows]
                aggregate_delta = (weights.astype(np.float32) @ acc_mat).astype(np.float64)

            for key, start, end, shape, dtype in key_slices:
                if dtype == np.float32:
                    output[key] = np.asarray(global_weights[key], dtype=np.float32) + aggregate_delta[start:end].astype(np.float32).reshape(shape)
                else:
                    output[key] = (np.asarray(global_weights[key], dtype=np.float64) + aggregate_delta[start:end].reshape(shape)).astype(dtype)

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
