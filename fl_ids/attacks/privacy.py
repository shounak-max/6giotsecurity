"""
Privacy Leakage Probe for Federated Learning Intrusion Detection.

Evaluates honest-but-curious server leakage exposure across two complementary axes:
1. Gradient Inversion Cosine Leakage (cos similarity + scale-optimal L2 reconstruction
   error + optional analytical first-layer input inversion).
2. Membership Inference Attack (MIA) score (loss-threshold AUROC, Yeom advantage,
   best balanced accuracy, and member vs. non-member loss gap).
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from fl_ids.attacks.base import BaseAttack, cosine_similarity_vec

TensorLike = Union[Dict[str, np.ndarray], np.ndarray]


def _flatten_tensor_or_dict(obj: TensorLike) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
    """Converts a parameter/gradient dict or ndarray into a clean float64 1D vector."""
    if isinstance(obj, dict):
        layer_map: Dict[str, np.ndarray] = {}
        parts: List[np.ndarray] = []
        for k in sorted(obj.keys()):
            arr = np.asarray(obj[k])
            if np.issubdtype(arr.dtype, np.floating):
                clean = np.nan_to_num(arr.astype(np.float64, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
                layer_map[k] = clean
                parts.append(clean.ravel())
        flat = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)
        return flat, layer_map

    arr = np.asarray(obj, dtype=np.float64)
    clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).ravel()
    return clean, None


def _exact_roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """
    Computes exact ROC-AUC via Mann-Whitney U with average-rank tie handling.
    labels: 1 for member (positive), 0 for non-member (negative).
    """
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]

    n = len(sorted_scores)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j

    pos_rank_sum = float(np.sum(ranks[sorted_labels == 1]))
    u_stat = pos_rank_sum - 0.5 * n_pos * (n_pos + 1)
    return float(np.clip(u_stat / float(n_pos * n_neg), 0.0, 1.0))


class PrivacyLeakageProbe(BaseAttack):
    """
    Passive honest-but-curious privacy leakage probe compatible with BaseAttack.

    Measures gradient inversion alignment and membership inference vulnerability
    without altering client training data or updates.
    """

    def __init__(self, name: str = "PrivacyLeakageProbe"):
        super().__init__(name=name, malicious_fraction=0.0)
        self.leakage_history: List[Dict[str, Any]] = []

    def supports_cohort_poisoning(self) -> bool:
        return True

    def poison_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        client_id: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Passive eavesdropping probe does not alter training data."""
        return X, y

    def poison_update(
        self,
        local_weights: Dict[str, np.ndarray],
        global_weights: Dict[str, np.ndarray],
        client_id: int,
    ) -> Dict[str, np.ndarray]:
        """Passive eavesdropping probe forwards client weights unchanged."""
        return local_weights

    def compute_gradient_inversion_leakage(
        self,
        client_update_delta: TensorLike,
        reference_sample_grad: TensorLike,
    ) -> Dict[str, Any]:
        """
        Quantifies gradient inversion leakage between an observed client update delta
        and a target sample/batch reference gradient.

        Computes:
        - cosine_similarity: signed cosine alignment in [-1, 1]
        - cosine_leakage_score: |cosine_similarity| in [0, 1]
        - normalized_l2_reconstruction_error: scale-invariant ||alpha* delta - g_ref|| / ||g_ref||
        - layerwise_cosine: per-layer cosine leakage when dict inputs share keys
        """
        delta_vec, delta_layers = _flatten_tensor_or_dict(client_update_delta)
        ref_vec, ref_layers = _flatten_tensor_or_dict(reference_sample_grad)

        if delta_vec.size == 0 or ref_vec.size == 0:
            return {
                "cosine_similarity": 0.0,
                "cosine_leakage_score": 0.0,
                "normalized_l2_reconstruction_error": 1.0,
                "layerwise_cosine": {},
                "zero_norm": True,
            }

        if delta_vec.size != ref_vec.size:
            raise ValueError(
                f"Dimension mismatch between client_update_delta ({delta_vec.size}) "
                f"and reference_sample_grad ({ref_vec.size})."
            )

        norm_d = float(np.linalg.norm(delta_vec))
        norm_r = float(np.linalg.norm(ref_vec))
        if norm_d <= 1e-12 or norm_r <= 1e-12:
            return {
                "cosine_similarity": 0.0,
                "cosine_leakage_score": 0.0,
                "normalized_l2_reconstruction_error": 1.0,
                "layerwise_cosine": {},
                "zero_norm": True,
            }

        cos_sim = cosine_similarity_vec(delta_vec, ref_vec)
        # Scale-optimal projection alpha* = <delta, ref> / ||delta||^2
        alpha_opt = float(np.dot(delta_vec, ref_vec)) / (norm_d * norm_d)
        recon_err = float(np.linalg.norm(alpha_opt * delta_vec - ref_vec)) / norm_r

        layerwise_cosine: Dict[str, float] = {}
        if delta_layers is not None and ref_layers is not None:
            for k in sorted(set(delta_layers.keys()).intersection(ref_layers.keys())):
                layerwise_cosine[k] = cosine_similarity_vec(delta_layers[k], ref_layers[k])

        return {
            "cosine_similarity": float(cos_sim),
            "cosine_leakage_score": float(abs(cos_sim)),
            "normalized_l2_reconstruction_error": float(recon_err),
            "layerwise_cosine": layerwise_cosine,
            "zero_norm": False,
        }

    def reconstruct_input_from_first_layer(
        self,
        grad_weight: np.ndarray,
        grad_bias: np.ndarray,
        true_input: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Analytical R-GAP/iDLG input reconstruction from a dense first layer's gradients:
            x_hat = grad_W[j, :] / grad_b[j]
        where j = argmax_k |grad_b[k]|.
        """
        gw = np.nan_to_num(np.asarray(grad_weight, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        gb = np.nan_to_num(np.asarray(grad_bias, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0)

        if gw.ndim != 2 or gb.size == 0 or gw.shape[0] != gb.size:
            raise ValueError("Expected grad_weight of shape (out_dim, in_dim) and matching grad_bias.")

        j = int(np.argmax(np.abs(gb)))
        denom = float(gb[j])
        if abs(denom) <= 1e-12:
            x_hat = np.zeros(gw.shape[1], dtype=np.float64)
            valid = False
        else:
            x_hat = gw[j, :] / denom
            valid = True

        out: Dict[str, Any] = {
            "reconstructed_input": x_hat,
            "selected_unit": j,
            "valid": valid,
        }
        if true_input is not None:
            x_true = np.nan_to_num(np.asarray(true_input, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
            out["input_cosine_similarity"] = cosine_similarity_vec(x_hat, x_true)
            out["input_mse"] = float(np.mean((x_hat - x_true) ** 2))
        return out

    def compute_mia_score(
        self,
        member_losses: np.ndarray,
        nonmember_losses: np.ndarray,
    ) -> Dict[str, float]:
        """
        Computes loss-threshold Membership Inference Attack (MIA) metrics.

        Lower sample loss indicates higher membership likelihood (score = -loss).
        """
        m_loss = np.asarray(member_losses, dtype=np.float64).ravel()
        nm_loss = np.asarray(nonmember_losses, dtype=np.float64).ravel()
        m_loss = m_loss[np.isfinite(m_loss)]
        nm_loss = nm_loss[np.isfinite(nm_loss)]

        if m_loss.size == 0 or nm_loss.size == 0:
            return {
                "mia_auroc": 0.5,
                "mia_advantage": 0.0,
                "mia_accuracy": 0.5,
                "loss_gap": 0.0,
            }

        scores = np.concatenate([-m_loss, -nm_loss])
        labels = np.concatenate([
            np.ones(m_loss.size, dtype=np.int64),
            np.zeros(nm_loss.size, dtype=np.int64),
        ])

        auroc = _exact_roc_auc(scores, labels)

        # Sweep candidate thresholds across unique sorted scores for exact Yeom advantage
        order = np.argsort(-scores, kind="mergesort")
        sorted_labels = labels[order]
        sorted_scores = scores[order]
        tp = np.cumsum(sorted_labels == 1, dtype=np.float64) / float(m_loss.size)
        fp = np.cumsum(sorted_labels == 0, dtype=np.float64) / float(nm_loss.size)

        # Evaluate only at threshold boundaries (end of tied blocks)
        boundary_mask = np.empty(len(sorted_scores), dtype=bool)
        boundary_mask[:-1] = sorted_scores[:-1] != sorted_scores[1:]
        boundary_mask[-1] = True

        tpr_b = tp[boundary_mask]
        fpr_b = fp[boundary_mask]
        advantage = float(np.max(np.abs(tpr_b - fpr_b)))
        best_acc = float(np.max(0.5 * (tpr_b + (1.0 - fpr_b))))
        loss_gap = float(np.mean(nm_loss) - np.mean(m_loss))

        return {
            "mia_auroc": float(auroc),
            "mia_advantage": float(np.clip(advantage, 0.0, 1.0)),
            "mia_accuracy": float(np.clip(best_acc, 0.5, 1.0)),
            "loss_gap": loss_gap,
        }

    def evaluate_privacy_risk(
        self,
        client_update_delta: TensorLike,
        reference_sample_grad: TensorLike,
        member_losses: Optional[np.ndarray] = None,
        nonmember_losses: Optional[np.ndarray] = None,
        round_idx: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Runs a combined gradient-inversion + MIA privacy audit and logs to leakage_history.
        """
        if round_idx is not None:
            self.set_round(round_idx)

        grad_metrics = self.compute_gradient_inversion_leakage(
            client_update_delta, reference_sample_grad
        )
        mia_metrics = (
            self.compute_mia_score(member_losses, nonmember_losses)
            if (member_losses is not None and nonmember_losses is not None)
            else {"mia_auroc": 0.5, "mia_advantage": 0.0, "mia_accuracy": 0.5, "loss_gap": 0.0}
        )

        # Composite risk in [0, 1]: max of gradient cosine leakage and normalized MIA advantage
        mia_risk = max(0.0, 2.0 * (mia_metrics["mia_auroc"] - 0.5))
        privacy_risk_score = float(
            np.clip(max(grad_metrics["cosine_leakage_score"], mia_risk), 0.0, 1.0)
        )

        record: Dict[str, Any] = {
            "round_idx": self.current_round,
            **grad_metrics,
            **mia_metrics,
            "privacy_risk_score": privacy_risk_score,
        }
        self.leakage_history.append(record)
        return record
