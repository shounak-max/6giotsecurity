"""
Evaluation Metrics for Federated Intrusion Detection.

Calculates:
- Utility: Macro-F1, Balanced Accuracy, Standard Accuracy, FPR, Specificity, Youden's J, G-Mean,
  Per-Class Precision/Recall/F1, MCC, Cohen's kappa, ROC-AUC, PR-AUC
- Rare-Class Recall: Per-class recall and tail-class macro F1 tracked for minority attack classes
- Calibration: Expected Calibration Error (ECE), Maximum Calibration Error (MCE), Brier score, NLL
- Robustness: Backdoor Attack Success Rate (ASR), Atypical Client Acceptance Rate, Adversarial Robustness Deltas
- Malicious Client Detection: Precision, Recall, F1, FPR, FRR, FNR, AUROC, AUPRC
- Privacy Leakage: Gradient inversion cosine/L2/SNR/proxy leakage and Membership Inference Attack (MIA) AUROC/advantage
- Statistical Significance: Paired Wilcoxon, paired t-test, TOST equivalence, Cohen's d, Cliff's delta,
  bootstrap CI, and Holm-Bonferroni step-down adjusted p-values
"""

from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np
from scipy import stats as scipy_stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    recall_score,
    roc_auc_score,
)


def compute_ids_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    rare_class_ids: Optional[List[int]] = None,
    benign_class_id: int = 0,
) -> Dict[str, float]:
    """
    Computes comprehensive IDS utility, per-class precision/recall/F1,
    binary attack-vs-benign discrimination (FPR, specificity, Youden's J, G-Mean),
    and minority/tail attack class metrics.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred_arr = np.asarray(y_pred, dtype=np.int64).ravel()

    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError(
            f"y_true and y_pred length mismatch: {len(y_true_arr)} vs {len(y_pred_arr)}"
        )

    if len(y_true_arr) == 0:
        metrics: Dict[str, float] = {
            "accuracy": 0.0,
            "balanced_accuracy": 0.0,
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "weighted_precision": 0.0,
            "weighted_recall": 0.0,
            "fpr": 0.0,
            "specificity": 0.0,
            "youden_j": 0.0,
            "g_mean": 0.0,
            "tail_class_macro_f1": 0.0,
        }
        if rare_class_ids is not None:
            for rc in rare_class_ids:
                metrics[f"precision_class_{rc}"] = 0.0
                metrics[f"recall_class_{rc}"] = 0.0
                metrics[f"f1_class_{rc}"] = 0.0
            if len(rare_class_ids) > 0:
                metrics["rare_class_mean_recall"] = 0.0
        return metrics

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    true_classes = np.unique(y_true_arr)
    true_recalls = recall_score(
        y_true_arr, y_pred_arr, labels=true_classes, average=None, zero_division=0
    )
    bal_acc = float(np.mean(true_recalls)) if len(true_recalls) > 0 else 0.0

    macro_p, macro_r, macro_f1_raw, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1_raw, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="weighted", zero_division=0
    )

    labels = np.sort(np.unique(np.concatenate([y_true_arr, y_pred_arr])))
    precisions, recalls, f1s, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average=None, zero_division=0
    )
    precision_map = {int(lbl): float(p) for lbl, p in zip(labels, precisions)}
    recall_map = {int(lbl): float(r) for lbl, r in zip(labels, recalls)}
    f1_map = {int(lbl): float(f) for lbl, f in zip(labels, f1s)}

    # False Positive Rate & Specificity (Benign vs Attack)
    benign_mask = y_true_arr == benign_class_id
    attack_mask = ~benign_mask
    if np.any(benign_mask):
        fp = int(np.sum((y_pred_arr != benign_class_id) & benign_mask))
        tn = int(np.sum((y_pred_arr == benign_class_id) & benign_mask))
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        specificity = float(tn / (fp + tn)) if (fp + tn) > 0 else 0.0
    else:
        fpr = 0.0
        specificity = 0.0

    if np.any(attack_mask):
        tp_att = int(np.sum((y_pred_arr != benign_class_id) & attack_mask))
        fn_att = int(np.sum((y_pred_arr == benign_class_id) & attack_mask))
        attack_tpr = float(tp_att / (tp_att + fn_att)) if (tp_att + fn_att) > 0 else 0.0
    else:
        attack_tpr = 0.0

    if np.any(benign_mask) and np.any(attack_mask):
        youden_j = float(attack_tpr + specificity - 1.0)
        g_mean = float(np.sqrt(max(0.0, attack_tpr * specificity)))
    else:
        youden_j = 0.0
        g_mean = 0.0

    metrics = {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": float(macro_f1_raw),
        "weighted_f1": float(weighted_f1_raw),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "fpr": fpr,
        "specificity": specificity,
        "youden_j": youden_j,
        "g_mean": g_mean,
    }

    for lbl in labels:
        ilbl = int(lbl)
        metrics[f"precision_class_{ilbl}"] = precision_map[ilbl]
        metrics[f"recall_class_{ilbl}"] = recall_map[ilbl]
        metrics[f"f1_class_{ilbl}"] = f1_map[ilbl]

    if rare_class_ids is not None:
        true_class_set = set(int(c) for c in true_classes)
        rare_recalls = []
        rare_f1s = []
        for rc in rare_class_ids:
            if rc in true_class_set and rc in recall_map:
                rc_recall = recall_map[rc]
                metrics[f"recall_class_{rc}"] = rc_recall
                rare_recalls.append(rc_recall)
                rare_f1s.append(f1_map[rc])
        if len(rare_recalls) > 0:
            metrics["rare_class_mean_recall"] = float(np.mean(rare_recalls))
            metrics["tail_class_macro_f1"] = float(np.mean(rare_f1s))
        else:
            if len(rare_class_ids) > 0:
                metrics["rare_class_mean_recall"] = 0.0
            metrics["tail_class_macro_f1"] = 0.0
    else:
        attack_true_classes = [int(c) for c in true_classes if int(c) != benign_class_id]
        if attack_true_classes:
            counts = {c: int(np.sum(y_true_arr == c)) for c in attack_true_classes}
            sorted_attack = sorted(attack_true_classes, key=lambda c: (counts[c], c))
            n_tail = max(1, len(sorted_attack) // 2)
            tail_classes = sorted_attack[:n_tail]
            metrics["tail_class_macro_f1"] = float(
                np.mean([f1_map.get(c, 0.0) for c in tail_classes])
            )
        else:
            metrics["tail_class_macro_f1"] = 0.0

    return metrics


def compute_concentrated_class_recall(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    concentrated_class_id: int,
) -> float:
    """Recall for exactly one concentrated rare class; denominator is test support."""
    y_true_arr = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred_arr = np.asarray(y_pred, dtype=np.int64).ravel()
    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError(
            f"y_true and y_pred length mismatch: {len(y_true_arr)} vs {len(y_pred_arr)}"
        )
    denominator = int(np.sum(y_true_arr == int(concentrated_class_id)))
    if denominator == 0:
        return 0.0
    numerator = int(
        np.sum(
            (y_true_arr == int(concentrated_class_id))
            & (y_pred_arr == int(concentrated_class_id))
        )
    )
    return float(numerator / denominator)


def compute_backdoor_asr(
    y_pred_triggered: np.ndarray,
    target_class: int = 0,
    y_true: Optional[np.ndarray] = None,
) -> float:
    """
    Attack Success Rate (ASR): Percentage of triggered non-target test samples
    that are successfully tricked into being classified as the target class.
    """
    y_pred_arr = np.asarray(y_pred_triggered)
    if len(y_pred_arr) == 0:
        return 0.0
    if y_true is not None:
        y_true_arr = np.asarray(y_true)
        non_target_mask = y_true_arr != target_class
        denom = int(np.sum(non_target_mask))
        if denom == 0:
            return 0.0
        success = int(np.sum((y_pred_arr == target_class) & non_target_mask))
        return float(success / denom)
    success = int(np.sum(y_pred_arr == target_class))
    return float(success / len(y_pred_arr))


def compute_atypical_acceptance_rate(
    accepted_client_ids: List[int],
    atypical_client_ids: List[int],
) -> float:
    """
    Computes the percentage of atypical / rare-class carrying clients
    that were successfully included in the robust aggregate.
    """
    if not atypical_client_ids:
        return 1.0
    accepted_atypical = set(accepted_client_ids).intersection(set(atypical_client_ids))
    return float(len(accepted_atypical) / len(atypical_client_ids))


def _normalize_probabilities(probs: np.ndarray) -> np.ndarray:
    """Sanitizes and normalizes probability inputs into a valid (N, C) probability simplex."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim == 1:
        p1 = np.nan_to_num(arr, nan=0.5, posinf=1.0, neginf=0.0)
        p1 = np.clip(p1, 0.0, 1.0)
        return np.stack([1.0 - p1, p1], axis=1)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected 1D or 2D (N, C>=2) probability array, got shape {arr.shape}")

    clean = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    clean = np.clip(clean, 0.0, None)
    row_sums = clean.sum(axis=1, keepdims=True)
    num_classes = clean.shape[1]
    uniform = np.full_like(clean, 1.0 / num_classes)
    safe_probs = np.where(row_sums > 1e-12, clean / np.maximum(row_sums, 1e-12), uniform)
    return safe_probs


def compute_calibration_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, float]:
    """
    Computes probability calibration metrics:
    - ECE (Expected Calibration Error): weighted |acc(B_m) - conf(B_m)| over equal-width bins.
    - MCE (Maximum Calibration Error): max_m |acc(B_m) - conf(B_m)|.
    - Brier Score: mean_i sum_c (p_{i,c} - 1[y_i == c])^2.
    - NLL (Negative Log-Likelihood): -mean_i log(max(p_{i, y_i}, 1e-12)).
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    y_true_arr = np.asarray(y_true, dtype=np.int64).ravel()
    n_samples = len(y_true_arr)
    if n_samples == 0:
        return {
            "ece": 0.0,
            "mce": 0.0,
            "brier_score": 0.0,
            "nll": 0.0,
            "mean_confidence": 0.0,
            "calibration_accuracy": 0.0,
        }

    probs_norm = _normalize_probabilities(probs)
    if probs_norm.shape[0] != n_samples:
        raise ValueError(
            f"y_true and probs sample count mismatch: {n_samples} vs {probs_norm.shape[0]}"
        )
    num_classes = probs_norm.shape[1]
    if np.any((y_true_arr < 0) | (y_true_arr >= num_classes)):
        raise ValueError(
            f"y_true labels must be in [0, {num_classes - 1}]"
        )

    p_target = np.clip(probs_norm[np.arange(n_samples), y_true_arr], 1e-12, 1.0)
    nll = float(-np.mean(np.log(p_target)))

    y_onehot = np.zeros_like(probs_norm)
    y_onehot[np.arange(n_samples), y_true_arr] = 1.0
    brier_score = float(np.mean(np.sum((probs_norm - y_onehot) ** 2, axis=1)))

    confidences = np.clip(np.max(probs_norm, axis=1), 0.0, 1.0)
    predictions = np.argmax(probs_norm, axis=1)
    correctness = (predictions == y_true_arr).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    for idx in range(n_bins):
        low = bin_edges[idx]
        high = bin_edges[idx + 1]
        if idx == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(np.sum(mask))
        if count > 0:
            bin_acc = float(np.mean(correctness[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            gap = abs(bin_acc - bin_conf)
            ece += (count / n_samples) * gap
            if gap > mce:
                mce = gap

    return {
        "ece": float(ece),
        "mce": float(mce),
        "brier_score": brier_score,
        "nll": nll,
        "mean_confidence": float(np.mean(confidences)),
        "calibration_accuracy": float(np.mean(correctness)),
    }


def compute_extended_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    rare_class_ids: Optional[List[int]] = None,
    benign_class_id: int = 0,
    n_bins: int = 15,
) -> Dict[str, float]:
    """
    Computes base IDS metrics plus MCC, Cohen's kappa, macro OVR ROC-AUC,
    macro OVR PR-AUC, and calibration metrics when y_prob is supplied.
    """
    metrics = compute_ids_metrics(
        y_true,
        y_pred,
        rare_class_ids=rare_class_ids,
        benign_class_id=benign_class_id,
    )

    y_true_arr = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred_arr = np.asarray(y_pred, dtype=np.int64).ravel()

    if len(y_true_arr) == 0:
        metrics.update(
            {
                "mcc": 0.0,
                "cohen_kappa": 0.0,
                "roc_auc": float("nan"),
                "pr_auc": float("nan"),
            }
        )
        return metrics

    unique_true = np.unique(y_true_arr)
    unique_pred = np.unique(y_pred_arr)
    if len(unique_true) < 2 and len(unique_pred) < 2:
        mcc = 0.0
        kappa = 0.0
    else:
        mcc_raw = float(matthews_corrcoef(y_true_arr, y_pred_arr))
        mcc = 0.0 if np.isnan(mcc_raw) else mcc_raw
        kappa_raw = float(cohen_kappa_score(y_true_arr, y_pred_arr))
        kappa = 0.0 if np.isnan(kappa_raw) else kappa_raw

    roc_auc = float("nan")
    pr_auc = float("nan")

    if y_prob is not None:
        probs_norm = _normalize_probabilities(y_prob)
        cal = compute_calibration_metrics(y_true_arr, probs_norm, n_bins=n_bins)
        metrics["ece"] = cal["ece"]
        metrics["mce"] = cal["mce"]
        metrics["brier_score"] = cal["brier_score"]
        metrics["nll"] = cal["nll"]

        num_classes = probs_norm.shape[1]
        if num_classes == 2 and set(unique_true.tolist()).issubset({0, 1}):
            if len(unique_true) == 2:
                roc_auc = float(roc_auc_score(y_true_arr, probs_norm[:, 1]))
                pr_auc = float(average_precision_score(y_true_arr, probs_norm[:, 1]))
        else:
            roc_list: List[float] = []
            pr_list: List[float] = []
            for cls_id in unique_true:
                if 0 <= int(cls_id) < num_classes:
                    y_bin = (y_true_arr == cls_id).astype(np.int64)
                    n_pos = int(np.sum(y_bin))
                    if 0 < n_pos < len(y_bin):
                        roc_list.append(float(roc_auc_score(y_bin, probs_norm[:, int(cls_id)])))
                        pr_list.append(float(average_precision_score(y_bin, probs_norm[:, int(cls_id)])))
            if roc_list:
                roc_auc = float(np.mean(roc_list))
            if pr_list:
                pr_auc = float(np.mean(pr_list))

    metrics["mcc"] = mcc
    metrics["cohen_kappa"] = kappa
    metrics["roc_auc"] = roc_auc
    metrics["pr_auc"] = pr_auc
    return metrics


def compute_adversarial_robustness_deltas(
    clean_metrics: Dict[str, float],
    attacked_metrics: Dict[str, float],
    metric_keys: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Computes utility degradation and relative retention between clean and
    adversarially attacked evaluations.
    """
    if metric_keys is None:
        candidate_keys = [
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "weighted_f1",
            "rare_class_mean_recall",
            "mcc",
            "fpr",
        ]
        metric_keys = [k for k in candidate_keys if k in clean_metrics and k in attacked_metrics]

    deltas: Dict[str, float] = {}
    utility_drops: List[float] = []
    for key in metric_keys:
        if key not in clean_metrics or key not in attacked_metrics:
            continue
        c_val = float(clean_metrics[key])
        a_val = float(attacked_metrics[key])
        if not (np.isfinite(c_val) and np.isfinite(a_val)):
            continue
        delta = a_val - c_val
        drop = c_val - a_val
        if abs(c_val) > 1e-12:
            retention = a_val / c_val
        elif abs(a_val) <= 1e-12:
            retention = 1.0
        else:
            retention = 0.0

        deltas[f"delta_{key}"] = float(delta)
        deltas[f"drop_{key}"] = float(drop)
        deltas[f"retention_{key}"] = float(retention)

        if key in {"accuracy", "balanced_accuracy", "macro_f1", "rare_class_mean_recall"}:
            utility_drops.append(drop)

    utility_metric_set = {"accuracy", "balanced_accuracy", "macro_f1", "rare_class_mean_recall"}
    has_utility_key = any(k in utility_metric_set for k in metric_keys)
    if utility_drops:
        deltas["mean_utility_drop"] = float(np.mean(utility_drops))
    elif has_utility_key:
        deltas["mean_utility_drop"] = float("nan")
    else:
        deltas["mean_utility_drop"] = 0.0
    return deltas


def compute_malicious_detection_metrics(
    y_malicious_true_ids: Union[List[int], np.ndarray],
    flagged_or_rejected_ids: Union[List[int], np.ndarray],
    all_client_ids: Union[List[int], np.ndarray],
    anomaly_scores: Optional[Dict[int, float]] = None,
) -> Dict[str, float]:
    """
    Computes client-level malicious detection performance:
    precision, recall (TPR), F1, FPR, FRR (benign false rejection rate),
    FNR, confusion counts, AUROC, and AUPRC when anomaly_scores are provided.
    """
    all_ids = sorted(set(int(cid) for cid in all_client_ids))
    all_set = set(all_ids)
    true_mal = set(int(cid) for cid in y_malicious_true_ids) & all_set
    pred_mal = set(int(cid) for cid in flagged_or_rejected_ids) & all_set

    tp = len(true_mal & pred_mal)
    fp = len(pred_mal - true_mal)
    fn = len(true_mal - pred_mal)
    tn = len(all_set - true_mal - pred_mal)

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float((2.0 * precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    frr = fpr  # False Rejection Rate of benign clients
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    auroc = float("nan")
    auprc = float("nan")
    if anomaly_scores is not None and len(all_ids) >= 2 and 0 < len(true_mal) < len(all_ids):
        y_true_bin = np.array([1 if cid in true_mal else 0 for cid in all_ids], dtype=np.int64)
        raw_scores = np.array(
            [float(anomaly_scores.get(cid, 0.0)) for cid in all_ids], dtype=np.float64
        )
        safe_scores = np.nan_to_num(raw_scores, nan=0.0, posinf=1e12, neginf=-1e12)
        auroc = float(roc_auc_score(y_true_bin, safe_scores))
        auprc = float(average_precision_score(y_true_bin, safe_scores))

    return {
        "precision": precision,
        "recall": recall,
        "tpr": recall,
        "f1": f1,
        "fpr": fpr,
        "frr": frr,
        "fnr": fnr,
        "auroc": auroc,
        "auprc": auprc,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
    }


def _flatten_grad_pair(
    vec_a: Union[Dict[str, np.ndarray], np.ndarray],
    vec_b: Union[Dict[str, np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Flattens and aligns two gradient/update representations (dicts or ndarrays)."""
    if isinstance(vec_a, dict) and isinstance(vec_b, dict):
        common_keys = sorted(set(vec_a.keys()) & set(vec_b.keys()))
        if not common_keys:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        flat_a = np.concatenate([np.asarray(vec_a[k], dtype=np.float64).ravel() for k in common_keys])
        flat_b = np.concatenate([np.asarray(vec_b[k], dtype=np.float64).ravel() for k in common_keys])
    elif isinstance(vec_a, dict):
        keys = sorted(vec_a.keys())
        flat_a = np.concatenate([np.asarray(vec_a[k], dtype=np.float64).ravel() for k in keys]) if keys else np.zeros(0, dtype=np.float64)
        flat_b = np.asarray(vec_b, dtype=np.float64).ravel()
    elif isinstance(vec_b, dict):
        keys = sorted(vec_b.keys())
        flat_a = np.asarray(vec_a, dtype=np.float64).ravel()
        flat_b = np.concatenate([np.asarray(vec_b[k], dtype=np.float64).ravel() for k in keys]) if keys else np.zeros(0, dtype=np.float64)
    else:
        flat_a = np.asarray(vec_a, dtype=np.float64).ravel()
        flat_b = np.asarray(vec_b, dtype=np.float64).ravel()

    flat_a = np.nan_to_num(flat_a, nan=0.0, posinf=0.0, neginf=0.0)
    flat_b = np.nan_to_num(flat_b, nan=0.0, posinf=0.0, neginf=0.0)
    return flat_a, flat_b


def compute_privacy_leakage_metrics(
    client_update_delta: Union[Dict[str, np.ndarray], np.ndarray],
    reference_sample_grad: Union[Dict[str, np.ndarray], np.ndarray],
    member_losses: Optional[np.ndarray] = None,
    nonmember_losses: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Computes empirical gradient leakage and membership inference leakage metrics:
    - grad_cosine_similarity, grad_abs_cosine_similarity, grad_l2_distance
    - grad_normalized_l2_error: ||u/||u|| - g/||g||||_2
    - grad_snr_db: 10 * log10((||g||^2 + eps) / (||u - g||^2 + eps))
    - mia_auroc, mia_advantage (Yeom et al. max_tau |TPR - FPR|), mia_loss_gap,
      mia_best_attack_accuracy when member/nonmember losses are provided.
    """
    u, g = _flatten_grad_pair(client_update_delta, reference_sample_grad)
    if len(u) != len(g):
        raise ValueError(
            f"Gradient dimension mismatch: client_update_delta ({len(u)}) vs reference_sample_grad ({len(g)})"
        )

    eps = 1e-12
    norm_u = float(np.linalg.norm(u))
    norm_g = float(np.linalg.norm(g))

    if len(u) == 0:
        cos_sim = 0.0
        l2_dist = 0.0
        norm_l2_err = 0.0
        snr_db = 0.0
        inv_mse = 0.0
        inv_proxy = 0.0
    else:
        if norm_u > eps and norm_g > eps:
            cos_sim = float(np.clip(np.dot(u, g) / (norm_u * norm_g), -1.0, 1.0))
            norm_l2_err = float(np.linalg.norm((u / norm_u) - (g / norm_g)))
            inv_proxy = float(abs(cos_sim) / (1.0 + norm_l2_err))
        else:
            cos_sim = 0.0
            norm_l2_err = float(np.sqrt(2.0)) if (norm_u > eps or norm_g > eps) else 0.0
            inv_proxy = 0.0

        diff_norm = float(np.linalg.norm(u - g))
        l2_dist = diff_norm
        inv_mse = float(np.mean((u - g) ** 2))
        snr_db = float(10.0 * np.log10((norm_g ** 2 + eps) / (diff_norm ** 2 + eps)))

    mia_auroc = float("nan")
    mia_advantage = float("nan")
    mia_loss_gap = float("nan")
    mia_best_acc = float("nan")

    if member_losses is not None and nonmember_losses is not None:
        m_loss = np.asarray(member_losses, dtype=np.float64).ravel()
        nm_loss = np.asarray(nonmember_losses, dtype=np.float64).ravel()
        m_loss = m_loss[np.isfinite(m_loss)]
        nm_loss = nm_loss[np.isfinite(nm_loss)]

        if len(m_loss) > 0 and len(nm_loss) > 0:
            mia_loss_gap = float(np.mean(nm_loss) - np.mean(m_loss))
            y_mia = np.concatenate([np.ones(len(m_loss), dtype=np.int64), np.zeros(len(nm_loss), dtype=np.int64)])
            scores_mia = np.concatenate([-m_loss, -nm_loss])

            if np.ptp(scores_mia) <= eps:
                mia_auroc = 0.5
                mia_advantage = 0.0
                mia_best_acc = float(max(len(m_loss), len(nm_loss)) / len(y_mia))
            else:
                mia_auroc = float(roc_auc_score(y_mia, scores_mia))
                # Exact Yeom advantage = max_tau |TPR(tau) - FPR(tau)| over sorted unique scores
                order = np.argsort(-scores_mia, kind="mergesort")
                y_sorted = y_mia[order]
                s_sorted = scores_mia[order]
                tps = np.cumsum(y_sorted)
                fps = np.cumsum(1 - y_sorted)
                # Keep only indices where threshold changes
                distinct = np.r_[np.nonzero(np.diff(s_sorted))[0], len(s_sorted) - 1]
                tpr = tps[distinct] / len(m_loss)
                fpr = fps[distinct] / len(nm_loss)
                mia_advantage = float(np.max(np.abs(tpr - fpr)))
                accs = (tps[distinct] + (len(nm_loss) - fps[distinct])) / len(y_mia)
                mia_best_acc = max(float(np.max(accs)), float(len(nm_loss) / len(y_mia)))

    return {
        "grad_cosine_similarity": cos_sim,
        "cosine_similarity": cos_sim,
        "grad_abs_cosine_similarity": abs(cos_sim),
        "grad_l2_distance": l2_dist,
        "l2_distance": l2_dist,
        "grad_normalized_l2_error": norm_l2_err,
        "grad_inversion_mse": inv_mse,
        "grad_inversion_proxy": inv_proxy,
        "grad_snr_db": snr_db,
        "grad_leakage_risk": abs(cos_sim),
        "mia_auroc": mia_auroc,
        "mia_advantage": mia_advantage,
        "mia_loss_gap": mia_loss_gap,
        "mia_best_attack_accuracy": mia_best_acc,
    }


def compute_statistical_significance(
    scores_a: Union[List[float], np.ndarray],
    scores_b: Union[List[float], np.ndarray],
    tost_margin: float = 0.02,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Computes paired and non-parametric statistical comparison metrics between
    paired observations scores_a and scores_b (difference d = a - b):
    - Paired Wilcoxon signed-rank test (wilcoxon_stat, wilcoxon_p)
    - Paired Student t-test (t_stat, t_p)
    - TOST equivalence test against [-tost_margin, +tost_margin] (tost_p, tost_equivalent)
    - Effect sizes: paired Cohen's d (cohens_d) and Cliff's delta (cliffs_delta)
    - Seeded bootstrap 95% confidence interval for mean(a - b) (ci_low, ci_high)
    """
    a = np.asarray(scores_a, dtype=np.float64).ravel()
    b = np.asarray(scores_b, dtype=np.float64).ravel()
    if len(a) != len(b):
        raise ValueError(f"scores_a and scores_b must have same length, got {len(a)} vs {len(b)}")

    valid_mask = np.isfinite(a) & np.isfinite(b)
    a = a[valid_mask]
    b = b[valid_mask]
    n = len(a)

    holm_pair = holm_adjusted_p({"wilcoxon_p": 1.0, "t_p": 1.0})
    if n == 0:
        return {
            "n": 0,
            "mean_diff": 0.0,
            "median_diff": 0.0,
            "std_diff": 0.0,
            "wilcoxon_stat": 0.0,
            "wilcoxon_p": 1.0,
            "wilcoxon_p_holm": 1.0,
            "t_stat": 0.0,
            "t_p": 1.0,
            "t_p_holm": 1.0,
            "holm_adjusted_p": holm_pair,
            "tost_p": 1.0,
            "tost_equivalent": False,
            "tost_margin": float(tost_margin),
            "cohens_d": 0.0,
            "cliffs_delta": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
        }

    d = a - b
    mean_diff = float(np.mean(d))
    median_diff = float(np.median(d))

    if n == 1:
        return {
            "n": 1,
            "mean_diff": mean_diff,
            "median_diff": median_diff,
            "std_diff": 0.0,
            "wilcoxon_stat": 0.0,
            "wilcoxon_p": 1.0,
            "wilcoxon_p_holm": 1.0,
            "t_stat": 0.0,
            "t_p": 1.0,
            "t_p_holm": 1.0,
            "holm_adjusted_p": holm_pair,
            "tost_p": 0.0 if abs(mean_diff) < tost_margin else 1.0,
            "tost_equivalent": bool(abs(mean_diff) < tost_margin),
            "tost_margin": float(tost_margin),
            "cohens_d": 0.0,
            "cliffs_delta": float(np.sign(mean_diff)),
            "ci_low": mean_diff,
            "ci_high": mean_diff,
        }

    std_diff = float(np.std(d, ddof=1))
    eps = 1e-15

    # Paired Wilcoxon signed-rank test
    if np.all(np.abs(d) <= eps):
        wilcoxon_stat = 0.0
        wilcoxon_p = 1.0
    else:
        w_res = scipy_stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        wilcoxon_stat = float(w_res.statistic)
        wilcoxon_p = float(w_res.pvalue)

    # Paired t-test & TOST equivalence
    if std_diff <= eps:
        if abs(mean_diff) <= eps:
            t_stat = 0.0
            t_p = 1.0
        else:
            t_stat = float(np.sign(mean_diff) * 1e6)
            t_p = 0.0
        tost_p = 0.0 if abs(mean_diff) < tost_margin else 1.0
        cohens_d = 0.0
    else:
        t_res = scipy_stats.ttest_rel(a, b)
        t_stat = float(t_res.statistic)
        t_p = float(t_res.pvalue)

        se = std_diff / np.sqrt(n)
        t_lower = (mean_diff + tost_margin) / se
        t_upper = (mean_diff - tost_margin) / se
        p_lower = float(scipy_stats.t.sf(t_lower, df=n - 1))
        p_upper = float(scipy_stats.t.cdf(t_upper, df=n - 1))
        tost_p = float(max(p_lower, p_upper))
        cohens_d = float(mean_diff / std_diff)

    # Cliff's delta (non-parametric dominance effect size in [-1, 1])
    diff_matrix = a[:, None] - b[None, :]
    cliffs_delta = float((np.sum(diff_matrix > 0) - np.sum(diff_matrix < 0)) / (n * n))

    # Deterministic seeded bootstrap 95% CI on mean paired difference
    rng = np.random.default_rng(seed)
    n_boot = max(1, int(n_bootstrap))
    boot_indices = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[boot_indices].mean(axis=1)
    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))

    holm_pair = holm_adjusted_p({"wilcoxon_p": wilcoxon_p, "t_p": t_p})

    return {
        "n": int(n),
        "mean_diff": mean_diff,
        "median_diff": median_diff,
        "std_diff": std_diff,
        "wilcoxon_stat": wilcoxon_stat,
        "wilcoxon_p": wilcoxon_p,
        "wilcoxon_p_holm": float(holm_pair["wilcoxon_p"]),
        "t_stat": t_stat,
        "t_p": t_p,
        "t_p_holm": float(holm_pair["t_p"]),
        "holm_adjusted_p": holm_pair,
        "tost_p": tost_p,
        "tost_equivalent": bool(tost_p < 0.05),
        "tost_margin": float(tost_margin),
        "cohens_d": cohens_d,
        "cliffs_delta": cliffs_delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def holm_adjusted_p(
    p_values: Union[Sequence[float], np.ndarray, Dict[str, float]],
) -> Union[List[float], Dict[str, float]]:
    """
    Computes Holm-Bonferroni step-down adjusted p-values preserving input
    structure (list for sequence/ndarray inputs, dict for mapping inputs).
    """
    is_dict = isinstance(p_values, dict)
    if is_dict:
        keys = list(p_values.keys())
        raw_arr = np.asarray([float(p_values[k]) for k in keys], dtype=np.float64)
    else:
        keys = []
        raw_arr = np.asarray(list(p_values), dtype=np.float64).ravel() if not isinstance(p_values, np.ndarray) else np.asarray(p_values, dtype=np.float64).ravel()

    n = len(raw_arr)
    if n == 0:
        return {} if is_dict else []

    adjusted = np.full(n, np.nan, dtype=np.float64)
    finite_idx = np.flatnonzero(np.isfinite(raw_arr))
    m_valid = len(finite_idx)

    if m_valid > 0:
        valid_p = np.clip(raw_arr[finite_idx], 0.0, 1.0)
        order = np.argsort(valid_p, kind="mergesort")
        sorted_p = valid_p[order]

        running_max = 0.0
        adj_sorted = np.empty(m_valid, dtype=np.float64)
        for rank in range(m_valid):
            scaled = (m_valid - rank) * float(sorted_p[rank])
            running_max = max(running_max, scaled)
            adj_sorted[rank] = min(1.0, running_max)

        adj_valid = np.empty(m_valid, dtype=np.float64)
        adj_valid[order] = adj_sorted
        adjusted[finite_idx] = adj_valid

    out_list = [float(val) for val in adjusted]
    if is_dict:
        return {k: v for k, v in zip(keys, out_list)}
    return out_list


def apply_holm_bonferroni(
    p_values: Union[Sequence[float], np.ndarray, Dict[str, float]],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Applies Holm-Bonferroni step-down multiple-testing correction and returns
    adjusted p-values alongside rejection decisions at significance level alpha.
    """
    if not (0.0 < float(alpha) <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")

    is_dict = isinstance(p_values, dict)
    adj = holm_adjusted_p(p_values)

    if is_dict:
        raw_map = {k: float(v) for k, v in p_values.items()}
        adj_map = adj  # type: ignore[assignment]
        rej_map = {
            k: bool(np.isfinite(v) and v <= float(alpha))
            for k, v in adj_map.items()
        }
        return {
            "raw_p_values": raw_map,
            "holm_adjusted_p": adj_map,
            "adjusted_p_values": adj_map,
            "rejected": rej_map,
            "alpha": float(alpha),
            "n_tests": len(raw_map),
            "n_rejected": int(sum(1 for flag in rej_map.values() if flag)),
        }

    raw_list = [float(v) for v in (p_values.ravel() if isinstance(p_values, np.ndarray) else p_values)]
    adj_list = adj  # type: ignore[assignment]
    rej_list = [bool(np.isfinite(v) and v <= float(alpha)) for v in adj_list]
    return {
        "raw_p_values": raw_list,
        "holm_adjusted_p": adj_list,
        "adjusted_p_values": adj_list,
        "rejected": rej_list,
        "alpha": float(alpha),
        "n_tests": len(raw_list),
        "n_rejected": int(sum(1 for flag in rej_list if flag)),
    }


def compute_all_research_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    rare_class_ids: Optional[List[int]] = None,
    benign_class_id: int = 0,
    y_pred_triggered: Optional[np.ndarray] = None,
    backdoor_target_class: int = 0,
    y_true_triggered: Optional[np.ndarray] = None,
    accepted_client_ids: Optional[List[int]] = None,
    atypical_client_ids: Optional[List[int]] = None,
    malicious_true_ids: Optional[Union[List[int], np.ndarray]] = None,
    flagged_or_rejected_ids: Optional[Union[List[int], np.ndarray]] = None,
    all_client_ids: Optional[Union[List[int], np.ndarray]] = None,
    anomaly_scores: Optional[Dict[int, float]] = None,
    clean_metrics: Optional[Dict[str, float]] = None,
    client_update_delta: Optional[Union[Dict[str, np.ndarray], np.ndarray]] = None,
    reference_sample_grad: Optional[Union[Dict[str, np.ndarray], np.ndarray]] = None,
    member_losses: Optional[np.ndarray] = None,
    nonmember_losses: Optional[np.ndarray] = None,
    paired_baseline_scores: Optional[Union[List[float], np.ndarray]] = None,
    paired_method_scores: Optional[Union[List[float], np.ndarray]] = None,
    p_values: Optional[Union[Sequence[float], np.ndarray, Dict[str, float]]] = None,
    alpha: float = 0.05,
    n_bins: int = 15,
    tost_margin: float = 0.02,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Computes the unified research evaluation dictionary across classification,
    minority/tail performance, probability calibration, malicious client detection,
    adversarial deltas, privacy leakage, and Holm-Bonferroni significance.
    All metrics are computed strictly from supplied arrays with no placeholders.
    """
    metrics: Dict[str, Any] = compute_extended_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        rare_class_ids=rare_class_ids,
        benign_class_id=benign_class_id,
        n_bins=n_bins,
    )

    # Ensure rare_class_mean_recall is always present when rare_class_ids was omitted
    if "rare_class_mean_recall" not in metrics:
        y_true_arr = np.asarray(y_true, dtype=np.int64).ravel()
        true_classes = np.unique(y_true_arr)
        attack_classes = [int(c) for c in true_classes if int(c) != benign_class_id]
        if attack_classes:
            counts = {c: int(np.sum(y_true_arr == c)) for c in attack_classes}
            sorted_attack = sorted(attack_classes, key=lambda c: (counts[c], c))
            n_tail = max(1, len(sorted_attack) // 2)
            tail_classes = sorted_attack[:n_tail]
            metrics["rare_class_mean_recall"] = float(
                np.mean([metrics.get(f"recall_class_{c}", 0.0) for c in tail_classes])
            )
        else:
            metrics["rare_class_mean_recall"] = 0.0

    # Ensure calibration keys exist without fabricating numbers when y_prob is absent
    for cal_key in ("ece", "mce", "brier_score", "nll"):
        if cal_key not in metrics:
            metrics[cal_key] = float("nan")

    if y_pred_triggered is not None:
        metrics["backdoor_asr"] = compute_backdoor_asr(
            y_pred_triggered,
            target_class=backdoor_target_class,
            y_true=y_true_triggered,
        )

    if accepted_client_ids is not None and atypical_client_ids is not None:
        metrics["atypical_acceptance_rate"] = compute_atypical_acceptance_rate(
            accepted_client_ids, atypical_client_ids
        )

    if all_client_ids is not None:
        mal_metrics = compute_malicious_detection_metrics(
            y_malicious_true_ids=malicious_true_ids if malicious_true_ids is not None else [],
            flagged_or_rejected_ids=flagged_or_rejected_ids if flagged_or_rejected_ids is not None else [],
            all_client_ids=all_client_ids,
            anomaly_scores=anomaly_scores,
        )
        for mk, mv in mal_metrics.items():
            metrics[f"mal_{mk}"] = mv
    else:
        for mk in (
            "precision",
            "recall",
            "tpr",
            "f1",
            "fpr",
            "frr",
            "fnr",
            "auroc",
            "auprc",
            "tp",
            "fp",
            "fn",
            "tn",
        ):
            metrics[f"mal_{mk}"] = float("nan")

    if clean_metrics is not None:
        adv_deltas = compute_adversarial_robustness_deltas(clean_metrics, metrics)
        metrics.update(adv_deltas)

    if client_update_delta is not None and reference_sample_grad is not None:
        priv = compute_privacy_leakage_metrics(
            client_update_delta=client_update_delta,
            reference_sample_grad=reference_sample_grad,
            member_losses=member_losses,
            nonmember_losses=nonmember_losses,
        )
        metrics.update(priv)
    elif member_losses is not None and nonmember_losses is not None:
        priv = compute_privacy_leakage_metrics(
            client_update_delta=np.zeros(0, dtype=np.float64),
            reference_sample_grad=np.zeros(0, dtype=np.float64),
            member_losses=member_losses,
            nonmember_losses=nonmember_losses,
        )
        for mk in ("mia_auroc", "mia_advantage", "mia_loss_gap", "mia_best_attack_accuracy"):
            metrics[mk] = priv[mk]

    sig_res: Optional[Dict[str, Any]] = None
    if paired_baseline_scores is not None and paired_method_scores is not None:
        sig_res = compute_statistical_significance(
            scores_a=paired_method_scores,
            scores_b=paired_baseline_scores,
            tost_margin=tost_margin,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        metrics["significance"] = sig_res

    if p_values is not None:
        metrics["holm_bonferroni"] = apply_holm_bonferroni(p_values, alpha=alpha)
    elif sig_res is not None:
        metrics["holm_bonferroni"] = apply_holm_bonferroni(
            {"wilcoxon_p": sig_res["wilcoxon_p"], "t_p": sig_res["t_p"]},
            alpha=alpha,
        )
    else:
        metrics["holm_bonferroni"] = apply_holm_bonferroni([], alpha=alpha)

    return metrics
