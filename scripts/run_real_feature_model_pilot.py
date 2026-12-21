"""Compare full-feature and train-ranked MLPs on real NF-ToN-IoT-V2 flows."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

from analyze_real_nf_ton_iot_features import (  # noqa: E402
    DEFAULT_DATASET_PATH,
    _reservoir_sample,
    _stratified_train_root_test_indices,
)
from fl_ids.attack_feature_selector import AttackFeatureSelector  # noqa: E402
from fl_ids.models.mlp import EdgeIDSMLP  # noqa: E402


DEFAULT_OUTPUT_PATH = (
    REPO_ROOT
    / "results"
    / "real_feature_analysis"
    / "feature_mlp_pilot.json"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fit_transform(
    X_train: np.ndarray,
    X_other: np.ndarray,
) -> tuple:
    train = np.asarray(X_train, dtype=np.float64).copy()
    other = np.asarray(X_other, dtype=np.float64).copy()
    train[~np.isfinite(train)] = np.nan
    medians = np.nanmedian(train, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    train_rows, train_cols = np.where(~np.isfinite(train))
    other_rows, other_cols = np.where(~np.isfinite(other))
    train[train_rows, train_cols] = medians[train_cols]
    other[other_rows, other_cols] = medians[other_cols]

    clip = np.quantile(train, 0.999, axis=0)
    train = np.minimum(train, clip)
    other = np.minimum(other, clip)
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale < 1e-12] = 1.0
    return (
        ((train - mean) / scale).astype(np.float32),
        ((other - mean) / scale).astype(np.float32),
    )


def _train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_classes: int,
    seed: int,
    epochs: int,
    batch_size: int,
) -> tuple:
    torch.manual_seed(seed)
    model = EdgeIDSMLP(
        input_dim=X_train.shape[1],
        num_classes=num_classes,
        hidden_dims=[128, 64],
        dropout=0.2,
        use_batchnorm=True,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    criterion = torch.nn.CrossEntropyLoss()
    features = torch.from_numpy(np.asarray(X_train, dtype=np.float32))
    labels = torch.from_numpy(np.asarray(y_train, dtype=np.int64))

    cpu_start = time.process_time_ns()
    wall_start = time.perf_counter_ns()
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(labels))
        for start in range(0, len(order), batch_size):
            batch_indices = order[start : start + batch_size]
            optimizer.zero_grad()
            logits = model(features[batch_indices])
            loss = criterion(logits, labels[batch_indices])
            loss.backward()
            optimizer.step()
    training_cpu_ns = time.process_time_ns() - cpu_start
    training_wall_ns = time.perf_counter_ns() - wall_start
    return model, int(training_cpu_ns), int(training_wall_ns)


def _predict(model: EdgeIDSMLP, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        return torch.argmax(
            model(torch.from_numpy(np.asarray(X, dtype=np.float32))),
            dim=1,
        ).cpu().numpy()


def _metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    class_priors: np.ndarray,
) -> Dict[str, object]:
    n_classes = len(class_names)
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    for actual, predicted in zip(y_true, y_pred):
        confusion[int(actual), int(predicted)] += 1

    support = confusion.sum(axis=1)
    predicted_count = confusion.sum(axis=0)
    true_positive = np.diag(confusion).astype(np.float64)
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros(n_classes, dtype=np.float64),
        where=support > 0,
    )
    precision = np.divide(
        true_positive,
        predicted_count,
        out=np.zeros(n_classes, dtype=np.float64),
        where=predicted_count > 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros(n_classes, dtype=np.float64),
        where=(precision + recall) > 0,
    )
    conditional_confusion = np.divide(
        confusion,
        support[:, None],
        out=np.zeros_like(confusion, dtype=np.float64),
        where=support[:, None] > 0,
    )
    population_confusion = class_priors[:, None] * conditional_confusion
    population_predicted_count = population_confusion.sum(axis=0)
    population_precision = np.divide(
        np.diag(population_confusion),
        population_predicted_count,
        out=np.zeros(n_classes, dtype=np.float64),
        where=population_predicted_count > 0,
    )
    population_f1 = np.divide(
        2.0 * population_precision * recall,
        population_precision + recall,
        out=np.zeros(n_classes, dtype=np.float64),
        where=(population_precision + recall) > 0,
    )
    return {
        "balanced_sample_accuracy": float(np.mean(recall)),
        "macro_f1_balanced_sample": float(np.mean(f1)),
        "population_prior_adjusted_accuracy": float(
            np.sum(class_priors * recall)
        ),
        "population_prior_adjusted_macro_f1": float(np.mean(population_f1)),
        "per_class_recall": {
            class_names[index]: float(recall[index])
            for index in range(n_classes)
        },
        "per_class_f1_balanced_sample": {
            class_names[index]: float(f1[index])
            for index in range(n_classes)
        },
        "test_support": {
            class_names[index]: int(support[index])
            for index in range(n_classes)
        },
        "confusion_matrix": confusion.tolist(),
    }


def _inference_latency_ms(model: EdgeIDSMLP, X: np.ndarray, seed: int) -> Dict[str, float]:
    model.eval()
    tensor = torch.from_numpy(np.asarray(X, dtype=np.float32))
    rng = np.random.RandomState(seed)
    sample_indices = rng.randint(0, len(tensor), size=350)
    with torch.inference_mode():
        for index in sample_indices[:50]:
            model(tensor[index : index + 1])
        latencies = []
        for index in sample_indices[50:]:
            start = time.perf_counter_ns()
            model(tensor[index : index + 1])
            latencies.append(time.perf_counter_ns() - start)
    return {
        "batch_size": 1,
        "p50_ms": float(np.percentile(latencies, 50) / 1_000_000.0),
        "p95_ms": float(np.percentile(latencies, 95) / 1_000_000.0),
        "measured_calls": len(latencies),
    }


def _model_cost(model: EdgeIDSMLP) -> Dict[str, int]:
    return {
        "trainable_parameters": int(
            sum(parameter.numel() for parameter in model.parameters())
        ),
        "parameter_bytes_float32": int(
            sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
        ),
        "multiply_add_flops_per_flow_estimate": int(
            sum(
                2 * module.in_features * module.out_features
                for module in model.modules()
                if isinstance(module, torch.nn.Linear)
            )
        ),
    }


def run_pilot(
    dataset_path: Path,
    output_path: Path,
    sample_seed: int = 42,
    seeds: Optional[List[int]] = None,
    quota_per_class: int = 1000,
    top_k: int = 20,
    epochs: int = 10,
) -> Dict[str, object]:
    if not dataset_path.is_file():
        raise FileNotFoundError(f"NF-ToN-IoT-V2 Parquet file not found: {dataset_path}")
    if seeds is None:
        seeds = [42, 43, 44, 45, 46]
    if epochs < 1:
        raise ValueError("epochs must be positive")

    torch.set_num_threads(1)
    parquet_sample, source_counts, _, _, _ = _reservoir_sample(
        dataset_path,
        quota_per_class,
        sample_seed,
    )
    parquet = pq.ParquetFile(str(dataset_path))
    feature_names = [
        column
        for column in parquet.schema.names
        if column not in {"Attack", "Label", "IPV4_SRC_ADDR", "IPV4_DST_ADDR"}
    ]
    sample_rows_before_dedup = len(parquet_sample)
    parquet_sample = parquet_sample.drop_duplicates(
        subset=feature_names + ["Attack", "Label"]
    ).reset_index(drop=True)
    duplicates_removed = sample_rows_before_dedup - len(parquet_sample)
    class_names = ["Benign"] + sorted(
        name for name in source_counts if name != "Benign"
    )
    class_to_id = {name: index for index, name in enumerate(class_names)}
    y = parquet_sample["Attack"].map(class_to_id).to_numpy(dtype=np.int64)
    X = parquet_sample[feature_names].to_numpy(dtype=np.float64)
    total_source_rows = sum(source_counts.values())
    priors = np.asarray(
        [source_counts[name] / total_source_rows for name in class_names],
        dtype=np.float64,
    )

    per_seed: List[Dict[str, object]] = []
    for seed in seeds:
        train_idx, root_idx, test_idx = _stratified_train_root_test_indices(y, seed)
        X_train_raw = X[train_idx]
        X_test_raw = X[test_idx]
        y_train = y[train_idx]
        y_test = y[test_idx]
        X_train_rank = X_train_raw.copy()
        X_train_rank[~np.isfinite(X_train_rank)] = np.nan
        rank_medians = np.nanmedian(X_train_rank, axis=0)
        rank_medians = np.where(np.isfinite(rank_medians), rank_medians, 0.0)
        missing_rows, missing_columns = np.where(~np.isfinite(X_train_rank))
        X_train_rank[missing_rows, missing_columns] = rank_medians[missing_columns]
        selector = AttackFeatureSelector(top_k=top_k).fit(
            X_train_rank,
            y_train,
            class_priors={
                class_to_id[name]: priors[class_to_id[name]]
                for name in class_names
            },
        )
        X_train_full, X_test_full = _fit_transform(X_train_raw, X_test_raw)
        selected = selector.selected_indices_
        X_train_selected = X_train_full[:, selected]
        X_test_selected = X_test_full[:, selected]

        model_results: Dict[str, object] = {}
        for name, train_data, test_data in (
            ("all_41_features", X_train_full, X_test_full),
            ("selected_features", X_train_selected, X_test_selected),
        ):
            model, train_cpu_ns, train_wall_ns = _train_model(
                train_data,
                y_train,
                len(class_names),
                seed,
                epochs,
                batch_size=256,
            )
            predictions = _predict(model, test_data)
            model_results[name] = {
                "metrics": _metrics(y_test, predictions, class_names, priors),
                "training_cpu_seconds": train_cpu_ns / 1_000_000_000.0,
                "training_wall_seconds": train_wall_ns / 1_000_000_000.0,
                "inference_latency": _inference_latency_ms(
                    model,
                    test_data,
                    seed,
                ),
                "model_cost": _model_cost(model),
            }
        per_seed.append(
            {
                "seed": seed,
                "train_rows": len(train_idx),
                "reserved_root_rows_not_used_by_classifier": len(root_idx),
                "test_rows": len(test_idx),
                "selected_feature_names": [
                    feature_names[int(index)] for index in selected
                ],
                "models": model_results,
            }
        )
        print(
            f"seed={seed} "
            f"full_bal_acc={model_results['all_41_features']['metrics']['balanced_sample_accuracy']:.4f} "
            f"selected_bal_acc={model_results['selected_features']['metrics']['balanced_sample_accuracy']:.4f}"
        )

    result: Dict[str, object] = {
        "study": "Real-data feature-selection classifier pilot",
        "data": {
            "path": str(dataset_path),
            "sha256": _sha256(dataset_path),
            "source_rows": total_source_rows,
            "class_counts": {name: int(source_counts[name]) for name in class_names},
            "class_priors": {
                name: float(priors[class_to_id[name]])
                for name in class_names
            },
            "feature_count": len(feature_names),
            "feature_names": feature_names,
            "sample_rows_before_dedup": sample_rows_before_dedup,
            "sample_rows_after_dedup": len(parquet_sample),
            "duplicate_rows_removed_before_split": duplicates_removed,
        },
        "protocol": {
            "sample": "uniform per-class reservoir sample of real Parquet rows",
            "sample_seed": sample_seed,
            "sample_quota_per_class": quota_per_class,
            "seeds": seeds,
            "split": "stratified 70% train, 10% reserved root, 20% test per seed",
            "feature_selection": (
                f"top {top_k} features by macro class-vs-rest Jensen-Shannon divergence; "
                "fitted only on that seed's train split, greedily omitting features "
                "with absolute train correlation >= 0.995"
            ),
            "models": (
                "same EdgeIDSMLP [128, 64], dropout 0.2, Adam lr 0.005, "
                f"{epochs} epochs, batch size 256; full 41 features vs selected subset"
            ),
            "runtime": {
                "device": "CPU",
                "torch_threads": torch.get_num_threads(),
                "cpu_model": platform.processor(),
            },
            "seed_interpretation": (
                "Repeated stratified holdouts on one fixed per-class sample; test records overlap "
                "between seeds, so per-seed standard deviations are descriptive, not independent-sample confidence intervals."
            ),
        },
        "per_seed": per_seed,
        "limitations": [
            "This is a supervised classification and edge-cost pilot, not a federated poisoning-defense comparison.",
            "Class-stratified sampling changes the sampled class proportions; prior-adjusted metrics reweight class-conditional test results using exact source priors.",
            "Model FLOPs and parameter bytes are structural estimates; CPU process time and latency are measured on this host.",
            "No physical power meter was available; energy in joules is not measured or inferred.",
            "The local artifact is under a KaggleHub cache path; upstream provenance and license metadata were not available locally.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as destination:
        json.dump(result, destination, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet-path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--quota-per-class", type=int, default=1000)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    result = run_pilot(
        dataset_path=args.parquet_path,
        output_path=args.output,
        sample_seed=args.sample_seed,
        seeds=args.seeds,
        quota_per_class=args.quota_per_class,
        top_k=args.top_k,
        epochs=args.epochs,
    )
    print(f"Saved real-data classifier pilot to {args.output}")
    print(f"Seeds: {', '.join(str(seed) for seed in result['protocol']['seeds'])}")


if __name__ == "__main__":
    main()
