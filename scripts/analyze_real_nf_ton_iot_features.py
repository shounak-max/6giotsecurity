"""Reproducibly audit real NF-ToN-IoT-V2 labels and train-only feature signals."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from fl_ids.attack_feature_selector import AttackFeatureSelector


DEFAULT_DATASET_PATH = (
    Path.home()
    / ".cache"
    / "kagglehub"
    / "datasets"
    / "dhoogla"
    / "nftoniotv2"
    / "versions"
    / "2"
    / "NF-ToN-IoT-V2.parquet"
)
DEFAULT_OUTPUT_PATH = (
    REPO_ROOT
    / "results"
    / "real_feature_analysis"
    / "nftoniotv2_feature_audit.json"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reservoir_sample(
    path: Path,
    quota_per_class: int,
    seed: int,
) -> Tuple[
    pd.DataFrame,
    Dict[str, int],
    Dict[str, int],
    Dict[Tuple[str, int], int],
    Dict[str, int],
]:
    parquet = pq.ParquetFile(str(path))
    schema_columns = list(parquet.schema.names)
    required = {"Attack", "Label"}
    if not required.issubset(schema_columns):
        raise ValueError(f"Dataset is missing required columns: {sorted(required - set(schema_columns))}")

    identity_columns = {"IPV4_SRC_ADDR", "IPV4_DST_ADDR"}
    feature_columns = [
        column
        for column in schema_columns
        if column not in required and column not in identity_columns
    ]
    if not feature_columns:
        raise ValueError("Dataset contains no usable flow features")

    rng = np.random.RandomState(seed)
    reservoirs: Dict[str, pd.DataFrame] = {}
    priorities: Dict[str, np.ndarray] = {}
    class_counts: Counter = Counter()
    label_counts: Counter = Counter()
    joint_counts: Counter = Counter()
    null_counts: Counter = Counter()
    selected_columns = feature_columns + ["Attack", "Label"]

    for batch in parquet.iter_batches(
        batch_size=100_000,
        columns=selected_columns,
    ):
        for column_index, column in enumerate(selected_columns):
            null_counts[column] += int(batch.column(column_index).null_count)

        frame = batch.to_pandas()
        class_counts.update(frame["Attack"].value_counts().to_dict())
        label_counts.update(frame["Label"].value_counts().to_dict())
        joint_counts.update(
            {
                (str(attack), int(label)): int(count)
                for (attack, label), count in frame.groupby(
                    ["Attack", "Label"], dropna=False
                ).size().items()
            }
        )

        attack_names = frame["Attack"].astype(str)
        for class_name in attack_names.unique():
            if class_name not in reservoirs:
                reservoirs[class_name] = pd.DataFrame(
                    columns=selected_columns
                )
                priorities[class_name] = np.empty(0, dtype=np.float64)

            matched = frame.loc[attack_names == class_name]
            candidate = pd.concat(
                [reservoirs[class_name], matched],
                ignore_index=True,
            )
            candidate_priorities = np.concatenate(
                [
                    priorities[class_name],
                    rng.random_sample(len(matched)),
                ]
            )
            if len(candidate_priorities) > quota_per_class:
                selected = np.argpartition(
                    candidate_priorities,
                    quota_per_class - 1,
                )[:quota_per_class]
            else:
                selected = np.arange(len(candidate_priorities))
            reservoirs[class_name] = candidate.iloc[selected].reset_index(drop=True)
            priorities[class_name] = candidate_priorities[selected]

    if "Benign" not in class_counts:
        raise ValueError("Dataset contains no Benign records")
    if null_counts["Attack"] or null_counts["Label"]:
        raise ValueError("Dataset contains null Attack or Label values")
    insufficient = {
        name: {
            "available": int(class_counts[name]),
            "requested": quota_per_class,
        }
        for name in class_counts
        if len(reservoirs[name]) < quota_per_class
    }
    if insufficient:
        raise ValueError(f"Insufficient source rows for stratified sampling: {insufficient}")

    ordered_classes = ["Benign"] + sorted(
        name for name in class_counts if name != "Benign"
    )
    sample = pd.concat(
        [reservoirs[name] for name in ordered_classes],
        ignore_index=True,
    )
    return (
        sample,
        dict(class_counts),
        dict(label_counts),
        dict(joint_counts),
        dict(null_counts),
    )


def _stratified_train_root_test_indices(
    labels: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    train_indices: List[int] = []
    root_indices: List[int] = []
    test_indices: List[int] = []
    for class_id in np.unique(labels):
        indices = np.flatnonzero(labels == class_id)
        rng.shuffle(indices)
        n_train = int(len(indices) * 0.7)
        n_root = int(len(indices) * 0.1)
        train_indices.extend(indices[:n_train].tolist())
        root_indices.extend(indices[n_train : n_train + n_root].tolist())
        test_indices.extend(indices[n_train + n_root :].tolist())
    return (
        np.asarray(train_indices, dtype=np.int64),
        np.asarray(root_indices, dtype=np.int64),
        np.asarray(test_indices, dtype=np.int64),
    )


def _feature_descriptions() -> Dict[str, str]:
    schema_path = REPO_ROOT / "nftoniotv2" / "NetFlow v2 Features.csv"
    if not schema_path.is_file():
        return {}
    with schema_path.open("r", encoding="utf-8-sig", newline="") as source:
        return {
            row["Feature"]: row["Description"]
            for row in csv.DictReader(source)
            if row.get("Feature") and row.get("Description")
        }


def run_audit(
    dataset_path: Path,
    output_path: Path,
    quota_per_class: int = 1000,
    top_k: int = 20,
    seed: int = 42,
) -> Dict[str, object]:
    if not dataset_path.is_file():
        raise FileNotFoundError(f"NF-ToN-IoT-V2 Parquet file not found: {dataset_path}")
    if quota_per_class < 2:
        raise ValueError("quota_per_class must be at least 2")

    parquet = pq.ParquetFile(str(dataset_path))
    rows_in_source = int(parquet.metadata.num_rows)
    (
        sample,
        class_counts,
        binary_label_counts,
        joint_counts,
        null_counts,
    ) = _reservoir_sample(dataset_path, quota_per_class, seed)

    columns = list(parquet.schema.names)
    feature_columns = [
        column
        for column in columns
        if column not in {"Attack", "Label", "IPV4_SRC_ADDR", "IPV4_DST_ADDR"}
    ]
    sample_size_before_dedup = len(sample)
    sample = sample.drop_duplicates(
        subset=feature_columns + ["Attack", "Label"]
    ).reset_index(drop=True)
    duplicate_rows_removed = sample_size_before_dedup - len(sample)

    ordered_classes = ["Benign"] + sorted(
        name for name in class_counts if name != "Benign"
    )
    class_to_id = {name: index for index, name in enumerate(ordered_classes)}
    labels = sample["Attack"].map(class_to_id).to_numpy(dtype=np.int64)
    recorded_labels = sample["Label"].to_numpy(dtype=np.int64)
    expected_labels = (sample["Attack"].to_numpy() != "Benign").astype(np.int64)
    sample_label_mismatches = int(np.count_nonzero(recorded_labels != expected_labels))
    if sample_label_mismatches:
        raise ValueError(
            f"Sample has {sample_label_mismatches} mismatches between Attack and Label"
        )

    train_indices, root_indices, test_indices = _stratified_train_root_test_indices(
        labels,
        seed,
    )
    features = sample[feature_columns].to_numpy(dtype=np.float64)
    train_features = features[train_indices].copy()
    train_labels = labels[train_indices]
    non_finite_values = int(np.count_nonzero(~np.isfinite(train_features)))
    if non_finite_values:
        train_features[~np.isfinite(train_features)] = np.nan
        medians = np.nanmedian(train_features, axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
        rows, columns_with_missing = np.where(~np.isfinite(train_features))
        train_features[rows, columns_with_missing] = medians[columns_with_missing]

    total_rows_counted = sum(class_counts.values())
    class_priors = {
        class_to_id[name]: class_counts[name] / total_rows_counted
        for name in ordered_classes
    }
    selector = AttackFeatureSelector(top_k=top_k).fit(
        train_features,
        train_labels,
        class_priors=class_priors,
    )

    descriptions = _feature_descriptions()
    ranking = selector.ranking_
    feature_records = []
    for rank, feature_index in enumerate(ranking, start=1):
        class_index = int(np.argmax(selector.class_scores_[:, feature_index]))
        feature_records.append(
            {
                "rank_macro_js": rank,
                "feature": feature_columns[int(feature_index)],
                "description": descriptions.get(feature_columns[int(feature_index)]),
                "macro_class_js_bits": float(selector.scores_[feature_index]),
                "most_separable_class": ordered_classes[class_index],
                "class_js_bits": float(
                    selector.class_scores_[class_index, feature_index]
                ),
            }
        )

    per_class_top_features = {}
    for class_index, class_name in enumerate(ordered_classes):
        class_ranking = np.argsort(
            -selector.class_scores_[class_index],
            kind="stable",
        )
        per_class_top_features[class_name] = [
            {
                "feature": feature_columns[int(feature_index)],
                "description": descriptions.get(feature_columns[int(feature_index)]),
                "class_vs_rest_js_bits": float(
                    selector.class_scores_[class_index, feature_index]
                ),
            }
            for feature_index in class_ranking[:5]
        ]

    feature_columns_with_address = {
        "IPV4_SRC_ADDR",
        "IPV4_DST_ADDR",
    }.intersection(columns)
    class_label_mismatches = sum(
        count
        for (attack, label), count in joint_counts.items()
        if label != (0 if attack == "Benign" else 1)
    )
    result: Dict[str, object] = {
        "study": "Real NF-ToN-IoT-V2 attack-feature audit",
        "data": {
            "path": str(dataset_path),
            "sha256": _sha256(dataset_path),
            "source_rows": rows_in_source,
            "source_class_counts": {
                name: int(class_counts[name]) for name in ordered_classes
            },
            "source_class_priors": {
                name: float(class_priors[class_to_id[name]])
                for name in ordered_classes
            },
            "binary_label_counts": {
                str(int(label)): int(count)
                for label, count in sorted(binary_label_counts.items())
            },
            "attack_label_mismatches": int(class_label_mismatches),
            "feature_count": len(feature_columns),
            "feature_columns": feature_columns,
            "identity_columns_in_parquet": sorted(feature_columns_with_address),
            "null_counts": {
                column: int(count)
                for column, count in null_counts.items()
            },
        },
        "sampling": {
            "method": "uniform per-class reservoir sample from real Parquet rows",
            "seed": seed,
            "quota_per_class": quota_per_class,
            "sample_rows_before_dedup": sample_size_before_dedup,
            "sample_rows_after_dedup": len(sample),
            "duplicate_rows_removed_before_split": duplicate_rows_removed,
            "sample_label_mismatches": sample_label_mismatches,
            "train_rows": len(train_indices),
            "clean_server_root_rows": len(root_indices),
            "test_rows": len(test_indices),
            "train_non_finite_feature_values_imputed": non_finite_values,
            "imputation": "training-column median; computed only when needed",
            "split": "stratified random row split; train 70%, root 10%, test 20%",
        },
        "feature_ranking": {
            "method": (
                "Macro class-vs-rest Jensen-Shannon divergence over 16 train-quantile bins; "
                "the class-vs-rest feature distributions use exact source class priors. "
                "Selection greedily skips features with absolute train-split correlation >= 0.995."
            ),
            "fit_split": "train only",
            "requested_top_k": top_k,
            "selected_top_k": len(selector.selected_indices_),
            "selected_feature_names": [
                feature_columns[int(index)] for index in selector.selected_indices_
            ],
            "all_features_ranked": feature_records,
            "per_attack_top_features": per_class_top_features,
        },
        "limitations": [
            "Feature scores measure association, not causation.",
            "The local artifact is under a KaggleHub cache path; upstream provenance and license metadata were not available locally.",
            "The Parquet schema contains no timestamp or IP address fields; temporal or host-held-out generalization cannot be tested from these columns.",
            "Class-stratified sampling changes the sampled class proportions; source class priors are retained for feature scoring.",
            "This audit is not a defense benchmark and does not establish improved IDS utility, Byzantine robustness, latency, or energy.",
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
    parser.add_argument("--quota-per-class", type=int, default=1000)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = run_audit(
        dataset_path=args.parquet_path,
        output_path=args.output,
        quota_per_class=args.quota_per_class,
        top_k=args.top_k,
        seed=args.seed,
    )
    print(json.dumps(
        {
            "output": str(args.output),
            "rows": result["data"]["source_rows"],
            "classes": len(result["data"]["source_class_counts"]),
            "features": result["data"]["feature_count"],
            "top_features": result["feature_ranking"]["selected_feature_names"],
            "duplicates_removed": result["sampling"]["duplicate_rows_removed_before_split"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
