"""
NF-ToN-IoT-V2 Real NetFlow Intrusion Detection Dataset Loader.

Loads the real NF-ToN-IoT-V2 NetFlow v2 benchmark dataset with:
1. Memory-efficient streaming extraction from Parquet (no full 13.1M row RAM blowup).
2. Exact class preservation for all 10 classes, including rare classes:
   - ransomware (~0.025%)
   - mitm (~0.06%)
   - backdoor (~0.12%)
3. Canonicalization of placeholders (Infs, NaNs, missing values).
4. Deduplication before any federated splitting.
5. Removal of identity-leaking features (IPv4 addresses).
6. Guaranteed class 0 = Benign.
"""

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from fl_ids.data.preprocessor import LeakageFreePreprocessor

DEFAULT_DATASET_PATHS = [
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "nftoniotv2", "NF-ToN-IoT-V2.parquet"),
    os.path.expanduser(r"~/.cache/kagglehub/datasets/dhoogla/nftoniotv2/versions/2/NF-ToN-IoT-V2.parquet"),
]

IDENTITY_COLUMNS = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR"]
LABEL_COLUMNS = ["Label", "Attack"]

# Real dataset class distribution proportions (precomputed from 13.1M flows)
KNOWN_CLASS_PROPORTIONS = {
    "Benign": 0.2741,
    "scanning": 0.2285,
    "xss": 0.1865,
    "ddos": 0.1329,
    "password": 0.0756,
    "injection": 0.0503,
    "dos": 0.0498,
    "backdoor": 0.0012,
    "mitm": 0.0006,
    "ransomware": 0.0003,
}

SAMPLE_CACHE_VERSION = 2

_SOURCE_SHA256_CACHE_PID = os.getpid()
_SOURCE_SHA256_CACHE: Dict[str, Tuple[int, int, str]] = {}


def get_default_parquet_path() -> str:
    """Finds the first existing NF-ToN-IoT-V2.parquet path."""
    for p in DEFAULT_DATASET_PATHS:
        if os.path.exists(p):
            return p
    return DEFAULT_DATASET_PATHS[0]


def _compute_sha256_file(file_path: str, chunk_size: int) -> str:
    digest = hashlib.sha256()
    with open(file_path, "rb") as source_file:
        for chunk in iter(lambda: source_file.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_file(file_path: str, chunk_size: int = 1024 * 1024) -> str:
    """Return a stat-cached content hash, scoped to this process."""
    global _SOURCE_SHA256_CACHE_PID

    process_id = os.getpid()
    if process_id != _SOURCE_SHA256_CACHE_PID:
        # A forked child inherits memory but must not inherit a parent's hash memo.
        _SOURCE_SHA256_CACHE.clear()
        _SOURCE_SHA256_CACHE_PID = process_id

    resolved_path = str(Path(file_path).resolve())
    cache_stat = os.stat(resolved_path)
    signature = (cache_stat.st_size, cache_stat.st_mtime_ns)
    cached = _SOURCE_SHA256_CACHE.get(resolved_path)
    if cached is not None and cached[:2] == signature:
        return cached[2]

    # Avoid caching a digest if the file changed while it was being read.
    while True:
        digest = _compute_sha256_file(resolved_path, chunk_size)
        final_stat = os.stat(resolved_path)
        final_signature = (final_stat.st_size, final_stat.st_mtime_ns)
        if final_signature == signature:
            _SOURCE_SHA256_CACHE[resolved_path] = (*signature, digest)
            return digest
        signature = final_signature


def _get_sample_cache_dir() -> str:
    """Return the repository's existing cache directory for sampled datasets."""
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "nftoniotv2",
        "cache",
    )


def _inspect_schema_csv(schema_path: Path) -> Dict[str, Any]:
    """Reads NetFlow v2 Features.csv metadata without fabricating traffic rows."""
    if not schema_path.is_file():
        return {
            "exists": False,
            "path": str(schema_path),
            "line_count": 0,
            "feature_count": 0,
            "feature_names": [],
        }

    with schema_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        lines = fh.read().splitlines()

    feature_names: List[str] = []
    with schema_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames and "Feature" in reader.fieldnames:
            for row in reader:
                feat = (row.get("Feature") or "").strip()
                if feat:
                    feature_names.append(feat)

    return {
        "exists": True,
        "path": str(schema_path),
        "line_count": len(lines),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
    }


def _count_csv_traffic_rows(csv_path: Path) -> Tuple[bool, int, List[str]]:
    """Checks whether a CSV file contains NetFlow traffic columns and non-zero data rows."""
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, [])
        if not header:
            return False, 0, []
        header_set = {col.strip() for col in header}
        if header_set == {"Feature", "Description"}:
            return False, 0, list(header)
        has_flow_cols = bool(
            header_set & {"Label", "Attack", "IN_BYTES", "OUT_BYTES", "L4_SRC_PORT", "PROTOCOL"}
        )
        if not has_flow_cols:
            return False, 0, list(header)
        row_count = sum(1 for _ in reader)
    return row_count > 0, row_count, list(header)


def _stratified_reservoir_sample(
    parquet_file: pq.ParquetFile,
    columns: List[str],
    class_quotas: Dict[str, int],
    rng: np.random.RandomState,
    batch_size: int = 10000,
) -> pd.DataFrame:
    """Uniformly samples each class while streaming the Parquet file in batches."""
    reservoirs = {
        class_name: pd.DataFrame(columns=columns) for class_name in class_quotas
    }
    reservoir_keys = {
        class_name: np.empty(0, dtype=np.float64) for class_name in class_quotas
    }

    for batch in parquet_file.iter_batches(batch_size=batch_size, columns=columns):
        batch_df = batch.to_pandas()
        attack_names = batch_df["Attack"].astype(str)

        for class_name, quota in class_quotas.items():
            if quota <= 0:
                continue

            matched = batch_df.loc[attack_names == class_name]
            if matched.empty:
                continue

            candidate_df = pd.concat(
                [reservoirs[class_name], matched], ignore_index=True
            )
            candidate_keys = np.concatenate(
                [
                    reservoir_keys[class_name],
                    rng.random_sample(len(matched)),
                ]
            )
            if len(candidate_keys) > quota:
                selected = np.argpartition(candidate_keys, quota - 1)[:quota]
            else:
                selected = np.arange(len(candidate_keys))

            reservoirs[class_name] = (
                candidate_df.iloc[selected].reset_index(drop=True)
            )
            reservoir_keys[class_name] = candidate_keys[selected]

    insufficient = {
        class_name: (len(reservoirs[class_name]), quota)
        for class_name, quota in class_quotas.items()
        if len(reservoirs[class_name]) < quota
    }
    if insufficient:
        raise ValueError(
            "NF-ToN-IoT-V2 does not contain enough rows for the requested "
            f"class quotas (available, requested): {insufficient}"
        )

    return pd.concat(
        [reservoirs[class_name] for class_name in class_quotas],
        ignore_index=True,
    )


def inspect_nftoniotv2_availability(
    data_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Deterministically inspects nftoniotv2/ for real traffic data vs schema-only metadata.

    Never fabricates traffic rows: distinguishes between actual NetFlow v2 traffic
    files (Parquet or flow-level CSV with > 0 rows) and the 44-line schema-only
    NetFlow v2 Features.csv file.
    """
    repo_root = Path(__file__).resolve().parent.parent.parent
    target_dir = Path(data_dir) if data_dir is not None else (repo_root / "nftoniotv2")

    schema_path = target_dir / "NetFlow v2 Features.csv"
    schema_info = _inspect_schema_csv(schema_path)

    traffic_files: List[Dict[str, Any]] = []
    parquet_path: Optional[str] = None
    total_traffic_rows = 0

    if target_dir.is_dir():
        for entry in sorted(target_dir.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_file():
                continue
            suffix = entry.suffix.lower()
            if suffix == ".parquet":
                pf = pq.ParquetFile(str(entry))
                n_rows = int(pf.metadata.num_rows)
                if n_rows > 0:
                    traffic_files.append(
                        {"path": str(entry), "format": "parquet", "num_rows": n_rows}
                    )
                    total_traffic_rows += n_rows
                    if parquet_path is None:
                        parquet_path = str(entry)
            elif suffix == ".csv" and entry.name != "NetFlow v2 Features.csv":
                is_traffic, n_rows, columns = _count_csv_traffic_rows(entry)
                if is_traffic and n_rows > 0:
                    traffic_files.append(
                        {
                            "path": str(entry),
                            "format": "csv",
                            "num_rows": n_rows,
                            "num_columns": len(columns),
                        }
                    )
                    total_traffic_rows += n_rows

    cache_dir = target_dir / "cache"
    cache_files: List[str] = []
    if cache_dir.is_dir():
        cache_files = sorted(p.name for p in cache_dir.iterdir() if p.is_file())

    has_traffic_data = total_traffic_rows > 0
    schema_only = (not has_traffic_data) and bool(schema_info["exists"])

    if has_traffic_data:
        status = "traffic_available"
        provenance_note = (
            f"Found {len(traffic_files)} NF-ToN-IoT-V2 traffic file(s) with "
            f"{total_traffic_rows} total flow rows in {target_dir}."
        )
    elif schema_only:
        status = "schema_only"
        provenance_note = (
            f"{target_dir.name}/ contains only {schema_info['path']} "
            f"({schema_info['line_count']} lines, {schema_info['feature_count']} feature definitions, "
            "0 traffic rows); no NF-ToN-IoT-V2.parquet or traffic CSV present."
        )
    else:
        status = "missing"
        provenance_note = (
            f"No NF-ToN-IoT-V2 traffic files or NetFlow v2 Features.csv found in {target_dir}."
        )

    return {
        "data_dir": str(target_dir),
        "exists": target_dir.is_dir(),
        "status": status,
        "has_traffic_data": has_traffic_data,
        "schema_only": schema_only,
        "traffic_row_count": total_traffic_rows,
        "parquet_path": parquet_path,
        "traffic_files": traffic_files,
        "schema_file": schema_info,
        "cache_files": cache_files,
        "provenance_note": provenance_note,
    }


def load_nf_ton_iot_v2(
    parquet_path: Optional[str] = None,
    n_samples: Optional[int] = 5000,
    binary: bool = False,
    drop_identity_features: bool = True,
    rare_threshold_ratio: float = 0.02,
    min_rare_samples: int = 150,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, any]]:
    """
    Memory-efficient loader for real NF-ToN-IoT-V2 dataset.

    Args:
        parquet_path: Path to NF-ToN-IoT-V2.parquet.
        n_samples: Target number of samples to load (stratified). Default: 5000.
        binary: If True, binary classification (0=Benign, 1=Attack).
        drop_identity_features: If True, drops IP address columns if present.
        rare_threshold_ratio: Ratio below which attack classes are treated as rare minority.
        min_rare_samples: Guaranteed minimum sample quota for rare attack classes.
        random_state: Random seed for sampling.

    Returns:
        df_features: DataFrame of numerical flow features.
        labels: 1D numpy array of integer labels (0 = Benign).
        metadata: Dict with class mappings, counts, rare classes, and feature names.
    """
    if parquet_path is None:
        parquet_path = get_default_parquet_path()

    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"NF-ToN-IoT-V2 parquet file not found at: {parquet_path}")

    # Hash the source bytes before cache lookup. File metadata alone could allow a
    # replaced dataset to reuse samples generated from different content.
    source_sha256 = _sha256_file(parquet_path)
    cache_dir = _get_sample_cache_dir()
    os.makedirs(cache_dir, exist_ok=True)
    cache_config = {
        "version": SAMPLE_CACHE_VERSION,
        "n_samples": n_samples,
        "min_rare_samples": min_rare_samples,
        "random_state": random_state,
        "binary": binary,
        "drop_identity_features": drop_identity_features,
        "rare_threshold_ratio": rare_threshold_ratio,
    }
    config_json = json.dumps(cache_config, sort_keys=True, separators=(",", ":"))
    config_sha256 = hashlib.sha256(config_json.encode("utf-8")).hexdigest()
    cache_file = os.path.join(
        cache_dir,
        f"sample_{source_sha256}_{config_sha256}.parquet",
    )
    if os.path.exists(cache_file):
        cached_df = pd.read_parquet(cache_file)
        labels = cached_df["_label"].to_numpy(dtype=np.int64)
        if binary and len(np.unique(labels)) > 2:
            labels = (labels > 0).astype(np.int64)
        df_features = cached_df.drop(columns=["_label"])
        # Reconstruct metadata
        unique_labels = np.unique(labels)
        if binary:
            cached_class_names = {0: "Benign", 1: "Attack"}
            rare_classes = [1]
        else:
            ordered_classes = ["Benign"] + [a for a in sorted(list(KNOWN_CLASS_PROPORTIONS.keys())) if a != "Benign"]
            cached_class_names = {idx: cls_name for idx, cls_name in enumerate(ordered_classes)}
            KNOWN_RARE = {"backdoor", "mitm", "ransomware"}
            rare_classes = [int(c) for c in unique_labels if int(c) != 0 and (cached_class_names.get(int(c), "").lower() in KNOWN_RARE or float(np.mean(labels == c)) < rare_threshold_ratio)]
        class_counts = {
            cached_class_names[int(class_id)]: int(np.sum(labels == class_id))
            for class_id in unique_labels
        }
        return df_features, labels, {
            "dataset_name": "NF-ToN-IoT-V2",
            "n_samples": len(labels),
            "n_features": df_features.shape[1],
            "num_classes": len(unique_labels),
            "class_names": cached_class_names,
            "class_counts": class_counts,
            "rare_classes": rare_classes,
            "rare_class_names": [
                cached_class_names[class_id] for class_id in rare_classes
            ],
            "class_proportions": {c: float(np.mean(labels == c)) for c in unique_labels},
            "feature_names": list(df_features.columns),
        }

    pf = pq.ParquetFile(parquet_path)
    total_rows = pf.metadata.num_rows

    rng = np.random.RandomState(random_state)

    # Determine columns to load
    all_col_names = pf.schema.names
    cols_to_load = [c for c in all_col_names if c not in IDENTITY_COLUMNS] if drop_identity_features else all_col_names

    # If n_samples is specified and less than total_rows, stream and extract stratified samples
    if n_samples is not None and n_samples < total_rows:
        # Determine quota per class
        class_quotas = {}
        allocated = 0
        effective_min_rare = min(min_rare_samples, max(15, int(n_samples * 0.03)))
        for cls_name, frac in KNOWN_CLASS_PROPORTIONS.items():
            q = int(round(n_samples * frac))
            # Guarantee at least min_rare_samples for rare classes so FL clients and test evaluation have robust representation
            if frac < rare_threshold_ratio:
                q = max(effective_min_rare, q)
            class_quotas[cls_name] = q
            allocated += q

        # Adjust Benign quota to match target n_samples exactly
        diff = allocated - n_samples
        if diff > 0 and class_quotas["Benign"] > diff + 50:
            class_quotas["Benign"] -= diff
        elif diff < 0:
            class_quotas["Benign"] += abs(diff)

        df = _stratified_reservoir_sample(
            pf, cols_to_load, class_quotas, rng
        )
    else:
        # Full dataset load (warning: requires sufficient RAM)
        df = pf.read(columns=cols_to_load).to_pandas()

    # 1. Canonicalize placeholders
    df = LeakageFreePreprocessor.canonicalize_placeholders(df)

    # 2. Deduplicate before any splitting
    df = LeakageFreePreprocessor.deduplicate(df)

    # 3. Label encoding
    if binary:
        labels = df["Label"].to_numpy(dtype=np.int64)
        class_names = {0: "Benign", 1: "Attack"}
    else:
        # Multiclass: ensure Benign is index 0
        raw_attacks = df["Attack"].astype(str)
        unique_attacks = sorted(list(raw_attacks.unique()))
        ordered_classes = ["Benign"] + [a for a in unique_attacks if a != "Benign"]
        str_to_id = {cls_name: idx for idx, cls_name in enumerate(ordered_classes)}
        class_names = {idx: cls_name for cls_name, idx in str_to_id.items()}
        labels = raw_attacks.map(str_to_id).to_numpy(dtype=np.int64)

    # Feature matrix: drop label columns
    feat_cols = [c for c in df.columns if c not in LABEL_COLUMNS]
    df_features = df[feat_cols].astype(np.float32).copy()

    # Shuffle rows randomly using seed
    indices = np.arange(len(df_features))
    rng.shuffle(indices)
    if n_samples is not None and len(indices) > n_samples:
        indices = indices[:n_samples]
    df_features = df_features.iloc[indices].reset_index(drop=True)
    labels = labels[indices]

    # Calculate statistics & rare classes
    classes, counts = np.unique(labels, return_counts=True)
    total_samples = len(labels)
    class_counts = {class_names.get(int(c), str(c)): int(cnt) for c, cnt in zip(classes, counts)}

    KNOWN_RARE_NAMES = {"backdoor", "mitm", "ransomware"}
    rare_classes = [
        int(c) for c, cnt in zip(classes, counts)
        if int(c) != 0 and (
            class_names.get(int(c), str(c)).lower() in KNOWN_RARE_NAMES
            or (cnt / total_samples) < rare_threshold_ratio
        )
    ]
    rare_class_names = [class_names.get(c, str(c)) for c in rare_classes]

    metadata = {
        "dataset_name": "NF-ToN-IoT-V2",
        "n_samples": total_samples,
        "n_features": len(feat_cols),
        "feature_names": feat_cols,
        "num_classes": len(classes),
        "class_names": class_names,
        "class_counts": class_counts,
        "rare_classes": rare_classes,
        "rare_class_names": rare_class_names,
    }

    # Save to disk cache
    try:
        df_to_save = df_features.copy()
        df_to_save["_label"] = labels
        df_to_save.to_parquet(cache_file)
    except Exception:
        pass

    return df_features, labels, metadata
