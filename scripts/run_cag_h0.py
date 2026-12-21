"""Run the preregistered H0 attribution-separation pilot for CAG."""

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from fl_ids.attacks import AdditiveBackdoorAttack
from fl_ids.data.nftoniot import get_default_parquet_path, load_nf_ton_iot_v2
from fl_ids.data.partitioner import DirichletPartitioner
from fl_ids.data.preprocessor import LeakageFreePreprocessor
from fl_ids.defense.conformal_attribution import class_conditional_gini
from fl_ids.federation import FederatedClient
from fl_ids.federation.registry import create_model


ATTACK_CONFIGS = (
    {"name": "magnitude_2_features_3", "magnitude": 2.0, "features": [0, 1, 2]},
    {"name": "magnitude_5_feature_1", "magnitude": 5.0, "features": [0]},
    {"name": "magnitude_5_features_3", "magnitude": 5.0, "features": [0, 1, 2]},
    {"name": "magnitude_5_features_5", "magnitude": 5.0, "features": [0, 1, 2, 3, 4]},
)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _score_model(
    weights: Dict[str, np.ndarray],
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    input_dim: int,
    num_classes: int,
) -> float:
    model = create_model(
        model_type="mlp",
        input_dim=input_dim,
        num_classes=num_classes,
    )
    model.set_weights_dict(weights)
    scores = class_conditional_gini(
        model, X_cal, y_cal, num_classes=num_classes, device="cpu"
    )
    return float(max(scores.values()))


def _run_seed(seed: int, args: argparse.Namespace) -> List[Dict[str, Any]]:
    _seed_everything(seed)
    df, labels, metadata = load_nf_ton_iot_v2(
        n_samples=args.n_samples,
        min_rare_samples=args.min_rare_samples,
        random_state=args.data_seed,
    )
    X = df.to_numpy(dtype=np.float32)
    X_clients, y_clients, X_root, y_root = (
        LeakageFreePreprocessor.extract_disjoint_root_set(
            X,
            labels,
            root_size=args.root_size,
            random_state=seed,
        )
    )
    X_fit, X_cal, y_fit, y_cal = train_test_split(
        X_root,
        y_root,
        test_size=0.5,
        random_state=seed,
        stratify=y_root,
    )
    del X_fit, y_fit

    preprocessor = LeakageFreePreprocessor(random_state=seed)
    X_clients = preprocessor.fit_transform(X_clients)
    X_cal = preprocessor.transform(X_cal)

    num_classes = metadata["num_classes"]
    input_dim = X_clients.shape[1]
    partitioner = DirichletPartitioner(
        num_clients=args.num_clients,
        alpha=args.dirichlet_alpha,
        random_state=seed,
    )
    client_splits, partition_meta = partitioner.partition(
        y_clients, atypical_class_ids=metadata["rare_classes"]
    )

    _seed_everything(seed)
    global_model = create_model(
        model_type="mlp",
        input_dim=input_dim,
        num_classes=num_classes,
    )
    global_weights = global_model.get_weights_dict()

    records: List[Dict[str, Any]] = []
    honest_weights: Dict[int, Dict[str, np.ndarray]] = {}
    for client_id, indices in client_splits.items():
        if len(indices) == 0:
            continue
        _seed_everything(seed * 100 + client_id)
        client = FederatedClient(
            client_id=client_id,
            X_train=X_clients[indices],
            y_train=y_clients[indices],
            batch_size=args.batch_size,
            local_epochs=args.local_epochs,
            learning_rate=args.learning_rate,
            num_classes=num_classes,
        )
        weights, _ = client.train(global_weights, round_idx=0)
        honest_weights[client_id] = weights
        records.append(
            {
                "seed": seed,
                "scenario": "honest",
                "client_id": int(client_id),
                "is_malicious": False,
                "is_honest_atypical": client_id
                in partition_meta["atypical_clients"],
                "score": _score_model(
                    weights, X_cal, y_cal, input_dim, num_classes
                ),
            }
        )

    if not honest_weights:
        raise RuntimeError(f"No non-empty client partitions for seed {seed}")

    attack_client_id = min(honest_weights)
    for config_index, config in enumerate(ATTACK_CONFIGS):
        _seed_everything(seed * 1000 + config_index)
        attack = AdditiveBackdoorAttack(
            trigger_features=config["features"],
            trigger_magnitude=config["magnitude"],
            target_class=0,
            poison_rate=args.poison_rate,
            boost_factor=1.0,
        )
        client = FederatedClient(
            client_id=attack_client_id,
            X_train=X_clients[client_splits[attack_client_id]],
            y_train=y_clients[client_splits[attack_client_id]],
            batch_size=args.batch_size,
            local_epochs=args.local_epochs,
            learning_rate=args.learning_rate,
            attack=attack,
            num_classes=num_classes,
        )
        weights, _ = client.train(global_weights, round_idx=0)
        records.append(
            {
                "seed": seed,
                "scenario": config["name"],
                "client_id": int(attack_client_id),
                "is_malicious": True,
                "is_honest_atypical": False,
                "score": _score_model(
                    weights, X_cal, y_cal, input_dim, num_classes
                ),
            }
        )
    return records


def _summarize(records: List[Dict[str, Any]], seeds: List[int]) -> Dict[str, Any]:
    summaries: Dict[str, Any] = {}
    gate_passes = True
    for config in ATTACK_CONFIGS:
        scenario = config["name"]
        rows = [row for row in records if row["scenario"] in ("honest", scenario)]
        y_true = [int(row["is_malicious"]) for row in rows]
        scores = [float(row["score"]) for row in rows]
        pooled_auc = float(roc_auc_score(y_true, scores))

        seed_aucs = []
        atypical_labels: List[int] = []
        atypical_scores: List[float] = []
        for seed in seeds:
            seed_rows = [row for row in rows if row["seed"] == seed]
            seed_labels = [int(row["is_malicious"]) for row in seed_rows]
            seed_scores = [float(row["score"]) for row in seed_rows]
            seed_aucs.append(float(roc_auc_score(seed_labels, seed_scores)))

        for row in rows:
            if row["is_malicious"] or row["is_honest_atypical"]:
                atypical_labels.append(int(row["is_malicious"]))
                atypical_scores.append(float(row["score"]))
        atypical_auc = (
            float(roc_auc_score(atypical_labels, atypical_scores))
            if len(set(atypical_labels)) == 2
            else None
        )

        seed_array = np.asarray(seed_aucs, dtype=np.float64)
        ci_radius = (
            1.96 * float(seed_array.std(ddof=1)) / np.sqrt(len(seed_array))
            if len(seed_array) > 1
            else None
        )
        summaries[scenario] = {
            "magnitude": float(config["magnitude"]),
            "trigger_features": list(config["features"]),
            "pooled_auroc_all_honest": pooled_auc,
            "mean_seed_auroc": float(seed_array.mean()),
            "approx_95pct_ci": (
                [
                    float(seed_array.mean() - ci_radius),
                    float(seed_array.mean() + ci_radius),
                ]
                if ci_radius is not None
                else None
            ),
            "pooled_auroc_vs_honest_atypical": atypical_auc,
            "n_seed_aucs": len(seed_aucs),
            "h0_pass": pooled_auc >= 0.85,
        }
        gate_passes = gate_passes and pooled_auc >= 0.85

    return {
        "gate": "H0 attribution separation",
        "criterion": "pooled AUROC >= 0.85 for every tested trigger configuration",
        "passed": bool(gate_passes),
        "by_attack_configuration": summaries,
        "n_records": len(records),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(101, 111)))
    parser.add_argument("--data-seed", type=int, default=42)
    parser.add_argument("--n-samples", type=int, default=4000)
    parser.add_argument("--min-rare-samples", type=int, default=100)
    parser.add_argument("--root-size", type=int, default=400)
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--poison-rate", type=float, default=0.5)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "results" / "cag_h0" / "h0_results.json",
    )
    args = parser.parse_args()

    started = time.perf_counter()
    _, _, dataset_metadata = load_nf_ton_iot_v2(
        n_samples=args.n_samples,
        min_rare_samples=args.min_rare_samples,
        random_state=args.data_seed,
    )
    records: List[Dict[str, Any]] = []
    for seed in args.seeds:
        records.extend(_run_seed(seed, args))
        print(f"Completed H0 simulation seed {seed}")

    summary = _summarize(records, args.seeds)
    output = {
        "study": "Conformal Attribution Gate (CAG) H0 pilot",
        "dataset": "NF-ToN-IoT-V2",
        "dataset_path": get_default_parquet_path(),
        "sampling": "class-stratified uniform reservoir sampling",
        "dataset_metadata": {
            "n_samples": dataset_metadata["n_samples"],
            "n_features": dataset_metadata["n_features"],
            "class_counts": dataset_metadata["class_counts"],
            "class_names": dataset_metadata["class_names"],
            "rare_class_names": dataset_metadata["rare_class_names"],
        },
        "data_seed": args.data_seed,
        "seeds": args.seeds,
        "settings": {
            "n_samples": args.n_samples,
            "root_size": args.root_size,
            "num_clients": args.num_clients,
            "dirichlet_alpha": args.dirichlet_alpha,
            "batch_size": args.batch_size,
            "local_epochs": args.local_epochs,
            "learning_rate": args.learning_rate,
            "poison_rate": args.poison_rate,
            "attribution_score": "maximum class-conditional Gini",
            "calibration_split": "D_fit and D_cal are disjoint; H0 uses D_cal only",
        },
        "summary": summary,
        "records": records,
        "elapsed_seconds": time.perf_counter() - started,
        "limitations": [
            "This is an H0 statistic-separation pilot, not a defense benchmark.",
            "No conformal null simulator or aggregator is evaluated here.",
            "A high AUROC does not establish a false-rejection guarantee or superiority to any baseline.",
            "The confidence interval is a normal approximation over simulation-seed AUCs.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
