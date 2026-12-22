"""Run new reviewer-oriented evidence experiments on real NF-ToN-IoT-V2 traffic."""

import argparse
import gc
import json
import os
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fl_ids.attacks import AdditiveBackdoorAttack
from fl_ids.data.nftoniot import get_default_parquet_path, load_nf_ton_iot_v2
from fl_ids.data.preprocessor import LeakageFreePreprocessor
from fl_ids.defense import CoordinateMedian, FedAvg, FLTrust, MultiKrum, TrimmedMean
from fl_ids.federation import FederatedClient, FederatedServer, FederatedSimulator
from fl_ids.utils.metrics import compute_concentrated_class_recall
from fl_ids.utils.provenance import build_provenance


DEFAULT_SEEDS = list(range(3001, 3021))
NUM_CLIENTS = 10
CONCENTRATED_CLASS_ID = 1


class ForcedInclusionMultiKrum(MultiKrum):
    """Multi-Krum with explicit forced inclusion of designated holder clients."""

    def __init__(self, num_malicious: int, holders: Sequence[int]) -> None:
        super().__init__(num_malicious=num_malicious)
        self.holders = sorted(set(int(cid) for cid in holders))

    def aggregate(
        self,
        client_updates,
        global_weights,
        client_sample_counts=None,
        server_root_grad=None,
        server_root_data=None,
    ):
        _, metadata = super().aggregate(
            client_updates,
            global_weights,
            client_sample_counts=client_sample_counts,
            server_root_grad=server_root_grad,
            server_root_data=server_root_data,
        )
        kept = len(metadata["accepted_clients"])
        holder_ids = [cid for cid in self.holders if cid in client_updates]
        accepted = set(holder_ids[:kept])

        if len(accepted) < kept:
            natural_ids = sorted(
                set(metadata["accepted_clients"]),
                key=lambda cid: (
                    cid not in set(holder_ids),
                    metadata["krum_scores"].get(cid, float("inf")),
                ),
            )
            for cid in natural_ids:
                if len(accepted) >= kept:
                    break
                accepted.add(cid)

        if len(accepted) < kept:
            scores = metadata.get("krum_scores", {})
            remaining = sorted(
                set(client_updates) - accepted,
                key=lambda cid: (scores.get(cid, float("inf")), cid),
            )
            for cid in remaining:
                if len(accepted) >= kept:
                    break
                accepted.add(cid)

        accepted = sorted(accepted)
        rejected = sorted(set(client_updates) - set(accepted))
        if client_sample_counts is not None:
            total = sum(int(client_sample_counts[cid]) for cid in accepted)
            weights = {
                cid: float(client_sample_counts[cid]) / max(1, total)
                for cid in accepted
            }
        else:
            weights = {cid: 1.0 / len(accepted) for cid in accepted}
        aggregated = {}
        for key, global_value in global_weights.items():
            if np.issubdtype(global_value.dtype, np.floating):
                result = np.zeros_like(global_value, dtype=np.float32)
                for cid in accepted:
                    result += weights[cid] * client_updates[cid][key]
                aggregated[key] = result.astype(np.float32)
            else:
                aggregated[key] = global_value.copy()
        metadata["accepted_clients"] = accepted
        metadata["rejected_clients"] = rejected
        metadata["forced_inclusion_holders"] = list(self.holders)
        metadata["trust_scores"] = {
            cid: (1.0 if cid in accepted else 0.0)
            for cid in client_updates
        }
        return aggregated, metadata


def _sample_and_split(
    sample_size: int,
    seed: int,
    root_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict]:
    frame, labels, metadata = load_nf_ton_iot_v2(
        n_samples=sample_size,
        min_rare_samples=80,
        random_state=seed,
    )
    X = frame.to_numpy(dtype=np.float32)
    X_clients, y_clients, X_root, y_root = (
        LeakageFreePreprocessor.extract_disjoint_root_set(
            X,
            labels,
            root_size=root_size,
            random_state=seed,
        )
    )
    rng = np.random.RandomState(seed)
    indices = np.arange(len(X_clients))
    rng.shuffle(indices)
    test_size = int(round(len(indices) * 0.25))
    test_idx = indices[:test_size]
    train_idx = indices[test_size:]
    preprocessor = LeakageFreePreprocessor(random_state=seed)
    X_train = preprocessor.fit_transform(X_clients[train_idx])
    X_test = preprocessor.transform(X_clients[test_idx])
    X_root = preprocessor.transform(X_root)
    return X_train, y_clients[train_idx], X_test, y_clients[test_idx], {
        "root_X": X_root,
        "root_y": y_root,
        "metadata": metadata,
    }


def _partition_concentrated(
    X_train: np.ndarray,
    y_train: np.ndarray,
    k: int,
    seed: int,
    dirichlet_background: bool = False,
    concentrate_all_rare: bool = False,
    rare_class_ids: Optional[Sequence[int]] = None,
    concentrated_class_id: int = CONCENTRATED_CLASS_ID,
    fixed_holder_mass: bool = False,
) -> Tuple[Dict[int, Tuple[np.ndarray, np.ndarray]], List[int], Dict]:
    if k < 1 or k > NUM_CLIENTS:
        raise ValueError("k must be between 1 and 10")
    if fixed_holder_mass and k >= NUM_CLIENTS:
        raise ValueError("fixed-holder-mass requires at least one typical client")
    rng = np.random.RandomState(seed)
    holders = list(range(k))
    typical_ids = [cid for cid in range(NUM_CLIENTS) if cid not in holders]
    client_indices = {cid: [] for cid in range(NUM_CLIENTS)}
    classes = np.unique(y_train)
    concentrated = (
        set(int(cid) for cid in (rare_class_ids or (concentrated_class_id,)))
        if concentrate_all_rare
        else {int(concentrated_class_id)}
    )
    if concentrate_all_rare:
        concentrated = set(int(cid) for cid in concentrated)

    def distribute(indices: np.ndarray, client_ids: Sequence[int]) -> None:
        if not len(indices):
            return
        if not client_ids:
            raise ValueError("cannot distribute background samples to an empty group")
        if dirichlet_background:
            proportions = rng.dirichlet(np.repeat(0.3, len(client_ids)))
        else:
            proportions = np.ones(len(client_ids), dtype=np.float64) / len(client_ids)
        expected = proportions * len(indices)
        counts = np.floor(expected).astype(int)
        remainder = len(indices) - int(counts.sum())
        if remainder:
            order = np.argsort(-(expected - counts))
            counts[order[:remainder]] += 1
        split = np.split(indices, np.cumsum(counts)[:-1])
        for cid, client_part in zip(client_ids, split):
            client_indices[cid].extend(client_part.tolist())

    for cls in classes:
        idx = np.where(y_train == cls)[0]
        rng.shuffle(idx)
        cls_id = int(cls)
        should_concentrate = (
            cls_id in concentrated
            if concentrate_all_rare
            else cls_id == concentrated_class_id
        )
        if should_concentrate:
            parts = np.array_split(idx, k)
            for holder_idx, holder in enumerate(holders):
                client_indices[holder].extend(parts[holder_idx].tolist())
        elif fixed_holder_mass:
            # Keep the holder group's share of ordinary background data at the
            # one-client baseline (1/N), regardless of the number of holders.
            background_holder_count = int(np.floor(len(idx) / NUM_CLIENTS + 0.5))
            distribute(idx[:background_holder_count], holders)
            distribute(idx[background_holder_count:], typical_ids)
        else:
            if dirichlet_background:
                proportions = rng.dirichlet(np.repeat(0.3, NUM_CLIENTS))
            else:
                proportions = np.ones(NUM_CLIENTS, dtype=np.float64) / NUM_CLIENTS
            counts = (proportions * len(idx)).astype(int)
            diff = len(idx) - int(counts.sum())
            for _ in range(abs(diff)):
                if diff > 0:
                    counts[rng.choice(NUM_CLIENTS)] += 1
                else:
                    counts[rng.choice(np.flatnonzero(counts > 1))] -= 1
            split = np.split(idx, np.cumsum(counts)[:-1])
            for cid in range(NUM_CLIENTS):
                client_indices[cid].extend(split[cid].tolist())

    datasets = {}
    for cid in range(NUM_CLIENTS):
        indices = np.asarray(client_indices[cid], dtype=np.int64)
        rng.shuffle(indices)
        datasets[cid] = (X_train[indices], y_train[indices])

    # Verify that each concentrated class appears only in the designated holder
    # client datasets. This is a partition invariant, not a fitted claim.
    concentration_support = {}
    for cls_id in sorted(concentrated):
        present = [
            cid
            for cid in range(NUM_CLIENTS)
            if np.any(datasets[cid][1] == cls_id)
        ]
        concentration_support[cls_id] = present
        if present != holders:
            raise RuntimeError(
                f"partition invariant failed for class {cls_id}: holders={present}, expected={holders}"
            )

    metadata = {
        "holders": holders,
        "concentrated_classes": sorted(concentrated),
        "holder_support": concentration_support,
        "client_sample_counts": {
            cid: int(len(datasets[cid][1])) for cid in range(NUM_CLIENTS)
        },
        "fixed_holder_mass": bool(fixed_holder_mass),
        "holder_sample_count": int(sum(len(datasets[cid][1]) for cid in holders)),
        "holder_sample_fraction": float(
            sum(len(datasets[cid][1]) for cid in holders) / max(1, len(y_train))
        ),
    }
    background_mask = ~np.isin(y_train, list(concentrated))
    metadata["holder_background_sample_count"] = int(
        sum(np.sum(~np.isin(datasets[cid][1], list(concentrated))) for cid in holders)
    )
    metadata["background_sample_count"] = int(np.sum(background_mask))
    metadata["holder_background_fraction"] = float(
        metadata["holder_background_sample_count"]
        / max(1, metadata["background_sample_count"])
    )
    return datasets, holders, metadata


def _build_clients(
    datasets: Dict[int, Tuple[np.ndarray, np.ndarray]],
    attack: Optional[AdditiveBackdoorAttack] = None,
    malicious_ids: Optional[Sequence[int]] = None,
) -> List[FederatedClient]:
    malicious_ids = set(int(cid) for cid in (malicious_ids or []))
    clients = []
    for cid in range(NUM_CLIENTS):
        X, y = datasets[cid]
        clients.append(
            FederatedClient(
                client_id=cid,
                X_train=X,
                y_train=y,
                batch_size=64,
                local_epochs=1,
                learning_rate=0.005,
                attack=attack if cid in malicious_ids else None,
            )
        )
    return clients


def _run_trial(
    arm: str,
    seed: int,
    k: int,
    f: int,
    sample_size: int,
    rounds: int,
    placebo: bool = False,
    dirichlet_background: bool = False,
    concentrate_all_rare: bool = False,
    poison: bool = False,
    concentrated_class_id: int = CONCENTRATED_CLASS_ID,
    fixed_holder_mass: bool = False,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    X_train, y_train, X_test, y_test, split = _sample_and_split(
        sample_size=sample_size,
        seed=seed,
        root_size=120,
    )
    metadata = split["metadata"]
    rare_class_ids = [int(cid) for cid in metadata["rare_classes"]]
    if concentrated_class_id not in rare_class_ids:
        raise ValueError(
            f"class {concentrated_class_id} is not in this sample's rare classes: "
            f"{rare_class_ids}"
        )
    if concentrate_all_rare:
        concentrated = rare_class_ids
    else:
        concentrated = [concentrated_class_id]

    if concentrate_all_rare:
        datasets, holders, partition = _partition_concentrated(
            X_train,
            y_train,
            k=k,
            seed=seed,
            dirichlet_background=dirichlet_background,
            concentrate_all_rare=True,
            rare_class_ids=rare_class_ids,
            concentrated_class_id=concentrated_class_id,
            fixed_holder_mass=fixed_holder_mass,
        )
    else:
        datasets, holders, partition = _partition_concentrated(
            X_train,
            y_train,
            k=k,
            seed=seed,
            dirichlet_background=dirichlet_background,
            concentrate_all_rare=False,
            concentrated_class_id=concentrated_class_id,
            fixed_holder_mass=fixed_holder_mass,
        )

    malicious_ids = [0, 1] if poison else []
    attack = None
    X_triggered = None
    if poison:
        attack = AdditiveBackdoorAttack(
            trigger_features=[0, 1, 2],
            trigger_magnitude=4.0,
            target_class=0,
            poison_rate=0.5,
            boost_factor=2.0,
        )
        X_triggered = attack.apply_trigger(X_test)

    if arm == "fedavg":
        aggregator = FedAvg()
    elif arm == "multikrum":
        aggregator = MultiKrum(num_malicious=f)
    elif arm == "forced_multikrum":
        aggregator = ForcedInclusionMultiKrum(num_malicious=f, holders=holders)
    elif arm == "trimmed_mean":
        aggregator = TrimmedMean(trim_fraction=0.2)
    elif arm == "coordinate_median":
        aggregator = CoordinateMedian()
    elif arm == "fltrust":
        aggregator = FLTrust()
    elif arm == "holder_dropped_fedavg":
        aggregator = FedAvg()
    else:
        raise ValueError(f"unknown arm: {arm}")

    clients = _build_clients(
        datasets,
        attack=attack,
        malicious_ids=malicious_ids,
    )
    server = FederatedServer(
        input_dim=X_train.shape[1],
        num_classes=int(metadata["num_classes"]),
        aggregator=aggregator,
        X_root=split["root_X"],
        y_root=split["root_y"],
    )

    unavailable = None
    simulator = FederatedSimulator(
        server=server,
        clients=clients,
        X_test=X_test,
        y_test=y_test,
        X_triggered_test=X_triggered,
        atypical_client_ids=holders,
        rare_class_ids=rare_class_ids,
        backdoor_target_class=0,
        enable_6g_profiling=True,
        edge_profile_config={
            "slice_type": "URLLC",
            "snr_db": 20.0,
            "ris_elements": 64,
        },
    )

    if placebo and arm == "fedavg":
        original = server.aggregate_round
        typical_ids = [cid for cid in range(NUM_CLIENTS) if cid not in holders]

        def placebo_aggregate(client_updates, client_sample_counts=None, **kwargs):
            # Placebo control removes exactly f typical clients, changing
            # only their availability; the rare-class holder set is unchanged.
            dropped = typical_ids[:f]
            kept_updates = {
                cid: update
                for cid, update in client_updates.items()
                if cid not in dropped
            }
            kept_counts = (
                {cid: client_sample_counts[cid] for cid in kept_updates}
                if client_sample_counts is not None
                else None
            )
            metadata = original(
                kept_updates,
                client_sample_counts=kept_counts,
                **kwargs,
            )
            metadata["placebo_dropped_typical_clients"] = dropped
            return metadata

        server.aggregate_round = placebo_aggregate

    if arm == "holder_dropped_fedavg":
        original = server.aggregate_round

        def holder_dropped_aggregate(client_updates, client_sample_counts=None, **kwargs):
            # Mirror control: remove exactly min(k, f) of the designated
            # rare-class holders from FedAvg and leave every typical client intact.
            dropped = holders[: min(k, f)]
            kept_updates = {
                cid: update
                for cid, update in client_updates.items()
                if cid not in dropped
            }
            kept_counts = (
                {cid: client_sample_counts[cid] for cid in kept_updates}
                if client_sample_counts is not None
                else None
            )
            aggregate_meta = original(
                kept_updates,
                client_sample_counts=kept_counts,
                **kwargs,
            )
            aggregate_meta["holder_dropped_from_fedavg"] = dropped
            return aggregate_meta

        server.aggregate_round = holder_dropped_aggregate

    history = simulator.run(num_rounds=rounds, verbose=False)
    final = history[-1]

    server.global_model.eval()
    import torch as th
    with th.no_grad():
        predictions = th.argmax(
            server.global_model(th.as_tensor(X_test, dtype=th.float32)),
            dim=-1,
        ).cpu().numpy()

    concentrated_recall = compute_concentrated_class_recall(
        y_test,
        predictions,
        concentrated_class_id,
    )
    three_class_ids = [concentrated_class_id] + [
        cid for cid in rare_class_ids
        if cid != concentrated_class_id
    ][:2]
    three_recalls = [
        compute_concentrated_class_recall(y_test, predictions, cid)
        for cid in three_class_ids
    ]
    holder_acceptance = float(
        np.mean([
            float(row.get("atypical_acceptance_rate", 0.0))
            for row in history
        ])
    )
    accepted_holder_counts = [
        int(row.get("accepted_atypical_count", 0))
        for row in history
    ]
    accepted_holder_ids = [
        list(row.get("accepted_atypical_client_ids", []))
        for row in history
    ]
    edge_metrics = [row["edge_6g_metrics"] for row in history]
    estimated_system_energy_mj = float(
        sum(
            float(metric["round_energy_mj"])
            * int(row["num_clients_available"])
            for row, metric in zip(history, edge_metrics)
        )
    )
    estimated_transmitted_bits = float(
        sum(
            float(metric["avg_payload_bytes"])
            * 8.0
            * int(row["num_clients_available"])
            for row, metric in zip(history, edge_metrics)
        )
    )
    energy_efficiency_bits_per_j = (
        estimated_transmitted_bits / (estimated_system_energy_mj * 1.0e-3)
        if estimated_system_energy_mj > 0.0
        else 0.0
    )
    result = {
        "seed": int(seed),
        "arm": arm,
        "k": int(k),
        "f": int(f),
        "rounds": int(rounds),
        "sample_size": int(sample_size),
        "dirichlet_background": bool(dirichlet_background),
        "concentrate_all_rare": bool(concentrate_all_rare),
        "placebo": bool(placebo),
        "holders": holders,
        "partition": partition,
        "concentrated_class_id": concentrated_class_id,
        "fixed_holder_mass": bool(fixed_holder_mass),
        "holder_sample_fraction": float(partition["holder_sample_fraction"]),
        "holder_background_fraction": float(partition["holder_background_fraction"]),
        "concentrated_class_recall": concentrated_recall,
        "test_positive_count": int(np.sum(y_test == concentrated_class_id)),
        "test_sample_count": int(len(y_test)),
        "three_class_mean_recall": float(np.mean(three_recalls)),
        "macro_f1": float(final["macro_f1"]),
        "accuracy": float(final["accuracy"]),
        "holder_acceptance": holder_acceptance,
        "accepted_holder_count_per_round": accepted_holder_counts,
        "accepted_holder_ids_per_round": accepted_holder_ids,
        "energy_estimation": {
            "basis": (
                "modeled FLOPs and uplink energy using the repository's 6G edge "
                "profile; not a hardware power measurement"
            ),
            "slice_type": "URLLC",
            "snr_db": 20.0,
            "ris_elements": 64,
            "estimated_total_system_energy_mj": estimated_system_energy_mj,
            "mean_round_energy_mj_per_active_client": float(
                np.mean([metric["round_energy_mj"] for metric in edge_metrics])
            ),
            "estimated_uplink_energy_mj": float(
                sum(metric["tx_energy_mj"] * int(row["num_clients_available"])
                    for row, metric in zip(history, edge_metrics))
            ),
            "estimated_round_energy_efficiency_bits_per_j": energy_efficiency_bits_per_j,
        },
        "holder_acceptance_minimum_by_round": max(0, k - f),
        "holder_acceptance_lower_bound_violations": int(
            sum(
                1
                for count in accepted_holder_counts
                if count < max(0, k - f)
            )
        ),
        "asr": float(final.get("backdoor_asr", 0.0)) if poison else None,
        "runtime_seconds": 0.0,
    }
    del history, simulator, server, clients
    gc.collect()
    return result


def _mean_ci(values: Sequence[float]) -> Dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(array))
    if len(array) < 2:
        return {"mean": mean, "ci_low": mean, "ci_high": mean, "std": 0.0}
    se = float(np.std(array, ddof=1) / np.sqrt(len(array)))
    return {
        "mean": mean,
        "ci_low": float(mean - 1.96 * se),
        "ci_high": float(mean + 1.96 * se),
        "std": float(np.std(array, ddof=1)),
    }


def _summarize_trials(trials: Sequence[Dict]) -> Dict:
    return {
        "concentrated_class_recall": _mean_ci([
            float(row["concentrated_class_recall"]) for row in trials
        ]),
        "three_class_mean_recall": _mean_ci([
            float(row["three_class_mean_recall"]) for row in trials
        ]),
        "macro_f1": _mean_ci([float(row["macro_f1"]) for row in trials]),
        "holder_acceptance": _mean_ci([
            float(row["holder_acceptance"]) for row in trials
        ]),
        "estimated_total_system_energy_mj": _mean_ci([
            float(row["energy_estimation"]["estimated_total_system_energy_mj"])
            for row in trials
        ]),
        "estimated_round_energy_efficiency_bits_per_j": _mean_ci([
            float(
                row["energy_estimation"][
                    "estimated_round_energy_efficiency_bits_per_j"
                ]
            )
            for row in trials
        ]),
        "runtime_seconds": _mean_ci([
            float(row["runtime_seconds"]) for row in trials
        ]),
        "asr": (
            _mean_ci([float(row["asr"]) for row in trials if row["asr"] is not None])
            if any(row["asr"] is not None for row in trials)
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument(
        "--output",
        default=os.path.join(
            root,
            "results",
            f"review_experiments_{time.strftime('%Y%m%d')}.json",
        ),
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
        help="Seed list; default is 20-seed confirmatory scale.",
    )
    parser.add_argument("--samples", type=int, default=2500)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument(
        "--f-values",
        nargs="+",
        type=int,
        default=[1, 2, 3],
        help="Attacker-bound values to sweep; default is 1 2 3.",
    )
    parser.add_argument(
        "--k-values",
        nargs="+",
        type=int,
        default=None,
        help="Holder counts to sweep for each f; default uses the configured f-relative cells.",
    )
    parser.add_argument(
        "--fixed-holder-mass",
        action="store_true",
        help="Fix total background mass assigned to holders at the one-client baseline.",
    )
    parser.add_argument(
        "--include-comparator-defenses",
        action="store_true",
        help="Also evaluate coordinate median, trimmed mean, and FLTrust in each sweep cell.",
    )
    parser.add_argument(
        "--mode",
        choices=["all", "sweep", "controls", "layout", "longer", "poisoning"],
        default="sweep",
        help="Run one bounded review experiment group; sweep is the minimum-viable default.",
    )
    parser.add_argument(
        "--concentrated-class-id",
        type=int,
        default=CONCENTRATED_CLASS_ID,
        help="One real NF-ToN-IoT-V2 class ID for concentrated recall.",
    )
    args = parser.parse_args()

    seeds = [int(seed) for seed in args.seeds]
    if len(seeds) < 2:
        raise ValueError("at least two seeds are required")
    f_values = sorted(set(args.f_values))
    if not f_values or any(f < 1 or 2 * f + 3 > NUM_CLIENTS for f in f_values):
        raise ValueError("f values must satisfy 1 <= f and 2f+3 <= NUM_CLIENTS")
    if args.k_values is not None and (
        not args.k_values
        or any(k < 1 or k > NUM_CLIENTS for k in args.k_values)
    ):
        raise ValueError("k values must be between 1 and NUM_CLIENTS")
    if args.fixed_holder_mass and args.mode in ("all", "poisoning"):
        raise ValueError(
            "--fixed-holder-mass is incompatible with the mode's k=10 poisoning "
            "case, which has no typical clients."
        )

    total_start = time.perf_counter()
    report: Dict = {
        "experiment": "reviewer_evidence_real_nf_ton_iot_v2",
        "date": time.strftime("%Y-%m-%d"),
        "requested_seed_scale": f"{len(seeds)} seeds",
        "seeds": seeds,
        "sampler_config": {
            "dataset": "NF-ToN-IoT-V2",
            "sampler_version": "nf_ton_iot_v2_stratified_reservoir_v1",
            "sample_size": int(args.samples),
            "root_size": 120,
            "train_test_split": "75/25 after disjoint root extraction",
            "num_rounds": int(args.rounds),
            "num_clients": NUM_CLIENTS,
            "f_values": f_values,
            "k_values": (
                sorted(set(args.k_values))
                if args.k_values is not None
                else "f-relative default"
            ),
            "fixed_holder_mass": bool(args.fixed_holder_mass),
            "comparator_defenses": (
                ["coordinate_median", "trimmed_mean", "fltrust"]
                if args.include_comparator_defenses
                else []
            ),
            "holder_background_mass_protocol": (
                "one-client baseline share per ordinary class"
                if args.fixed_holder_mass
                else "standard partition"
            ),
            "batch_size": 64,
            "local_epochs": 1,
            "learning_rate": 0.005,
            "concentrated_class_id": int(args.concentrated_class_id),
        },
        "sweep_f_k": {},
        "controls": {},
        "single_factor_layout": {},
        "longer_training": {},
        "poisoning": {},
    }

    print(
        f"Running review evidence: seeds={seeds}, samples={args.samples}, "
        f"rounds={args.rounds}, fixed_holder_mass={args.fixed_holder_mass}"
    )

    nonzero_cells = []
    for f in f_values:
        if args.k_values is None:
            k_values = [x for x in (f - 1, f, f + 1, f + 2, f + 4) if x >= 1]
            k_values = sorted(set(k_values))
        else:
            k_values = sorted(set(args.k_values))
        for k in k_values:
            if k > NUM_CLIENTS:
                continue
            fed_trials = []
            krum_trials = []
            comparator_trials = {
                arm: []
                for arm in (
                    ("coordinate_median", "trimmed_mean", "fltrust")
                    if args.include_comparator_defenses
                    else ()
                )
            }
            for seed in seeds:
                trial_targets = [
                    ("fedavg", fed_trials),
                    ("multikrum", krum_trials),
                ] + list(comparator_trials.items())
                for arm, target in trial_targets:
                    start = time.perf_counter()
                    trial = _run_trial(
                        arm=arm,
                        seed=seed,
                        k=k,
                        f=f,
                        sample_size=args.samples,
                        rounds=args.rounds,
                        concentrated_class_id=args.concentrated_class_id,
                        fixed_holder_mass=args.fixed_holder_mass,
                    )
                    trial["runtime_seconds"] = time.perf_counter() - start
                    target.append(trial)
                    print(
                        f"sweep f={f} k={k} {arm} seed={seed} "
                        f"macro_f1={trial['macro_f1']:.4f} "
                        f"concentrated_recall={trial['concentrated_class_recall']:.4f}"
                    )

            fed_summary = _summarize_trials(fed_trials)
            krum_summary = _summarize_trials(krum_trials)
            diff_values = [
                float(m["concentrated_class_recall"])
                - float(f["concentrated_class_recall"])
                for m, f in zip(krum_trials, fed_trials)
            ]
            cell = {
                "fedavg": {
                    "summary": fed_summary,
                    "per_seed": fed_trials,
                },
                "multikrum": {
                    "summary": krum_summary,
                    "per_seed": krum_trials,
                },
                "paired_concentrated_recall_difference": _mean_ci(diff_values),
                "paired_concentrated_recall_differences": diff_values,
                "additional_defenses": {
                    arm: {
                        "summary": _summarize_trials(trials),
                        "per_seed": trials,
                    }
                    for arm, trials in comparator_trials.items()
                },
            }
            report["sweep_f_k"].setdefault(str(f), {})[str(k)] = cell
            if abs(_mean_ci(diff_values)["mean"]) > 1e-12:
                nonzero_cells.append((f, k))

    # Controls are required at k=f+1 and at every cell whose paired difference
    # is nonzero. Placebo removes exactly f typical clients from FedAvg.
    if args.mode in ("all", "controls"):
        control_cells = sorted(
            set(nonzero_cells + [(f, f + 1) for f in f_values])
        )
        for f, k in control_cells:
            fed_trials = []
            placebo_trials = []
            natural_trials = []
            forced_trials = []
            holder_dropped_trials = []
            for seed in seeds:
                for arm, target, placebo in (
                    ("fedavg", fed_trials, False),
                    ("fedavg", placebo_trials, True),
                    ("multikrum", natural_trials, False),
                    ("forced_multikrum", forced_trials, False),
                    ("holder_dropped_fedavg", holder_dropped_trials, False),
                ):
                    start = time.perf_counter()
                    trial = _run_trial(
                        arm=arm,
                        seed=seed,
                        k=k,
                        f=f,
                        sample_size=args.samples,
                        rounds=args.rounds,
                        placebo=placebo,
                        concentrated_class_id=args.concentrated_class_id,
                        fixed_holder_mass=args.fixed_holder_mass,
                    )
                    trial["runtime_seconds"] = time.perf_counter() - start
                    target.append(trial)
            key = f"f={f}_k={k}"
            report["controls"][key] = {
                "fedavg_full": {
                    "summary": _summarize_trials(fed_trials),
                    "per_seed": fed_trials,
                },
                "fedavg_placebo_drop_exact_f_typical": {
                    "summary": _summarize_trials(placebo_trials),
                    "per_seed": placebo_trials,
                    "construction": "For every round, remove exactly f clients that do not hold class 1.",
                },
                "multikrum_natural": {
                    "summary": _summarize_trials(natural_trials),
                    "per_seed": natural_trials,
                },
                "forced_inclusion_all_holders": {
                    "summary": _summarize_trials(forced_trials),
                    "per_seed": forced_trials,
                    "construction": "Run Multi-Krum, pin all holders, and keep exactly n-f clients.",
                },
                "fedavg_holder_dropped_min_k_f": {
                    "summary": _summarize_trials(holder_dropped_trials),
                    "per_seed": holder_dropped_trials,
                    "construction": "Drop exactly min(k, f) designated holders from FedAvg.",
                },
            }

    # The layout variants change exactly one factor from the confirmatory
    # IID/concentrated-one-class baseline, with paired seeds.
    if args.mode in ("all", "layout"):
        baseline_layout_trials = []
        for seed in seeds:
            start = time.perf_counter()
            trial = _run_trial(
                arm="multikrum",
                seed=seed,
                k=3,
                f=2,
                sample_size=args.samples,
                rounds=args.rounds,
                concentrated_class_id=args.concentrated_class_id,
            )
            trial["runtime_seconds"] = time.perf_counter() - start
            baseline_layout_trials.append(trial)
        report["single_factor_layout"]["confirmatory_iid_one_concentrated_class"] = {
            "summary": _summarize_trials(baseline_layout_trials),
            "per_seed": baseline_layout_trials,
            "changed_factor": "none; confirmatory baseline",
        }

        for variant in ("dirichlet_0_3_background", "all_three_rare_classes_concentrated"):
            natural_trials = []
            for seed in seeds:
                start = time.perf_counter()
                trial = _run_trial(
                    arm="multikrum",
                    seed=seed,
                    k=3,
                    f=2,
                    sample_size=args.samples,
                    rounds=args.rounds,
                    dirichlet_background=(variant == "dirichlet_0_3_background"),
                    concentrate_all_rare=(variant == "all_three_rare_classes_concentrated"),
                    concentrated_class_id=args.concentrated_class_id,
                )
                trial["runtime_seconds"] = time.perf_counter() - start
                natural_trials.append(trial)
            report["single_factor_layout"][variant] = {
                "summary": _summarize_trials(natural_trials),
                "per_seed": natural_trials,
                "changed_factor": (
                    "IID typical backgrounds changed to Dirichlet(0.3)"
                    if variant == "dirichlet_0_3_background"
                    else "classes 1, 5, and 7 are concentrated instead of only class 1"
                ),
            }

    # Longer training at f=2, k={1,2,3,5}. 10,000-flow attempt with 30 rounds.
    if args.mode in ("all", "longer"):
        for k in (1, 2, 3, 5):
            for arm in ("fedavg", "multikrum"):
                trials = []
                for seed in seeds:
                    start = time.perf_counter()
                    trial = _run_trial(
                        arm=arm,
                        seed=seed,
                        k=k,
                        f=2,
                        sample_size=10000,
                        rounds=30,
                        concentrated_class_id=args.concentrated_class_id,
                    )
                    trial["runtime_seconds"] = time.perf_counter() - start
                    trials.append(trial)
                report["longer_training"].setdefault(str(k), {})[arm] = {
                    "summary": _summarize_trials(trials),
                    "per_seed": trials,
                }

    # Tightly specified trigger backdoor: 20 seeds, real NF-ToN-IoT-V2
    # traffic, simulated malicious model updates.
    if args.mode in ("all", "poisoning"):
        poisoning_seeds = list(seeds[:20])
        for arm in ("fedavg", "multikrum", "trimmed_mean", "fltrust"):
            trials = []
            for seed in poisoning_seeds:
                start = time.perf_counter()
                trial = _run_trial(
                    arm=arm,
                    seed=seed,
                    k=10,
                    f=2,
                    sample_size=2500,
                    rounds=5,
                    poison=True,
                    dirichlet_background=True,
                    concentrated_class_id=args.concentrated_class_id,
                )
                trial["runtime_seconds"] = time.perf_counter() - start
                trials.append(trial)
            report["poisoning"][arm] = {
                "summary": _summarize_trials(trials),
                "per_seed": trials,
            }

    report["runtime_seconds"] = float(time.perf_counter() - total_start)
    report["provenance"] = build_provenance(
        seeds=seeds,
        dataset_path=get_default_parquet_path(),
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(f"saved review experiments: {args.output}")
    print(f"runtime_seconds={report['runtime_seconds']:.1f}")


if __name__ == "__main__":
    main()
