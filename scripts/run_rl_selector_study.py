"""Pilot a real-data Double-DQN federated aggregator selector."""

import argparse
import json
import os
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fl_ids.data.nftoniot import load_nf_ton_iot_v2
from fl_ids.data.partitioner import DirichletPartitioner
from fl_ids.data.preprocessor import LeakageFreePreprocessor
from fl_ids.defense.rl_selector import DQNPolicy, RLAdaptiveAggregator
from fl_ids.federation import FederatedClient, FederatedServer, FederatedSimulator
from fl_ids.federation.registry import create_defense, list_supported_defenses


POLICY_ACTIONS = [
    "fedavg",
    "trimmed_mean",
    "coordinate_median",
    "multikrum",
    "fltrust",
    "repguard",
]
POLICY_NAMES = ("dqn_quality", "dqn_cpu_aware", "random_selector")
TRAIN_SEEDS = list(range(6101, 6113))
EVAL_SEEDS = [7101, 7102, 7103]
NUM_CLIENTS = 8
NUM_ROUNDS = 3
SAMPLE_SIZE = 5000
ALPHA = 0.3
REWARD_CPU_BUDGET_SEC = 0.002
CPU_COST_WEIGHT = 0.02


def _stratified_splits(labels: np.ndarray, seed: int) -> Dict[str, np.ndarray]:
    indices = np.arange(len(labels))
    development, test = train_test_split(
        indices, test_size=0.2, random_state=seed, stratify=labels
    )
    client_pool, holdout = train_test_split(
        development,
        test_size=0.2,
        random_state=seed + 1,
        stratify=labels[development],
    )
    root, reward = train_test_split(
        holdout,
        test_size=0.5,
        random_state=seed + 2,
        stratify=labels[holdout],
    )
    return {
        "client_pool": client_pool,
        "root": root,
        "reward": reward,
        "test": test,
    }


def _quality(metrics: Dict[str, Any]) -> float:
    return (
        0.8 * float(metrics.get("macro_f1", 0.0))
        + 0.2 * float(metrics.get("rare_class_mean_recall", 0.0))
    )


def _create_defense(name: str) -> Any:
    if name == "multikrum":
        return create_defense(name, num_malicious=2)
    return create_defense(name)


def _build_episode(
    X_train_pool: np.ndarray,
    y_train_pool: np.ndarray,
    X_root: np.ndarray,
    y_root: np.ndarray,
    X_reward: np.ndarray,
    y_reward: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    metadata: Dict[str, Any],
    seed: int,
    aggregator: Any,
    unavailable: bool,
    use_final_test: bool = False,
) -> Tuple[FederatedServer, FederatedSimulator]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    partitioner = DirichletPartitioner(
        num_clients=NUM_CLIENTS,
        alpha=ALPHA,
        random_state=seed,
    )
    partitions, partition_meta = partitioner.partition(
        y_train_pool,
        atypical_class_ids=metadata["rare_classes"],
    )
    clients = [
        FederatedClient(
            client_id=client_id,
            X_train=X_train_pool[partitions[client_id]],
            y_train=y_train_pool[partitions[client_id]],
            batch_size=64,
            local_epochs=1,
            learning_rate=0.005,
        )
        for client_id in range(NUM_CLIENTS)
    ]
    server = FederatedServer(
        input_dim=X_train_pool.shape[1],
        num_classes=int(metadata["num_classes"]),
        aggregator=aggregator,
        X_root=X_root,
        y_root=y_root,
    )
    unavailable_ids: List[int] = []
    if unavailable:
        unavailable_ids = sorted(
            np.random.RandomState(seed + 13).choice(
                NUM_CLIENTS, size=2, replace=False
            ).astype(int).tolist()
        )

    eval_X, eval_y = (
        (X_test, y_test) if use_final_test else (X_reward, y_reward)
    )
    simulator = FederatedSimulator(
        server=server,
        clients=clients,
        X_test=eval_X,
        y_test=eval_y,
        atypical_client_ids=partition_meta["atypical_clients"],
        rare_class_ids=metadata["rare_classes"],
        enable_6g_profiling=True,
        edge_profile_config={
            "slice_type": "URLLC",
            "snr_db": 20.0,
            "ris_enabled": False,
        },
        unavailable_client_ids=unavailable_ids,
    )
    return server, simulator


def _episode_result(
    name: str,
    condition: str,
    seed: int,
    history: Sequence[Dict[str, Any]],
    step_records: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    final = history[-1]
    energy_records = [
        row["edge_6g_metrics"]
        for row in history
        if isinstance(row.get("edge_6g_metrics"), dict)
    ]
    available_counts = [
        int(row.get("num_clients_available", NUM_CLIENTS)) for row in history
    ]
    mean_client_round_energy = [
        float(record.get("round_energy_mj", 0.0))
        for record in energy_records
    ]
    fleet_round_energy = [
        float(record.get("round_energy_mj", 0.0)) * available_counts[index]
        for index, record in enumerate(energy_records)
    ]
    result: Dict[str, Any] = {
        "method": name,
        "condition": condition,
        "seed": int(seed),
        "metrics": {
            "accuracy": float(final.get("accuracy", 0.0)),
            "macro_f1": float(final.get("macro_f1", 0.0)),
            "balanced_accuracy": float(final.get("balanced_accuracy", 0.0)),
            "rare_class_mean_recall": float(final.get("rare_class_mean_recall", 0.0)),
            "duration_sec": float(np.mean([row.get("duration_sec", 0.0) for row in history])),
            "aggregation_cpu_time_sec": float(np.mean([
                row.get("aggregation_cpu_time_sec", 0.0) for row in history
            ])),
            "aggregation_wall_time_sec": float(np.mean([
                row.get("aggregation_wall_time_sec", 0.0) for row in history
            ])),
        },
        "per_round_metrics": [
            {
                key: float(row.get(key, 0.0))
                for key in (
                    "round",
                    "macro_f1",
                    "rare_class_mean_recall",
                    "aggregation_cpu_time_sec",
                    "aggregation_wall_time_sec",
                    "duration_sec",
                )
            }
            for row in history
        ],
        "estimated_edge_energy": {
            "per_client_round_energy_mj_mean": (
                float(np.mean(mean_client_round_energy))
                if mean_client_round_energy else 0.0
            ),
            "available_fleet_round_energy_mj_total": float(np.sum(fleet_round_energy)),
            "mean_uplink_tx_energy_mj_per_client_round": (
                float(np.mean([r.get("tx_energy_mj", 0.0) for r in energy_records]))
                if energy_records else 0.0
            ),
            "mean_uplink_latency_ms": (
                float(np.mean([r.get("total_latency_ms", 0.0) for r in energy_records]))
                if energy_records else 0.0
            ),
            "mean_energy_efficiency_bits_per_j": (
                float(np.mean([r.get("round_energy_efficiency_bits_per_j", 0.0) for r in energy_records]))
                if energy_records else 0.0
            ),
            "energy_model_assumption": "Profiler estimate: 5 pJ/FLOP edge compute and modeled URLLC radio; not hardware measurement.",
        },
    }
    if step_records is not None:
        result["selected_aggregator_by_round"] = [
            str(record["selected_aggregator"]) for record in step_records
        ]
        result["policy_inference_cpu_time_ms"] = float(
            sum(record["policy_inference_cpu_time_ns"] for record in step_records)
            / 1_000_000.0
        )
        result["policy_inference_wall_time_ms"] = float(
            sum(record["policy_inference_wall_time_ns"] for record in step_records)
            / 1_000_000.0
        )
        result["delegate_cpu_time_ms"] = float(
            sum(record["delegate_cpu_time_ns"] for record in step_records)
            / 1_000_000.0
        )
        result["selected_aggregator_counts"] = dict(
            Counter(result["selected_aggregator_by_round"])
        )
    return result


def _summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    metrics = (
        "accuracy",
        "macro_f1",
        "balanced_accuracy",
        "rare_class_mean_recall",
        "duration_sec",
        "aggregation_cpu_time_sec",
        "aggregation_wall_time_sec",
    )
    summary: Dict[str, Dict[str, float]] = {}
    for metric in metrics:
        values = np.asarray([row["metrics"][metric] for row in rows], dtype=np.float64)
        summary[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "n": int(len(values)),
        }
    for key in (
        "per_client_round_energy_mj_mean",
        "available_fleet_round_energy_mj_total",
        "mean_uplink_tx_energy_mj_per_client_round",
        "mean_uplink_latency_ms",
        "mean_energy_efficiency_bits_per_j",
    ):
        values = np.asarray(
            [row["estimated_edge_energy"][key] for row in rows],
            dtype=np.float64,
        )
        summary[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "n": int(len(values)),
        }
    return summary


def _run_policy_training(
    name: str,
    cost_weight: float,
    datasets: Dict[str, Any],
    output_dir: str,
) -> Tuple[DQNPolicy, List[Dict[str, Any]]]:
    policy = DQNPolicy(POLICY_ACTIONS, seed=2026 if name == "dqn_quality" else 2027)
    episodes = []
    for episode_index, seed in enumerate(TRAIN_SEEDS):
        epsilon = max(0.1, 0.9 * (1.0 - episode_index / len(TRAIN_SEEDS)))
        unavailable = bool(episode_index % 2)
        candidates = {
            action: _create_defense(action)
            for action in POLICY_ACTIONS
        }
        aggregator = RLAdaptiveAggregator(
            policy=policy,
            candidates=candidates,
            expected_client_count=NUM_CLIENTS,
            max_rounds=NUM_ROUNDS,
            epsilon=epsilon,
        )
        aggregator.reset_episode()
        server, simulator = _build_episode(
            **datasets,
            seed=seed,
            aggregator=aggregator,
            unavailable=unavailable,
        )
        initial = server.evaluate(
            datasets["X_reward"],
            datasets["y_reward"],
            rare_class_ids=datasets["metadata"]["rare_classes"],
        )
        history = simulator.run(num_rounds=NUM_ROUNDS, verbose=False)

        previous_quality = _quality(initial)
        for index, (row, step) in enumerate(zip(history, aggregator.step_records)):
            current_quality = _quality(row)
            cpu_seconds = (
                step["policy_inference_cpu_time_ns"]
                + step["delegate_cpu_time_ns"]
            ) / 1_000_000_000.0
            normalized_cost = min(1.0, cpu_seconds / REWARD_CPU_BUDGET_SEC)
            reward = current_quality - previous_quality - cost_weight * normalized_cost
            next_state = (
                np.asarray(aggregator.step_records[index + 1]["state"], dtype=np.float32)
                if index + 1 < len(aggregator.step_records)
                else np.zeros(policy.state_dim, dtype=np.float32)
            )
            policy.remember(
                np.asarray(step["state"], dtype=np.float32),
                int(step["action_index"]),
                float(reward),
                next_state,
                index == len(history) - 1,
            )
            previous_quality = current_quality
        for _ in range(len(history)):
            policy.optimize()

        episodes.append(
            {
                "seed": seed,
                "condition": "simulated_update_withholding" if unavailable else "clean",
                "epsilon": epsilon,
                "final_reward_set_macro_f1": float(history[-1]["macro_f1"]),
                "final_reward_set_rare_recall": float(history[-1]["rare_class_mean_recall"]),
                "selected_aggregators": [
                    record["selected_aggregator"] for record in aggregator.step_records
                ],
            }
        )
        print(
            f"trained {name} episode seed={seed} unavailable={unavailable} "
            f"replay={len(policy.replay)} loss={policy.last_loss}"
        )

    policy_path = os.path.join(output_dir, f"{name}_policy.pt")
    torch.save(
        {
            "action_names": list(policy.action_names),
            "state_dim": policy.state_dim,
            "online_state_dict": policy.online.state_dict(),
            "target_state_dict": policy.target.state_dict(),
            "optimization_steps": policy.optimization_steps,
        },
        policy_path,
    )
    return policy, episodes


def _run_evaluation(
    name: str,
    policy: Optional[DQNPolicy],
    datasets: Dict[str, Any],
    seed: int,
    unavailable: bool,
) -> Dict[str, Any]:
    if name in POLICY_NAMES:
        if policy is None:
            raise ValueError(f"learned policy is required for method '{name}'")
        candidates = {
            action: _create_defense(action)
            for action in POLICY_ACTIONS
        }
        aggregator = RLAdaptiveAggregator(
            policy=policy,
            candidates=candidates,
            expected_client_count=NUM_CLIENTS,
            max_rounds=NUM_ROUNDS,
            epsilon=1.0 if name == "random_selector" else 0.0,
        )
        aggregator.reset_episode()
    else:
        aggregator = _create_defense(name)

    _, simulator = _build_episode(
        **datasets,
        seed=seed,
        aggregator=aggregator,
        unavailable=unavailable,
        use_final_test=True,
    )
    history = simulator.run(num_rounds=NUM_ROUNDS, verbose=False)
    records = (
        aggregator.step_records
        if isinstance(aggregator, RLAdaptiveAggregator)
        else None
    )
    condition = "simulated_update_withholding" if unavailable else "clean"
    return _episode_result(name, condition, seed, history, records)


def _write_markdown(path: str, report: Dict[str, Any]) -> None:
    lines = [
        "# Deep-RL Federated Aggregator Selector: Pilot Results",
        "",
        "## Study design",
        "",
        "Earlier project-wide experiment findings are in [research_results_catalog.md](../research_results_catalog.md); this document adds the held-out RL-selector pilot.",
        f"- Dataset: real {report['dataset']['name']} records; {report['dataset']['samples']} sampled records, {report['dataset']['features']} features.",
        "- No synthetic data contributes to the benchmark metrics; the only synthetic arrays are small unit-test fixtures for the selector implementation.",
        "- Sampling is class-stratified with minimum quotas for rare classes; scores describe this sampled distribution, not natural operational prevalence.",
        f"- Disjoint split: {report['dataset']['split_sizes']}. Preprocessing was fitted only on federated-client training rows.",
        f"- Data cleaning: {report['data_integrity']['raw_nonfinite_feature_values']} raw non-finite feature values; {report['data_integrity']['normalized_nonfinite_feature_values']} remained after train-fitted preprocessing.",
        f"- Training episodes: {len(TRAIN_SEEDS)} seeds; held-out evaluation seeds: {EVAL_SEEDS}; {NUM_ROUNDS} rounds each.",
        "- DoS condition: two of eight simulated clients withhold their model updates. This is not a packet flood or live network DDoS.",
        "- Primary selector: Double DQN over six stateless aggregation methods. A CPU-cost reward ablation and a random selector are included.",
        "",
        "## Held-out evaluation",
        "",
        "| Condition | Method | Macro-F1 (mean ± SD) | Rare recall (mean ± SD) | Accuracy (mean ± SD) | Aggregation CPU s/round (mean ± SD) | Estimated edge mJ/client-round | Modeled URLLC latency ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, methods in report["evaluation"].items():
        for method, result in methods.items():
            summary = result["summary"]
            def fmt(key: str) -> str:
                return f"{summary[key]['mean']:.4f} ± {summary[key]['std']:.4f}"
            lines.append(
                f"| {condition} | {method} | {fmt('macro_f1')} | "
                f"{fmt('rare_class_mean_recall')} | {fmt('accuracy')} | "
                f"{fmt('aggregation_cpu_time_sec')} | "
                f"{summary['per_client_round_energy_mj_mean']['mean']:.4f} | "
                f"{summary['mean_uplink_latency_ms']['mean']:.4f} |"
            )
    lines.extend(["", "### Observed leaders (descriptive, not statistically selected)", ""])
    for condition, methods in report["evaluation"].items():
        best_macro = max(
            methods.items(),
            key=lambda item: item[1]["summary"]["macro_f1"]["mean"],
        )
        best_rare = max(
            methods.items(),
            key=lambda item: item[1]["summary"]["rare_class_mean_recall"]["mean"],
        )
        fastest = min(
            methods.items(),
            key=lambda item: item[1]["summary"]["aggregation_cpu_time_sec"]["mean"],
        )
        lines.append(
            f"- {condition}: Macro-F1 leader **{best_macro[0]}** "
            f"({best_macro[1]['summary']['macro_f1']['mean']:.4f}); "
            f"rare-recall leader **{best_rare[0]}** "
            f"({best_rare[1]['summary']['rare_class_mean_recall']['mean']:.4f}); "
            f"lowest aggregator CPU **{fastest[0]}** "
            f"({fastest[1]['summary']['aggregation_cpu_time_sec']['mean']:.6f} s/round)."
        )
    lines.extend(["", "### Adaptive-controller overhead", ""])
    for condition, methods in report["evaluation"].items():
        for method in POLICY_NAMES:
            rows = methods[method]["per_seed"]
            cpu_values = [row["policy_inference_cpu_time_ms"] for row in rows]
            wall_values = [row["policy_inference_wall_time_ms"] for row in rows]
            lines.append(
                f"- {condition}, {method}: policy inference CPU "
                f"{np.mean(cpu_values):.4f} ms/episode and wall "
                f"{np.mean(wall_values):.4f} ms/episode over three rounds."
            )
    lines.extend(
        [
            "",
            "## Controller and ablations",
            "",
            "- The learned component is an aggregation controller, not an IDS classifier: its 16-dimensional state summarizes update-norm dispersion, pairwise update cosine similarities, root-gradient alignment, client availability, round progress, and the previous action.",
            "- Double DQN uses two 64-unit ReLU hidden layers and selects among FedAvg, Trimmed Mean, Coordinate Median, MultiKrum, FLTrust, and RepGuard. Stateful defenses are evaluated as fixed baselines rather than switched dynamically.",
            "- Ablations compare quality-only reward, the same reward with a measured host-CPU penalty, and a random selector. All 12 registered defenses are included as fixed baselines.",
            "- Claude's earlier design feedback favored a contextual bandit as the primary method for this short-horizon/low-episode setup, with a small DQN as a secondary pilot; it discouraged hierarchical skill/options learning at this scale. The contextual bandit was not implemented as a separate comparator here. This is design advice, not experimental evidence.",
            "",
            "## Attack and protocol audit",
            "",
            "| Name in repository | What is implemented | Evidence limitation |",
            "|---|---|---|",
            "| `dos_availability` | Withholds selected clients' model updates inside the simulator. | No packets, sockets, traffic flood, or service outage are generated. |",
            "| `ddos` | Synthetic 6G feature/label poisoning and update boosting using 6G DDoS feature indices/classes. | Not a live DDoS flood; the synthetic class ID must not be reused for NF-ToN-IoT-V2 labels. |",
            "| `mqtt` | Synthetic MQTT-feature poisoning/evasion using generated MQTT feature names and class IDs. | No MQTT broker, packet capture, or MQTT client protocol exchange is present. |",
            "| `DUSDOS` / `DUS-DOS` | No matching registered attack identifier was found. | Do not treat it as an implemented experiment. |",
            "",
            "The NF-ToN-IoT-V2 loader removes identity columns by default and maps observed attack names to sorted integer IDs with Benign at zero. The benchmark uses its real records; attack labels in the synthetic 6G generator are not transferred to this data.",
            "",
            "## Architecture and related-work positioning",
            "",
            "- The current dataset input is tabular flow data; the model registry supports MLP and residual MLP. LSTM/GRU/TCN/Transformer sequence models are not justified unless a temporal window or sequence is constructed from timestamped flows; the current loaded schema has no usable sequence ordering.",
            "- A tree ensemble (e.g. gradient-boosted trees) is a useful tabular IDS comparator, but it is not integrated into federated aggregation in this study. A small decision tree could be tested later to distill controller decisions for edge deployment.",
            "- Relevant prior work includes [FedDRL (arXiv:2208.02442)](https://arxiv.org/abs/2208.02442), [DearFSAC (arXiv:2201.12701)](https://arxiv.org/abs/2201.12701), and the distinct ranking-FL attack study [The Puppeteer's Attack (arXiv:2601.14687)](https://arxiv.org/abs/2601.14687). The latter is not a direct benchmark of this model-update IDS setup.",
            "- These adjacent papers do not establish novelty. The present code is an exploratory combination of a learned selector and existing aggregators; no prior-art superiority claim is made.",
            "",
            "",
            "## Energy and timing",
            "",
            "- Per-round model-reported edge energy is an estimate, not a hardware measurement. It assumes 5 pJ/FLOP, the repository's URLLC radio model, SNR 20 dB, and no RIS hardware.",
            "- The reported edge estimate covers average-client training compute and uplink transmission; it omits server aggregation energy and power-state/idle energy. The fleet estimate multiplies the per-client estimate by participating clients.",
            "- Similar client-side estimates across defenses reflect the shared local model and payload, not equal total system energy; defense aggregation cost is captured only by host CPU/wall timing.",
            "- Aggregation CPU/wall time and policy inference CPU/wall time are measured on this host. They are reported separately from estimated joules; no conversion from host CPU time to physical energy is claimed.",
            "- DQN training CPU time is recorded in the JSON but is an offline controller-training cost; it is not amortized into the per-round edge energy estimate.",
            "- Traffic generation, MQTT broker behavior, protocol-level DDoS, and packet-level latency are not measured in this simulator study.",
            "- Classification metrics are from the final round; duration and aggregator CPU/wall time are averaged over the three rounds.",
            "",
            "## Interpretation",
            "",
            report["interpretation"],
            "",
            "The best observed fixed defense is descriptive on this held-out pilot split; it is not a universal winner. With only three evaluation seeds and one dataset sample/split, results are exploratory and do not establish statistical superiority or novelty.",
            "The same separate reward split is reused during all DQN training episodes, so controller overfitting to that split remains possible.",
            "",
            "The repository's DDoS and MQTT classes are synthetic feature/update poisoning scenarios, not live protocol floods. The NF-ToN-IoT-V2 multiclass label mapping is generated from sorted labels and must not be assumed to match the synthetic 6G attack class IDs.",
            "",
        ]
    )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument(
        "--output-dir",
        default=os.path.join(root, "results", "rl_selector_study"),
        help="Directory for JSON/Markdown results and saved policy weights",
    )
    parser.add_argument("--samples", type=int, default=SAMPLE_SIZE)
    args = parser.parse_args()
    if args.samples < 1000:
        raise ValueError("--samples must be at least 1000 for the stratified multi-split study")

    os.makedirs(args.output_dir, exist_ok=True)
    torch.set_num_threads(1)
    start = time.perf_counter()
    sample_seed = 5162026
    frame, labels, metadata = load_nf_ton_iot_v2(
        n_samples=args.samples,
        min_rare_samples=80,
        random_state=sample_seed,
    )
    raw = frame.to_numpy(dtype=np.float32)
    raw_nonfinite_values = int((~np.isfinite(raw)).sum())
    indices = _stratified_splits(labels, seed=sample_seed)
    preprocessor = LeakageFreePreprocessor(random_state=sample_seed)
    X_train_pool = preprocessor.fit_transform(raw[indices["client_pool"]])
    X_root = preprocessor.transform(raw[indices["root"]])
    X_reward = preprocessor.transform(raw[indices["reward"]])
    X_test = preprocessor.transform(raw[indices["test"]])
    normalized_nonfinite_values = int(
        sum(
            (~np.isfinite(values)).sum()
            for values in (X_train_pool, X_root, X_reward, X_test)
        )
    )
    datasets = {
        "X_train_pool": X_train_pool,
        "y_train_pool": labels[indices["client_pool"]],
        "X_root": X_root,
        "y_root": labels[indices["root"]],
        "X_reward": X_reward,
        "y_reward": labels[indices["reward"]],
        "X_test": X_test,
        "y_test": labels[indices["test"]],
        "metadata": metadata,
    }

    print(
        f"Loaded {metadata['dataset_name']} n={len(labels)} "
        f"features={raw.shape[1]} classes={metadata['num_classes']}; "
        f"evaluation seeds={EVAL_SEEDS}"
    )
    policies: Dict[str, DQNPolicy] = {}
    training: Dict[str, List[Dict[str, Any]]] = {}
    for name, cost_weight in (("dqn_quality", 0.0), ("dqn_cpu_aware", CPU_COST_WEIGHT)):
        policies[name], training[name] = _run_policy_training(
            name, cost_weight, datasets, args.output_dir
        )

    random_policy = DQNPolicy(POLICY_ACTIONS, seed=2028)
    policies["random_selector"] = random_policy
    results: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    methods = list(POLICY_NAMES) + list_supported_defenses()
    for condition, unavailable in (("clean", False), ("simulated_update_withholding", True)):
        results[condition] = {}
        for method in methods:
            results[condition][method] = []
            for seed in EVAL_SEEDS:
                print(f"evaluating {condition} {method} seed={seed}")
                policy = policies.get(method)
                results[condition][method].append(
                    _run_evaluation(
                        method, policy, datasets, seed, unavailable
                    )
                )

    evaluation: Dict[str, Dict[str, Any]] = {}
    for condition, methods_result in results.items():
        evaluation[condition] = {}
        for method, rows in methods_result.items():
            evaluation[condition][method] = {
                "summary": _summary(rows),
                "per_seed": rows,
            }

    def best_method(condition: str, metric: str) -> Tuple[str, float]:
        ranked = [
            (
                method,
                values["summary"][metric]["mean"],
            )
            for method, values in evaluation[condition].items()
        ]
        return max(ranked, key=lambda item: item[1])

    best_clean = best_method("clean", "macro_f1")
    best_dos = best_method("simulated_update_withholding", "macro_f1")
    dqn_dos = evaluation["simulated_update_withholding"]["dqn_cpu_aware"]["summary"]["macro_f1"]["mean"]
    interpretation = (
        f"On this pilot split, the highest held-out Macro-F1 was {best_clean[0]} "
        f"({best_clean[1]:.4f}) in clean operation and {best_dos[0]} "
        f"({best_dos[1]:.4f}) with simulated update withholding. "
        f"The CPU-aware DQN selector achieved Macro-F1 {dqn_dos:.4f} under update withholding. "
        "These are observed means across three seeds, not a claim that the learned selector beats prior art."
    )
    report: Dict[str, Any] = {
        "study": "real_data_double_dqn_federated_aggregator_selector_pilot",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": {
            "name": metadata["dataset_name"],
            "source": "NF-ToN-IoT-V2 parquet loaded by the repository's real-data loader",
            "samples": int(len(labels)),
            "features": int(raw.shape[1]),
            "num_classes": int(metadata["num_classes"]),
            "class_names": {str(k): v for k, v in metadata["class_names"].items()},
            "class_counts": metadata["class_counts"],
            "split_sizes": {key: int(len(value)) for key, value in indices.items()},
            "sample_seed": sample_seed,
            "rare_class_ids": [int(item) for item in metadata["rare_classes"]],
            "rare_class_names": metadata["rare_class_names"],
        },
        "data_integrity": {
            "raw_nonfinite_feature_values": raw_nonfinite_values,
            "normalized_nonfinite_feature_values": normalized_nonfinite_values,
            "normalization_fit_partition": "client_pool",
        },
        "configuration": {
            "training_seeds": TRAIN_SEEDS,
            "evaluation_seeds": EVAL_SEEDS,
            "num_clients": NUM_CLIENTS,
            "num_rounds": NUM_ROUNDS,
            "dirichlet_alpha": ALPHA,
            "simulated_unavailable_clients": 2,
            "policy_actions": POLICY_ACTIONS,
            "fixed_defense_baselines": list_supported_defenses(),
            "policy_network": (
                f"Double DQN: {10 + len(POLICY_ACTIONS)} input features, "
                "two 64-unit ReLU layers, one Q value per action"
            ),
            "reward": {
                "quality": "0.8 * Macro-F1 + 0.2 * mean rare-class recall; reward is round-to-round improvement",
                "cpu_aware_ablation": (
                    f"subtract {CPU_COST_WEIGHT} * clipped process-CPU fraction; "
                    f"normalization budget {REWARD_CPU_BUDGET_SEC} seconds per round"
                ),
                "quality_only_ablation": "same improvement reward without CPU cost penalty",
            },
            "dqn_training_cpu_seconds": {
                name: float(policy.training_cpu_seconds)
                for name, policy in policies.items()
            },
            "dqn_optimizer_steps": {
                name: int(policy.optimization_steps)
                for name, policy in policies.items()
            },
            "study_elapsed_wall_seconds": float(time.perf_counter() - start),
        },
        "training_episodes": training,
        "evaluation": evaluation,
        "best_observed_macro_f1": {
            "clean": {"method": best_clean[0], "mean": best_clean[1]},
            "simulated_update_withholding": {"method": best_dos[0], "mean": best_dos[1]},
        },
        "interpretation": interpretation,
        "limitations": [
            "Exploratory pilot with three evaluation seeds, one sampled dataset split, and three FL rounds.",
            "The same disjoint reward split is reused across DQN training episodes; seed variation changes model initialization and client partition, not the held-out rows.",
            "The synthetic simulator's update-withholding condition is not live DDoS traffic.",
            "Energy values are repository-model estimates, not measured hardware joules.",
            "The selector action set excludes stateful defenses to avoid switching with stale hidden defense state; all registered defenses are still tested as fixed baselines.",
            "The CPU-aware reward optimizes measured host process CPU as a proxy, not physical energy.",
        ],
    }
    json_path = os.path.join(args.output_dir, "results.json")
    markdown_path = os.path.join(args.output_dir, "report.md")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    _write_markdown(markdown_path, report)
    print(f"wrote {json_path}")
    print(f"wrote {markdown_path}")
    print(interpretation)


if __name__ == "__main__":
    main()
