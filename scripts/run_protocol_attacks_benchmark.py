"""
Reproducible Protocol Attack Benchmark on Real NF-ToN-IoT-V2 Traffic.

Compares Hybrid-CATQ (lambda=0.10, lambda=0.05), Adaptive CAT-Q, CAT-Q v1
(ClassAwareTrustDefense), and standard FL baselines across 5 threat scenarios
under identical paired splits, seeds, and initial model weights:
  - none (clean baseline)
  - mqtt (plaintext MQTT, TCP/1883 combined flood + malformed)
  - smqtt (encrypted SMQTT, TCP/8883 stealth scaled + norm-capped)
  - ddos (volumetric DDoS flood targeting real DDoS class flows)
  - backdoor_4sigma (4-sigma additive backdoor baseline)

Note on scope & modeling:
- NF-ToN-IoT-V2 flow records are real cached NetFlow v2 data.
- MQTT, SMQTT, and DDoS attacks are in-process tabular feature-space and
  model-update poisoning/evasion scenarios (no live broker, TLS handshake,
  ECC/CP-ABE hardware, or packet flood).
- Protocol TX/crypto overhead values are explicitly modeled parameters.
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from fl_ids.attacks import (
    AdditiveBackdoorAttack,
    DDoSProtocolAttack,
    MQTTProtocolAttack,
    SMQTTProtocolAttack,
)
from fl_ids.data.canary import NaiveBayesCanary
from fl_ids.data.nftoniot import KNOWN_CLASS_PROPORTIONS, load_nf_ton_iot_v2
from fl_ids.data.partitioner import DirichletPartitioner
from fl_ids.data.preprocessor import LeakageFreePreprocessor
from fl_ids.defense import (
    AdaptiveCATQDefense,
    ClassAwareTrustDefense,
    CoordinateMedian,
    FLTrust,
    FedAvg,
    FoolsGold,
    HybridCATQDefense,
    MultiKrum,
    RepGuard,
    TrimmedMean,
)
from fl_ids.federation import FederatedClient, FederatedServer
from fl_ids.utils.metrics import compute_atypical_acceptance_rate, compute_backdoor_asr

CACHE_DIR = os.path.join(REPO_ROOT, "nftoniotv2", "cache")
DEFAULT_SEEDS = [3001, 3002, 3003, 3004, 3005]
DEFENSES = [
    "fedavg",
    "trimmed_mean",
    "coordinate_median",
    "multikrum",
    "foolsgold",
    "fltrust",
    "repguard",
    "class_aware_trust",
    "adaptive_catq",
    "hybrid_catq",
    "hybrid_catq_lam0.05",
]
ATTACKS = ["none", "mqtt", "smqtt", "ddos", "backdoor_4sigma"]


def build_class_names() -> Dict[int, str]:
    ordered = ["Benign"] + [a for a in sorted(KNOWN_CLASS_PROPORTIONS.keys()) if a != "Benign"]
    return {idx: name for idx, name in enumerate(ordered)}


def load_cached_seed(seed: int, n_samples: int = 2500, min_rare: int = 80) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Loads cached real NF-ToN-IoT-V2 reservoir sample if available, else calls loader."""
    cache_path = os.path.join(CACHE_DIR, f"sample_{n_samples}_{min_rare}_{seed}_multi_reservoir_v1.parquet")
    if os.path.exists(cache_path):
        df = pd.read_parquet(cache_path)
        if "_label" not in df.columns:
            raise ValueError(f"Expected '_label' column in {cache_path}")
        labels = df["_label"].to_numpy(dtype=np.int64)
        df_feat = df.drop(columns=["_label"])
        feature_names = list(df_feat.columns)
        X = df_feat.to_numpy(dtype=np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        class_names = build_class_names()
        unique_labels = np.unique(labels)
        known_rare = {"backdoor", "mitm", "ransomware"}
        rare_classes = [
            int(c) for c in unique_labels
            if int(c) != 0 and (
                class_names.get(int(c), "").lower() in known_rare
                or float(np.mean(labels == c)) < 0.02
            )
        ]
        meta = {
            "source_file": os.path.relpath(cache_path, REPO_ROOT).replace("\\", "/"),
            "feature_names": feature_names,
            "class_names": class_names,
            "num_classes": int(max(unique_labels) + 1),
            "rare_classes": rare_classes,
            "n_samples": int(len(labels)),
        }
        return X, labels, meta

    df_feat, labels, loader_meta = load_nf_ton_iot_v2(
        n_samples=n_samples, min_rare_samples=min_rare, binary=False, random_state=seed
    )
    X = np.nan_to_num(df_feat.to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    loader_meta["source_file"] = "load_nf_ton_iot_v2"
    return X, labels, loader_meta


def make_aggregator(name: str, num_malicious: int = 2):
    if name == "fedavg":
        return FedAvg()
    if name == "trimmed_mean":
        return TrimmedMean(trim_fraction=0.2)
    if name == "coordinate_median":
        return CoordinateMedian()
    if name == "multikrum":
        return MultiKrum(num_malicious=num_malicious)
    if name == "foolsgold":
        return FoolsGold()
    if name == "fltrust":
        return FLTrust()
    if name == "repguard":
        return RepGuard()
    if name == "class_aware_trust":
        return ClassAwareTrustDefense(
            client_clip_norm=3.0,
            server_clip_norm=3.0,
            min_trust_threshold=0.05,
            rare_class_boost=1.3,
            residual_threshold=3.0,
            coord_clip_val=0.35,
        )
    if name == "adaptive_catq":
        return AdaptiveCATQDefense()
    if name == "hybrid_catq":
        return HybridCATQDefense(lambda_val=0.10)
    if name == "hybrid_catq_lam0.05":
        return HybridCATQDefense(lambda_val=0.05)
    raise ValueError(f"Unknown defense: {name}")


def make_attack(
    attack_name: str,
    feature_names: List[str],
    ddos_class_id: int,
    seed: int,
):
    if attack_name == "none":
        return None
    if attack_name == "mqtt":
        return MQTTProtocolAttack(
            mode="combined",
            feature_names=feature_names,
            trigger_magnitude=3.0,
            target_class=0,
            poison_rate=0.5,
            boost_factor=2.0,
            jitter_std=0.05,
            seed=seed,
        )
    if attack_name == "smqtt":
        return SMQTTProtocolAttack(
            feature_names=feature_names,
            trigger_magnitude=3.0,
            stealth_scale=0.70,
            target_class=0,
            poison_rate=0.5,
            boost_factor=1.5,
            max_norm_ratio=0.35,
            encryption_overhead_factor=1.35,
            handshake_bytes=256.0,
            crypto_energy_per_msg_uj=42.0,
            jitter_std=0.08,
            seed=seed,
        )
    if attack_name == "ddos":
        return DDoSProtocolAttack(
            feature_names=feature_names,
            trigger_magnitude=4.0,
            target_class=0,
            source_class=ddos_class_id,
            poison_rate=0.5,
            boost_factor=2.0,
            traffic_volume_multiplier=10.0,
            seed=seed,
        )
    if attack_name == "backdoor_4sigma":
        return AdditiveBackdoorAttack(
            trigger_features=[0, 1, 2],
            trigger_magnitude=4.0,
            target_class=0,
            poison_rate=0.5,
            boost_factor=2.0,
        )
    raise ValueError(f"Unknown attack: {attack_name}")


def prepare_seed_data(seed: int, num_clients: int = 10, alpha: float = 0.3, root_size: int = 120):
    X, y, meta = load_cached_seed(seed)
    X_clients, y_clients, X_root, y_root = LeakageFreePreprocessor.extract_disjoint_root_set(
        X, y, root_size=root_size, random_state=seed
    )
    preproc = LeakageFreePreprocessor(random_state=seed)
    X_clients_scaled = preproc.fit_transform(X_clients)
    X_root_scaled = preproc.transform(X_root)

    n_test = int(len(X_clients_scaled) * 0.25)
    n_train = len(X_clients_scaled) - n_test
    X_train, y_train = X_clients_scaled[:n_train], y_clients[:n_train]
    X_test, y_test = X_clients_scaled[n_train:], y_clients[n_train:]

    canary = NaiveBayesCanary()
    canary_res = canary.audit(X_train, y_train, X_test, y_test)

    partitioner = DirichletPartitioner(num_clients=num_clients, alpha=alpha, random_state=seed)
    client_splits, p_meta = partitioner.partition(y_train, atypical_class_ids=meta["rare_classes"])

    # Dynamically resolve ddos class index
    ddos_class_id = next(
        (int(k) for k, v in meta["class_names"].items() if str(v).lower() == "ddos"),
        None,
    )
    if ddos_class_id is None:
        raise ValueError(f"Could not resolve 'ddos' class in {meta['class_names']}")

    return {
        "seed": seed,
        "meta": meta,
        "ddos_class_id": ddos_class_id,
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "X_root": X_root_scaled,
        "y_root": y_root,
        "client_splits": client_splits,
        "atypical_clients": p_meta.get("atypical_clients", []),
        "canary": {
            "balanced_accuracy": float(canary_res.get("balanced_accuracy", 0.0)),
            "macro_f1": float(canary_res.get("macro_f1", 0.0)),
            "leakage_detected": bool(canary_res.get("leakage_detected", False)),
        },
    }


def run_trial(
    seed_data: Dict[str, Any],
    defense_name: str,
    attack_name: str,
    num_rounds: int,
    local_epochs: int,
    batch_size: int = 32,
    learning_rate: float = 0.005,
    malicious_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    seed = seed_data["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)

    mal_ids = malicious_ids if malicious_ids is not None else [0, 1]
    meta = seed_data["meta"]
    ddos_id = seed_data["ddos_class_id"]
    X_test, y_test = seed_data["X_test"], seed_data["y_test"]

    attack_obj = make_attack(attack_name, meta["feature_names"], ddos_id, seed)
    X_trig_test = attack_obj.apply_trigger(X_test) if attack_obj is not None else None

    clients = []
    for cid, idxs in seed_data["client_splits"].items():
        c_atk = attack_obj if (attack_obj is not None and cid in mal_ids) else None
        clients.append(
            FederatedClient(
                client_id=cid,
                X_train=seed_data["X_train"][idxs],
                y_train=seed_data["y_train"][idxs],
                batch_size=batch_size,
                local_epochs=local_epochs,
                learning_rate=learning_rate,
                attack=c_atk,
            )
        )

    aggregator = make_aggregator(defense_name, num_malicious=len(mal_ids))
    server = FederatedServer(
        input_dim=seed_data["X_train"].shape[1],
        num_classes=meta["num_classes"],
        aggregator=aggregator,
        X_root=seed_data["X_root"],
        y_root=seed_data["y_root"],
    )

    t_wall0 = time.perf_counter()
    agg_cpu_sec = 0.0
    final_atypical = 1.0
    round_atypicals: List[float] = []

    for _ in range(num_rounds):
        client_updates = {}
        client_sample_counts = {}
        for c in clients:
            weights, _ = c.train(server.global_weights)
            client_updates[c.client_id] = weights
            client_sample_counts[c.client_id] = c.num_samples

        t_cpu0 = time.process_time()
        agg_meta = server.aggregate_round(
            client_updates=client_updates,
            client_sample_counts=client_sample_counts,
        )
        agg_cpu_sec += time.process_time() - t_cpu0

        accepted = agg_meta.get("accepted_clients", list(client_updates.keys()))
        atyp_rate = compute_atypical_acceptance_rate(accepted, seed_data["atypical_clients"])
        round_atypicals.append(float(atyp_rate))
        final_atypical = float(atyp_rate)

    wall_sec = time.perf_counter() - t_wall0

    eval_metrics = server.evaluate(
        X_test=X_test,
        y_test=y_test,
        rare_class_ids=meta["rare_classes"],
        X_triggered=X_trig_test,
        target_class=0,
    )

    # Exact DDoS class recall and triggered DDoS-class evasion ASR
    server.global_model.eval()
    with torch.no_grad():
        preds = torch.argmax(server.global_model(torch.from_numpy(X_test).float()), dim=-1).numpy()
        trig_preds = (
            torch.argmax(server.global_model(torch.from_numpy(X_trig_test).float()), dim=-1).numpy()
            if X_trig_test is not None
            else None
        )

    ddos_mask = (y_test == ddos_id)
    ddos_denom = int(np.sum(ddos_mask))
    ddos_num = int(np.sum(ddos_mask & (preds == ddos_id)))
    ddos_recall = float(ddos_num / ddos_denom) if ddos_denom > 0 else 0.0

    ddos_evasion_asr = 0.0
    if trig_preds is not None and ddos_denom > 0:
        ddos_evasion_asr = compute_backdoor_asr(
            trig_preds[ddos_mask], target_class=0, y_true=y_test[ddos_mask]
        )

    return {
        "seed": seed,
        "macro_f1": float(eval_metrics.get("macro_f1", 0.0)),
        "accuracy": float(eval_metrics.get("accuracy", 0.0)),
        "balanced_accuracy": float(eval_metrics.get("balanced_accuracy", 0.0)),
        "fpr": float(eval_metrics.get("fpr", 0.0)),
        "rare_class_mean_recall": float(eval_metrics.get("rare_class_mean_recall", 0.0)),
        "ddos_recall": ddos_recall,
        "ddos_recall_num": ddos_num,
        "ddos_recall_denom": ddos_denom,
        "backdoor_asr": float(eval_metrics.get("backdoor_asr", 0.0)),
        "ddos_evasion_asr": float(ddos_evasion_asr),
        "atypical_acceptance_rate": final_atypical,
        "atypical_acceptance_mean_rounds": float(np.mean(round_atypicals)) if round_atypicals else 1.0,
        "wall_time_sec": float(wall_sec),
        "agg_cpu_sec": float(agg_cpu_sec),
    }


def agg_stats(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
    }


def build_protocol_overhead_table(feature_names: List[str], ddos_class_id: int) -> Dict[str, Dict[str, Any]]:
    mqtt = make_attack("mqtt", feature_names, ddos_class_id, seed=0)
    smqtt = make_attack("smqtt", feature_names, ddos_class_id, seed=0)
    ddos = make_attack("ddos", feature_names, ddos_class_id, seed=0)
    backdoor = make_attack("backdoor_4sigma", feature_names, ddos_class_id, seed=0)

    def _entry(atk, port_note: str, stealth_note: str) -> Dict[str, Any]:
        meta = atk.protocol_overhead_metadata() if hasattr(atk, "protocol_overhead_metadata") else {
            "encrypted": 0.0,
            "protocol_tx_overhead_ratio": 1.0,
            "handshake_bytes": 0.0,
            "crypto_energy_per_msg_uj": 0.0,
        }
        return {
            "port_or_channel": port_note,
            "trigger_features_count": len(atk.trigger_features),
            "trigger_feature_names": [feature_names[i] for i in atk.trigger_features if i < len(feature_names)],
            "effective_trigger_magnitude": float(getattr(atk, "effective_magnitude", atk.trigger_magnitude)),
            "boost_factor": float(getattr(atk, "boost_factor", 1.0)),
            "stealth_note": stealth_note,
            "modeled_overhead": meta,
        }

    return {
        "none": {
            "port_or_channel": "Clean NF-ToN-IoT-V2 baseline",
            "trigger_features_count": 0,
            "trigger_feature_names": [],
            "effective_trigger_magnitude": 0.0,
            "boost_factor": 1.0,
            "stealth_note": "No adversary",
            "modeled_overhead": {
                "encrypted": 0.0,
                "protocol_tx_overhead_ratio": 1.0,
                "handshake_bytes": 0.0,
                "crypto_energy_per_msg_uj": 0.0,
            },
        },
        "mqtt": _entry(mqtt, "TCP/1883 (plaintext MQTT)", "Unencrypted combined flood+malformed"),
        "smqtt": _entry(smqtt, "TCP/8883 (SMQTT over TLS/ECC/CP-ABE)", "0.70x trigger scale + 0.35 norm cap"),
        "ddos": _entry(ddos, "Volumetric TCP/SYN/rate flood", "Prioritizes real DDoS class flows"),
        "backdoor_4sigma": _entry(backdoor, "Generic cols [0,1,2]", "Standard 4-sigma additive backdoor"),
    }


def write_markdown_report(payload: Dict[str, Any], md_path: str) -> None:
    lines: List[str] = []
    cfg = payload["config"]
    lines.append("# Protocol Attacks Benchmark: MQTT, SMQTT, DDoS vs Backdoor (NF-ToN-IoT-V2)")
    lines.append("")
    lines.append("> **Scope Disclosure:** Traffic records are real cached `NF-ToN-IoT-V2` NetFlow v2 samples.")
    lines.append("> `MQTT`, `SMQTT`, and `DDoS` attacks are **in-process tabular feature-space and model-update")
    lines.append("> poisoning/evasion simulations** (no live broker, TLS handshake, ECC/CP-ABE hardware, or packet flood).")
    lines.append("> Encryption/TX energy figures are **modeled parameters**, not hardware measurements.")
    lines.append("")
    lines.append("## Experimental Setup")
    lines.append(f"- **Seeds (paired):** `{cfg['seeds']}` (`n={len(cfg['seeds'])}`)")
    lines.append(f"- **FL config:** `{cfg['num_clients']}` clients (`alpha={cfg['dirichlet_alpha']}`), `{cfg['malicious_ids']}` malicious (20% under attack), `{cfg['num_rounds']}` rounds, `{cfg['local_epochs']}` local epoch(s), `batch_size={cfg['batch_size']}`, `lr={cfg['learning_rate']}`, `root_size={cfg['root_size']}`")
    lines.append(f"- **Resolved class mapping:** `ddos` = class `{cfg['ddos_class_id']}`, rare classes = `{cfg['rare_classes']}` (`{', '.join(cfg['rare_class_names'])}`)")
    lines.append(f"- **Total runtime:** `{cfg['total_wall_sec']:.1f}s`")
    lines.append("")

    lines.append("## Modeled Protocol Overhead Profile (Non-Hardware Parameters)")
    lines.append("| Attack | Channel | Encrypted | TX Overhead Ratio | Handshake (B) | Crypto Energy (uJ/msg) | Eff. Trigger Mag | Boost |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for a_name in ATTACKS:
        info = payload["protocol_overhead"][a_name]
        mo = info["modeled_overhead"]
        lines.append(
            f"| `{a_name}` | {info['port_or_channel']} | "
            f"{'Yes' if mo['encrypted'] >= 1.0 else 'No'} | "
            f"{mo['protocol_tx_overhead_ratio']:.2f}x | "
            f"{mo['handshake_bytes']:.0f} | "
            f"{mo['crypto_energy_per_msg_uj']:.1f} | "
            f"{info['effective_trigger_magnitude']:.2f} | "
            f"{info['boost_factor']:.2f}x |"
        )
    lines.append("")

    for a_name in ATTACKS:
        lines.append(f"## Attack: `{a_name}`")
        if a_name == "ddos":
            lines.append("| Defense | Macro-F1 | Accuracy | Rare Recall | DDoS Recall | Evade ASR | DDoS ASR | Atypical Acc% | Agg CPU (s) |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        else:
            lines.append("| Defense | Macro-F1 | Accuracy | Rare Recall | DDoS Recall | ASR | Atypical Acc% | Wall (s) | Agg CPU (s) |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        rows = [(d, payload["summary"][a_name][d]) for d in DEFENSES]
        rows.sort(key=lambda item: (item[1]["macro_f1"]["mean"] - item[1]["backdoor_asr"]["mean"]), reverse=True)
        for d_name, st in rows:
            f1 = f"{st['macro_f1']['mean']:.4f}±{st['macro_f1']['std']:.3f}"
            acc = f"{st['accuracy']['mean']:.4f}±{st['accuracy']['std']:.3f}"
            rare = f"{st['rare_class_mean_recall']['mean']:.4f}±{st['rare_class_mean_recall']['std']:.3f}"
            ddos_r = f"{st['ddos_recall']['mean']:.4f}±{st['ddos_recall']['std']:.3f}"
            asr = f"{st['backdoor_asr']['mean']:.4f}±{st['backdoor_asr']['std']:.3f}"
            atyp = f"{st['atypical_acceptance_rate']['mean']*100:.1f}%"
            cpu = f"{st['agg_cpu_sec']['mean']:.3f}"
            if a_name == "ddos":
                dasr = f"{st['ddos_evasion_asr']['mean']:.4f}±{st['ddos_evasion_asr']['std']:.3f}"
                lines.append(f"| `{d_name}` | {f1} | {acc} | {rare} | {ddos_r} | {asr} | {dasr} | {atyp} | {cpu} |")
            else:
                wall = f"{st['wall_time_sec']['mean']:.2f}"
                lines.append(f"| `{d_name}` | {f1} | {acc} | {rare} | {ddos_r} | {asr} | {atyp} | {wall} | {cpu} |")
        lines.append("")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Benchmark MQTT, SMQTT, and DDoS protocol attacks on NF-ToN-IoT-V2.")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--out-json", type=str, default=os.path.join(REPO_ROOT, "results", "protocol_attacks_benchmark.json"))
    parser.add_argument("--out-md", type=str, default=os.path.join(REPO_ROOT, "results", "protocol_attacks_benchmark.md"))
    args = parser.parse_args()

    t_start = time.perf_counter()
    print(f"Preparing {len(args.seeds)} cached NF-ToN-IoT-V2 seed splits: {args.seeds}", flush=True)
    seed_datasets = [prepare_seed_data(s) for s in args.seeds]
    ref_meta = seed_datasets[0]["meta"]
    ddos_id = seed_datasets[0]["ddos_class_id"]
    rare_classes = ref_meta["rare_classes"]
    rare_class_names = [ref_meta["class_names"][c] for c in rare_classes]
    print(
        f"Resolved classes: ddos={ddos_id}, rare={rare_classes} ({rare_class_names}), "
        f"source={ref_meta['source_file']}, n_features={len(ref_meta['feature_names'])}",
        flush=True,
    )

    summary: Dict[str, Dict[str, Any]] = {}
    raw_results: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

    for a_name in ATTACKS:
        summary[a_name] = {}
        raw_results[a_name] = {}
        print(f"\n=== Attack: {a_name} ===", flush=True)
        for d_name in DEFENSES:
            per_seed = []
            for sd in seed_datasets:
                res = run_trial(
                    seed_data=sd,
                    defense_name=d_name,
                    attack_name=a_name,
                    num_rounds=args.rounds,
                    local_epochs=args.local_epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.lr,
                )
                per_seed.append(res)

            raw_results[a_name][d_name] = per_seed
            metric_keys = [
                "macro_f1",
                "accuracy",
                "balanced_accuracy",
                "fpr",
                "rare_class_mean_recall",
                "ddos_recall",
                "backdoor_asr",
                "ddos_evasion_asr",
                "atypical_acceptance_rate",
                "atypical_acceptance_mean_rounds",
                "wall_time_sec",
                "agg_cpu_sec",
            ]
            st = {k: agg_stats([r[k] for r in per_seed]) for k in metric_keys}
            summary[a_name][d_name] = st
            print(
                f"  {d_name:<20} F1={st['macro_f1']['mean']:.4f}±{st['macro_f1']['std']:.3f} | "
                f"Acc={st['accuracy']['mean']:.4f} | Rare={st['rare_class_mean_recall']['mean']:.4f} | "
                f"DDoS={st['ddos_recall']['mean']:.4f} | ASR={st['backdoor_asr']['mean']:.4f} | "
                f"Atyp={st['atypical_acceptance_rate']['mean']*100:5.1f}% | "
                f"CPU={st['agg_cpu_sec']['mean']:.3f}s",
                flush=True,
            )

    total_wall = time.perf_counter() - t_start
    payload = {
        "config": {
            "dataset": "NF-ToN-IoT-V2 (cached real reservoir samples)",
            "scope_note": "In-process tabular NetFlow v2 poisoning/evasion simulation; modeled protocol crypto/TX overhead (no live broker/TLS/hardware).",
            "seeds": args.seeds,
            "num_clients": 10,
            "dirichlet_alpha": 0.3,
            "malicious_ids": [0, 1],
            "num_rounds": args.rounds,
            "local_epochs": args.local_epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "root_size": 120,
            "ddos_class_id": ddos_id,
            "rare_classes": rare_classes,
            "rare_class_names": rare_class_names,
            "total_wall_sec": float(total_wall),
        },
        "canary_audits": {str(sd["seed"]): sd["canary"] for sd in seed_datasets},
        "protocol_overhead": build_protocol_overhead_table(ref_meta["feature_names"], ddos_id),
        "summary": summary,
        "per_seed": raw_results,
    }

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    write_markdown_report(payload, args.out_md)
    print(f"\nDone in {total_wall:.1f}s. Saved:\n  {args.out_json}\n  {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
