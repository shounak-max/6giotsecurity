"""
Federated Simulation Orchestrator.
Runs multi-round federated experiments with telemetry and metrics tracking.
"""

from typing import Any, Dict, List, Optional, Tuple
import importlib
import inspect
import time
import numpy as np

from fl_ids.attacks.base import BaseAttack

from fl_ids.federation.client import FederatedClient
from fl_ids.federation.server import FederatedServer
from fl_ids.utils.metrics import compute_atypical_acceptance_rate


def _resolve_optional_fn(module_name: str, fn_name: str):
    """Resolves a callable from a sibling module if present."""
    mod = importlib.import_module(module_name)
    return getattr(mod, fn_name, None)


def _is_scalar_number(val: Any) -> bool:
    """Returns True for numeric scalars excluding booleans."""
    return isinstance(val, (int, float, np.floating, np.integer)) and not isinstance(val, bool)


def _filter_callable_kwargs(fn: Any, candidate_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Filters candidate kwargs to parameters explicitly accepted by fn."""
    params = inspect.signature(fn).parameters
    return {
        k: v
        for k, v in candidate_kwargs.items()
        if k in params and v is not None
    }


def _aggregate_dict_series(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregates numeric and boolean fields across per-round telemetry dictionaries."""
    if not records:
        return {}

    numeric_series: Dict[str, List[float]] = {}
    bool_series: Dict[str, List[bool]] = {}
    last_strings: Dict[str, str] = {}

    for rec in records:
        for k, v in rec.items():
            if isinstance(v, bool):
                bool_series.setdefault(k, []).append(v)
            elif _is_scalar_number(v) and np.isfinite(float(v)):
                numeric_series.setdefault(k, []).append(float(v))
            elif isinstance(v, str):
                last_strings[k] = v

    summary: Dict[str, Any] = {}
    for k, vals in numeric_series.items():
        summary[f"mean_{k}"] = float(np.mean(vals))
        summary[f"final_{k}"] = float(vals[-1])
        summary[f"min_{k}"] = float(np.min(vals))
        summary[f"max_{k}"] = float(np.max(vals))
    for k, vals in bool_series.items():
        summary[f"rate_{k}"] = float(np.mean(vals))
        summary[f"final_{k}"] = bool(vals[-1])
    for k, s in last_strings.items():
        summary[k] = s
    return summary


def _fallback_malicious_detection(
    y_malicious_true_ids: List[int],
    flagged_or_rejected_ids: List[int],
    all_client_ids: List[int],
) -> Dict[str, float]:
    """Computes binary malicious client detection metrics when metrics helper is unavailable."""
    mal_set = set(y_malicious_true_ids)
    det_set = set(flagged_or_rejected_ids)
    all_set = set(all_client_ids)
    ben_set = all_set - mal_set

    tp = len(mal_set & det_set)
    fp = len(ben_set & det_set)
    fn = len(mal_set - det_set)
    tn = len(ben_set - det_set)

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "fnr": fnr,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
    }


def _extract_anomaly_scores(
    agg_meta: Dict[str, Any],
    all_client_ids: List[int],
) -> Optional[Dict[int, float]]:
    """Extracts per-client anomaly scores (higher means more suspicious) from aggregator metadata."""
    if isinstance(agg_meta.get("anomaly_scores"), dict):
        return {int(k): float(v) for k, v in agg_meta["anomaly_scores"].items()}

    trust_scores = agg_meta.get("trust_scores")
    if isinstance(trust_scores, dict) and trust_scores:
        return {
            int(cid): 1.0 - float(trust_scores.get(cid, 0.0))
            for cid in all_client_ids
            if cid in trust_scores
        }

    diagnostics = agg_meta.get("diagnostics")
    if isinstance(diagnostics, dict) and diagnostics:
        scores: Dict[int, float] = {}
        for cid in all_client_ids:
            entry = diagnostics.get(cid)
            if isinstance(entry, dict):
                if "anomaly_score" in entry:
                    scores[int(cid)] = float(entry["anomaly_score"])
                elif "trust_score" in entry:
                    scores[int(cid)] = 1.0 - float(entry["trust_score"])
        if scores:
            return scores
    return None


class FederatedSimulator:
    """Orchestrates rounds of federated training, cohort attacks, aggregation, and telemetry."""

    def __init__(
        self,
        server: FederatedServer,
        clients: List[FederatedClient],
        X_test: np.ndarray,
        y_test: np.ndarray,
        X_triggered_test: Optional[np.ndarray] = None,
        atypical_client_ids: Optional[List[int]] = None,
        rare_class_ids: Optional[List[int]] = None,
        backdoor_target_class: int = 0,
        malicious_client_ids: Optional[List[int]] = None,
        enable_6g_profiling: bool = False,
        edge_profile_config: Optional[Dict[str, Any]] = None,
        enable_privacy_probe: bool = False,
        privacy_probe_config: Optional[Dict[str, Any]] = None,
        include_extended_metrics: bool = False,
        baseline_metrics: Optional[Dict[str, Any]] = None,
        unavailable_client_ids: Optional[List[int]] = None,
        pass_atypical_oracle_to_server: bool = False,
    ):
        self.server = server
        self.clients = clients
        self.X_test = X_test
        self.y_test = y_test
        self.X_triggered_test = X_triggered_test
        self.atypical_client_ids = atypical_client_ids if atypical_client_ids is not None else []
        self.rare_class_ids = rare_class_ids
        self.backdoor_target_class = backdoor_target_class

        if malicious_client_ids is not None:
            self.malicious_client_ids = sorted(set(int(cid) for cid in malicious_client_ids))
        else:
            self.malicious_client_ids = sorted(
                c.client_id for c in clients if c.attack is not None
            )

        self.enable_6g_profiling = bool(enable_6g_profiling or (edge_profile_config is not None))
        self.edge_profile_config = dict(edge_profile_config or {})
        self.enable_privacy_probe = bool(enable_privacy_probe or (privacy_probe_config is not None))
        self.privacy_probe_config = dict(privacy_probe_config or {})
        self.include_extended_metrics = bool(include_extended_metrics)
        self.baseline_metrics = dict(baseline_metrics) if baseline_metrics is not None else None
        self.pass_atypical_oracle_to_server = bool(pass_atypical_oracle_to_server)

        client_ids = {int(client.client_id) for client in clients}
        self.unavailable_client_ids = set(int(cid) for cid in (unavailable_client_ids or []))
        unknown_ids = self.unavailable_client_ids - client_ids
        if unknown_ids:
            raise ValueError(f"Unavailable client IDs are not in the simulator: {sorted(unknown_ids)}")
        if self.unavailable_client_ids == client_ids and client_ids:
            raise ValueError("At least one client must remain available for aggregation.")

        self.history: List[Dict[str, Any]] = []

    def _coordinate_cohort_attacks(
        self,
        client_updates: Dict[int, Dict[str, np.ndarray]],
        round_idx: int,
    ) -> Dict[int, Dict[str, np.ndarray]]:
        """Applies optional round-level cohort attacks (ALIE, IPM, Min-Max, Min-Sum, Sybil)."""
        malicious_set = set(self.malicious_client_ids) | {
            c.client_id for c in self.clients if c.attack is not None
        }
        benign_updates = {
            cid: w for cid, w in client_updates.items() if cid not in malicious_set
        }

        cohort_groups: Dict[type, List[FederatedClient]] = {}
        for client in self.clients:
            atk = client.attack
            if atk is None:
                continue
            if type(atk).supports_cohort_poisoning is not BaseAttack.supports_cohort_poisoning:
                is_cohort = bool(atk.supports_cohort_poisoning())
            else:
                is_cohort = type(atk).poison_cohort is not BaseAttack.poison_cohort
            if is_cohort:
                cohort_groups.setdefault(type(atk), []).append(client)

        if not cohort_groups:
            return client_updates

        for _, group_clients in cohort_groups.items():
            group_mal_updates = {c.client_id: client_updates[c.client_id] for c in group_clients}
            rep_attack = group_clients[0].attack
            if hasattr(rep_attack, "set_round"):
                rep_attack.set_round(int(round_idx))
            poisoned_cohort = rep_attack.poison_cohort(
                malicious_updates=group_mal_updates,
                benign_updates=benign_updates,
                global_weights=self.server.global_weights,
                round_idx=int(round_idx),
            )
            if isinstance(poisoned_cohort, dict):
                for cid in group_mal_updates:
                    if cid in poisoned_cohort:
                        client_updates[cid] = poisoned_cohort[cid]

        return client_updates

    def _compute_detection_telemetry(
        self,
        agg_meta: Dict[str, Any],
        all_client_ids: List[int],
    ) -> Dict[str, float]:
        """Computes malicious client detection precision, recall, F1, FPR, FNR, and AUROC."""
        rejected = set(agg_meta.get("rejected_clients", []))
        pardoned = set(agg_meta.get("pardoned_clients", []))
        flagged_only = set(agg_meta.get("flagged_clients", [])) - pardoned
        detected_ids = sorted(rejected | flagged_only)
        anomaly_scores = _extract_anomaly_scores(agg_meta, all_client_ids)

        det_fn = _resolve_optional_fn("fl_ids.utils.metrics", "compute_malicious_detection_metrics")
        if callable(det_fn):
            res = det_fn(
                y_malicious_true_ids=self.malicious_client_ids,
                flagged_or_rejected_ids=detected_ids,
                all_client_ids=all_client_ids,
                anomaly_scores=anomaly_scores,
            )
            return {k: float(v) for k, v in res.items() if isinstance(v, (int, float, np.floating, np.integer))}

        return _fallback_malicious_detection(
            y_malicious_true_ids=self.malicious_client_ids,
            flagged_or_rejected_ids=detected_ids,
            all_client_ids=all_client_ids,
        )

    def _compute_6g_edge_telemetry(
        self,
        local_telemetry: List[Dict[str, Any]],
        client_sample_counts: Dict[int, int],
    ) -> Dict[str, Any]:
        """Computes 6G slice latency and energy telemetry using fl_ids.edge.profiler."""
        slice_fn = _resolve_optional_fn("fl_ids.edge.profiler", "estimate_6g_slice_metrics")
        energy_fn = _resolve_optional_fn("fl_ids.edge.profiler", "estimate_energy_mj")
        if not callable(slice_fn) or not callable(energy_fn):
            raise ImportError(
                "6G edge profiling requested, but estimate_6g_slice_metrics/estimate_energy_mj "
                "were not found in fl_ids.edge.profiler."
            )

        uncompressed_payload_bytes = self.server.get_model_payload_bytes()
        payload_list = [int(t.get("payload_bytes", 0)) for t in local_telemetry if t.get("payload_bytes", 0) > 0]
        avg_payload_bytes = int(round(np.mean(payload_list))) if payload_list else uncompressed_payload_bytes
        slice_type = str(self.edge_profile_config.get("slice_type", "URLLC"))
        snr_db = float(self.edge_profile_config.get("snr_db", 20.0))
        ris_enabled = bool(self.edge_profile_config.get("ris_enabled", True))
        ris_elements = int(self.edge_profile_config.get("ris_elements", 64)) if ris_enabled else 0
        batch_size = int(self.edge_profile_config.get("batch_size", 1))

        forward_flops = self.server.estimate_model_flops()
        avg_samples = float(np.mean(list(client_sample_counts.values()))) if client_sample_counts else 1.0
        avg_epochs = float(np.mean([c.local_epochs for c in self.clients])) if self.clients else 1.0
        energy_samples = max(1, int(round(avg_samples)))
        energy_epochs = max(1, int(round(avg_epochs)))
        # Local training uses ~3x forward FLOPs per sample per epoch (forward + backward + update)
        round_flops_per_client = int(
            round(3.0 * forward_flops * energy_samples * energy_epochs)
        )

        slice_candidate_kwargs: Dict[str, Any] = {
            "payload_bytes": avg_payload_bytes,
            "slice_type": slice_type,
            "snr_db": snr_db,
            "ris_elements": ris_elements,
            "ris_enabled": ris_enabled,
            "bandwidth_mbps": self.edge_profile_config.get("bandwidth_mbps"),
            "latency_budget_ms": self.edge_profile_config.get("latency_budget_ms"),
            "batch_size": batch_size,
        }
        slice_metrics = slice_fn(**_filter_callable_kwargs(slice_fn, slice_candidate_kwargs))

        energy_candidate_kwargs: Dict[str, Any] = {
            "flops": forward_flops,
            "payload_bytes": avg_payload_bytes,
            "slice_type": slice_type,
            "snr_db": snr_db,
            "ris_elements": ris_elements,
            "ris_enabled": ris_enabled,
            "local_epochs": energy_epochs,
            "samples_per_client": energy_samples,
        }
        energy_res = energy_fn(**_filter_callable_kwargs(energy_fn, energy_candidate_kwargs))

        combined: Dict[str, Any] = {
            "slice_type": slice_type,
            "ris_enabled": ris_enabled,
            "ris_elements": ris_elements,
            "avg_payload_bytes": avg_payload_bytes,
            "uncompressed_payload_bytes": uncompressed_payload_bytes,
            "compression_ratio": float(avg_payload_bytes / uncompressed_payload_bytes) if uncompressed_payload_bytes > 0 else 1.0,
            "round_flops_per_client": round_flops_per_client,
        }
        if isinstance(slice_metrics, dict):
            combined.update(slice_metrics)
        if isinstance(energy_res, dict):
            combined.update(energy_res)
        elif _is_scalar_number(energy_res):
            combined["energy_mj"] = float(energy_res)
        return combined

    def _prepare_privacy_probe_inputs(
        self,
        client_updates: Dict[int, Dict[str, np.ndarray]],
        pre_agg_global_weights: Dict[str, np.ndarray],
    ) -> Optional[Tuple[FederatedClient, np.ndarray, np.ndarray]]:
        """Captures a clean client update delta and single-sample reference gradient before aggregation."""
        malicious_set = set(self.malicious_client_ids)
        probe_client = next(
            (c for c in self.clients if c.client_id not in malicious_set and len(c.X_train) > 0),
            None,
        )
        if probe_client is None:
            probe_client = next((c for c in self.clients if len(c.X_train) > 0), None)
        if probe_client is None:
            return None

        upd = client_updates.get(probe_client.client_id)
        if upd is None:
            return None

        delta_parts = [
            (upd[k] - pre_agg_global_weights[k]).flatten()
            for k in pre_agg_global_weights
            if isinstance(pre_agg_global_weights[k], np.ndarray)
            and np.issubdtype(pre_agg_global_weights[k].dtype, np.floating)
            and k in upd
        ]
        if not delta_parts:
            return None

        client_delta = np.concatenate(delta_parts)
        ref_grad = self.server.compute_sample_gradient(
            probe_client.X_train[:1], probe_client.y_train[:1]
        )
        return probe_client, client_delta, ref_grad

    def _compute_privacy_telemetry(
        self,
        probe_client: FederatedClient,
        client_delta: np.ndarray,
        ref_grad: np.ndarray,
    ) -> Dict[str, Any]:
        """Evaluates gradient cosine leakage and membership inference advantage."""
        priv_fn = _resolve_optional_fn("fl_ids.utils.metrics", "compute_privacy_leakage_metrics")
        if not callable(priv_fn):
            raise ImportError(
                "Privacy leakage probing requested, but compute_privacy_leakage_metrics "
                "was not found in fl_ids.utils.metrics."
            )

        sample_count = int(self.privacy_probe_config.get("sample_count", 32))
        n_mem = min(sample_count, len(probe_client.X_train))
        n_nonmem = min(sample_count, len(self.X_test))

        member_losses = (
            self.server.compute_sample_losses(
                probe_client.X_train[:n_mem], probe_client.y_train[:n_mem]
            )
            if n_mem > 0
            else None
        )
        nonmember_losses = (
            self.server.compute_sample_losses(
                self.X_test[:n_nonmem], self.y_test[:n_nonmem]
            )
            if n_nonmem > 0
            else None
        )

        res = priv_fn(
            client_update_delta=client_delta,
            reference_sample_grad=ref_grad,
            member_losses=member_losses,
            nonmember_losses=nonmember_losses,
        )
        return dict(res) if isinstance(res, dict) else {"leakage_score": float(res)}

    def run_round(
        self,
        round_idx: Optional[int] = None,
        verbose: bool = False,
        total_rounds: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Executes a single federated round and records all extended and 6G telemetry."""
        r = int(round_idx) if round_idx is not None else (len(self.history) + 1)
        round_start = time.time()

        # 1. Local client training
        client_updates: Dict[int, Dict[str, np.ndarray]] = {}
        client_sample_counts: Dict[int, int] = {}
        local_telemetry: List[Dict[str, Any]] = []
        available_clients = [
            client for client in self.clients
            if client.client_id not in self.unavailable_client_ids
        ]

        for client in available_clients:
            weights, tel = client.train(self.server.global_weights, round_idx=r)
            client_updates[client.client_id] = weights
            client_sample_counts[client.client_id] = client.num_samples
            local_telemetry.append(tel)

        # 2. Optional cohort-level attack coordination (ALIE, IPM, Min-Max, Min-Sum, Sybil)
        client_updates = self._coordinate_cohort_attacks(client_updates, round_idx=r)

        # Snapshot privacy probe delta/grad before server mutates global_weights
        privacy_inputs = None
        if self.enable_privacy_probe:
            privacy_inputs = self._prepare_privacy_probe_inputs(
                client_updates=client_updates,
                pre_agg_global_weights=self.server.global_weights,
            )

        # 3. Server aggregation (atypical oracle withheld by default)
        agg_meta = self.server.aggregate_round(
            client_updates=client_updates,
            client_sample_counts=client_sample_counts,
            round_idx=r,
            rare_class_ids=self.rare_class_ids,
            atypical_client_ids=(
                self.atypical_client_ids if self.pass_atypical_oracle_to_server else None
            ),
            scheduled_client_ids=[int(client.client_id) for client in self.clients],
        )

        # 4. Global model evaluation
        test_metrics = self.server.evaluate(
            X_test=self.X_test,
            y_test=self.y_test,
            rare_class_ids=self.rare_class_ids,
            X_triggered=self.X_triggered_test,
            target_class=self.backdoor_target_class,
            include_extended_metrics=self.include_extended_metrics,
        )

        # 5. Atypical client acceptance & malicious detection telemetry
        all_client_ids = [int(client.client_id) for client in self.clients]
        accepted_clients = agg_meta.get("accepted_clients", all_client_ids)
        atypical_acc_rate = compute_atypical_acceptance_rate(
            accepted_client_ids=accepted_clients,
            atypical_client_ids=self.atypical_client_ids,
        )
        accepted_atypical_ids = sorted(
            set(int(cid) for cid in accepted_clients).intersection(
                set(int(cid) for cid in self.atypical_client_ids)
            )
        )
        detection_metrics = self._compute_detection_telemetry(agg_meta, all_client_ids)

        round_duration = time.time() - round_start

        uncompressed_bytes = self.server.get_model_payload_bytes()
        payload_list = [int(t.get("payload_bytes", 0)) for t in local_telemetry if t.get("payload_bytes", 0) > 0]
        avg_payload_bytes = int(round(np.mean(payload_list))) if payload_list else uncompressed_bytes
        comp_methods = [
            str(t["compression"].get("method", "topk"))
            for t in local_telemetry
            if isinstance(t.get("compression"), dict)
        ]

        round_record: Dict[str, Any] = {
            "round": r,
            "duration_sec": float(round_duration),
            "macro_f1": float(test_metrics.get("macro_f1", 0.0)),
            "balanced_accuracy": float(test_metrics.get("balanced_accuracy", 0.0)),
            "accuracy": float(test_metrics.get("accuracy", 0.0)),
            "fpr": float(test_metrics.get("fpr", 0.0)),
            "backdoor_asr": float(test_metrics.get("backdoor_asr", 0.0)),
            "atypical_acceptance_rate": float(atypical_acc_rate),
            "accepted_atypical_count": len(accepted_atypical_ids),
            "accepted_atypical_client_ids": accepted_atypical_ids,
            "rare_class_mean_recall": float(test_metrics.get("rare_class_mean_recall", 0.0)),
            "concentrated_class_recall": float(
                test_metrics.get("recall_class_1", 0.0)
            ),
            "num_accepted": len(accepted_clients),
            "num_rejected": len(agg_meta.get("rejected_clients", [])),
            "num_clients_scheduled": len(self.clients),
            "num_clients_available": len(available_clients),
            "num_clients_unavailable": len(self.unavailable_client_ids),
            "available_client_ids": sorted(
                int(client.client_id) for client in available_clients
            ),
            "unavailable_client_ids": sorted(self.unavailable_client_ids),
            "availability_ratio": (
                float(len(available_clients) / len(self.clients)) if self.clients else 0.0
            ),
            "aggregation_cpu_time_sec": float(agg_meta.get("aggregation_cpu_time_sec", 0.0)),
            "aggregation_wall_time_sec": float(agg_meta.get("aggregation_wall_time_sec", 0.0)),
            "aggregation_process_cpu_time_ns": int(
                agg_meta.get("aggregation_process_cpu_time_ns", 0)
            ),
            "aggregation_wall_time_ns": int(
                agg_meta.get("aggregation_wall_time_ns", 0)
            ),
            "malicious_detection": detection_metrics,
            "compression": {
                "enabled": bool(comp_methods),
                "method": comp_methods[0] if comp_methods else "none",
                "avg_payload_bytes": avg_payload_bytes,
                "uncompressed_payload_bytes": uncompressed_bytes,
                "compression_ratio": float(avg_payload_bytes / uncompressed_bytes) if uncompressed_bytes > 0 else 1.0,
            },
        }
        if (
            isinstance(agg_meta.get("cr_sac"), dict)
            or isinstance(agg_meta.get("facs_fl"), dict)
            or isinstance(agg_meta.get("cag"), dict)
        ):
            det_tel: Dict[str, Any] = {
                "accepted_clients": list(agg_meta.get("accepted_clients", [])),
                "rejected_clients": list(agg_meta.get("rejected_clients", [])),
                "flagged_clients": list(agg_meta.get("flagged_clients", [])),
            }
            if isinstance(agg_meta.get("cr_sac"), dict):
                det_tel["cr_sac"] = dict(agg_meta["cr_sac"])
            if isinstance(agg_meta.get("facs_fl"), dict):
                det_tel["facs_fl"] = dict(agg_meta["facs_fl"])
            if isinstance(agg_meta.get("cag"), dict):
                det_tel["cag"] = dict(agg_meta["cag"])
            round_record["defense_telemetry"] = det_tel
        operation_estimate = agg_meta.get("approximate_aggregation_operation_count")
        if isinstance(operation_estimate, dict) and isinstance(
            operation_estimate.get("count"), (int, float, np.number)
        ):
            round_record["aggregation_operation_count_estimate"] = int(
                operation_estimate["count"]
            )
            round_record["aggregation_operation_count_label"] = str(
                operation_estimate.get(
                    "label", "Approximate aggregation operation count; not measured energy"
                )
            )

        # Wire all scalar and structured extended/calibration/research metrics from test_metrics
        for k, v in test_metrics.items():
            if _is_scalar_number(v):
                round_record.setdefault(k, float(v))
            elif isinstance(v, dict):
                round_record.setdefault(k, v)

        if self.enable_6g_profiling:
            round_record["edge_6g_metrics"] = self._compute_6g_edge_telemetry(
                local_telemetry=local_telemetry,
                client_sample_counts=client_sample_counts,
            )

        if self.enable_privacy_probe and privacy_inputs is not None:
            probe_client, client_delta, ref_grad = privacy_inputs
            round_record["privacy_leakage"] = self._compute_privacy_telemetry(
                probe_client=probe_client,
                client_delta=client_delta,
                ref_grad=ref_grad,
            )

        self.history.append(round_record)

        if verbose:
            denom = f"/{total_rounds:02d}" if total_rounds is not None else ""
            asr_str = f", Backdoor ASR: {round_record['backdoor_asr']:.4f}" if self.X_triggered_test is not None else ""
            print(
                f"Round {r:02d}{denom} [{round_duration:.2f}s] - "
                f"Macro-F1: {round_record['macro_f1']:.4f}, "
                f"Bal Acc: {round_record['balanced_accuracy']:.4f}, "
                f"Rare Recall: {round_record['rare_class_mean_recall']:.4f}, "
                f"Atypical Acc%: {atypical_acc_rate*100:.1f}%"
                f"{asr_str}"
            )

        return round_record

    def run(self, num_rounds: int = 5, verbose: bool = True) -> List[Dict[str, Any]]:
        """
        Executes num_rounds of federated training.
        """
        if verbose:
            print(f"Starting Federated Simulation: {num_rounds} rounds, {len(self.clients)} clients.")

        for r in range(1, num_rounds + 1):
            self.run_round(round_idx=r, verbose=verbose, total_rounds=num_rounds)

        return self.history

    def get_summary(
        self,
        baseline_metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Aggregates multi-round IDS, detection, 6G edge, compression, and privacy telemetry."""
        if not self.history:
            return {
                "num_rounds": 0,
                "total_duration_sec": 0.0,
                "mean_round_duration_sec": 0.0,
                "final_round": {},
                "mean_metrics": {},
                "malicious_detection_summary": {},
                "edge_6g_summary": {},
                "compression_summary": {},
                "privacy_leakage_summary": {},
            }

        durations = [float(rec.get("duration_sec", 0.0)) for rec in self.history]
        scalar_series: Dict[str, List[float]] = {}
        for rec in self.history:
            for k, v in rec.items():
                if k in {"round", "duration_sec"}:
                    continue
                if _is_scalar_number(v) and np.isfinite(float(v)):
                    scalar_series.setdefault(k, []).append(float(v))

        mean_metrics = {k: float(np.mean(vals)) for k, vals in scalar_series.items()}

        det_records = [
            rec["malicious_detection"]
            for rec in self.history
            if isinstance(rec.get("malicious_detection"), dict)
        ]
        edge_records = [
            rec["edge_6g_metrics"]
            for rec in self.history
            if isinstance(rec.get("edge_6g_metrics"), dict)
        ]
        comp_records = [
            rec["compression"]
            for rec in self.history
            if isinstance(rec.get("compression"), dict)
        ]
        priv_records = [
            rec["privacy_leakage"]
            for rec in self.history
            if isinstance(rec.get("privacy_leakage"), dict)
        ]

        summary: Dict[str, Any] = {
            "num_rounds": len(self.history),
            "total_duration_sec": float(np.sum(durations)),
            "mean_round_duration_sec": float(np.mean(durations)),
            "final_round": dict(self.history[-1]),
            "mean_metrics": mean_metrics,
            "malicious_detection_summary": _aggregate_dict_series(det_records),
            "edge_6g_summary": _aggregate_dict_series(edge_records),
            "compression_summary": _aggregate_dict_series(comp_records),
            "privacy_leakage_summary": _aggregate_dict_series(priv_records),
        }

        effective_baseline = baseline_metrics if baseline_metrics is not None else self.baseline_metrics
        if effective_baseline is not None:
            delta_fn = _resolve_optional_fn("fl_ids.utils.metrics", "compute_adversarial_robustness_deltas")
            if callable(delta_fn):
                sig = inspect.signature(delta_fn)
                candidate_args: Dict[str, Any] = {
                    "clean_metrics": effective_baseline,
                    "baseline_metrics": effective_baseline,
                    "attacked_metrics": self.history[-1],
                    "adversarial_metrics": self.history[-1],
                }
                missing_req = [
                    p_name
                    for p_name, p in sig.parameters.items()
                    if p.default is inspect.Parameter.empty
                    and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                    and p_name not in candidate_args
                ]
                if not missing_req:
                    filtered = {k: v for k, v in candidate_args.items() if k in sig.parameters}
                    summary["adversarial_robustness_deltas"] = delta_fn(**filtered)

        return summary

    summarize = get_summary
