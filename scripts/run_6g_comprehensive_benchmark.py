"""
Comprehensive 6G Federated Intrusion Detection Benchmark Runner.

Evaluates 9 aggregation defenses across FL attacks, coordinated cohort attacks,
and 6G IoT attacks on the 14-class 6G IoT NetFlow dataset (with optional fallback
to NF-ToN-IoT-V2 or legacy 10-class synthetic NetFlow) across multiple seeds.

Defenses compared:
1. FedAvg
2. TrimmedMean
3. CoordinateMedian
4. MultiKrum
5. FoolsGold
6. FLTrust
7. RepGuard
8. CR-SAC (Coherence-Restored Spectral Angular Consensus)
9. CR-SAC without momentum (component ablation)

Outputs verified JSON metrics and Wilcoxon/TOST/bootstrap CI significance
tables under results/.
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import gc
import inspect
import json
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import fl_ids.attacks as fl_attacks
import fl_ids.utils.metrics as fl_metrics
from fl_ids.attacks import (
    AdaptiveAttacker,
    AdditiveBackdoorAttack,
    DDoSPoisoningAttack,
    LabelFlipAttack,
    MQTTPoisoningAttack,
    RandomNoiseAttack,
    SignFlipAttack,
    SubspaceAwareBackdoorAttack,
)
from fl_ids.attacks.base import BaseAttack
from fl_ids.data.canary import NaiveBayesCanary
from fl_ids.data.nftoniot import load_nf_ton_iot_v2
from fl_ids.data.partitioner import DirichletPartitioner
from fl_ids.data.preprocessor import LeakageFreePreprocessor
from fl_ids.data.synthetic import RARE_CLASSES as LEGACY_RARE_CLASSES
from fl_ids.data.synthetic import generate_synthetic_netflow
from fl_ids.data.synthetic_6g import generate_6g_iot_netflow
from fl_ids.defense import (
    ClasswiseRiskGuard,
    CoherenceRestoredSpectralAngularConsensus,
    CoherenceRestoredSpectralAngularConsensusNoMomentum,
    ConformalAttributionGate,
    CoordinateMedian,
    FaCSFL,
    FedAvg,
    FLTrust,
    FoolsGold,
    MultiKrum,
    RepGuard,
    SketchCompressor,
    TrimmedMean,
)
from fl_ids.edge.profiler import (
    EdgeProfiler,
    estimate_6g_slice_metrics,
    estimate_energy_mj,
)
from fl_ids.federation import FederatedClient, FederatedServer, FederatedSimulator
from fl_ids.utils.metrics import (
    compute_atypical_acceptance_rate,
    compute_backdoor_asr,
    compute_calibration_metrics,
    compute_extended_classification_metrics,
    compute_malicious_detection_metrics,
    compute_privacy_leakage_metrics,
    compute_statistical_significance,
)

ALL_DEFENSES: List[str] = [
    "fedavg",
    "trimmed_mean",
    "coordinate_median",
    "multikrum",
    "foolsgold",
    "fltrust",
    "repguard",
    "cr_sac",
    "cr_sac_no_momentum",
    "facs_fl",
    "cag",
    "classwise_risk_guard",
]

DEFAULT_ATTACKS: List[str] = [
    "none",
    "sign_flip",
    "label_flip",
    "random_noise",
    "backdoor_2sigma",
    "backdoor_4sigma",
    "adaptive_backdoor",
    "subspace_aware_backdoor",
    "alie_cohort",
    "ipm_cohort",
    "minmax_cohort",
    "minsum_cohort",
    "dba_backdoor",
    "6g_slice_flooding_backdoor",
    "rf_ris_jamming_stealth",
    "dos_availability",
]

ALL_ATTACKS: List[str] = DEFAULT_ATTACKS + [
    "sybil_cohort",
    "free_rider",
    "slow_drift",
    "ddos",
    "mqtt",
]

ALL_SLICE_PROFILES: List[str] = ["URLLC", "mMTC", "eMBB", "RIS"]
ALL_COMPRESSION_MODES: List[str] = ["none", "topk"]


def inspect_nftoniotv2_dir(nftoniotv2_dir: str = "nftoniotv2") -> Dict[str, Any]:
    """Inspects nftoniotv2/ on disk and classifies it as schema_only or traffic_available."""
    import csv as _csv

    if not os.path.isdir(nftoniotv2_dir):
        return {
            "directory": nftoniotv2_dir,
            "exists": False,
            "status": "missing",
            "traffic_rows_found": 0,
            "has_parquet_traffic": False,
            "schema_files": [],
            "traffic_files": [],
            "cache_files": [],
            "message": f"{nftoniotv2_dir}/ directory not found on disk.",
        }

    schema_files: List[Dict[str, Any]] = []
    traffic_files: List[Dict[str, Any]] = []
    cache_files: List[str] = []
    traffic_rows_found = 0
    has_parquet_traffic = False

    for entry in sorted(os.listdir(nftoniotv2_dir)):
        full_path = os.path.join(nftoniotv2_dir, entry)
        if os.path.isdir(full_path):
            if entry == "cache":
                cache_files = sorted(os.listdir(full_path))
            continue

        lower = entry.lower()
        if lower.endswith(".csv"):
            with open(full_path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.read().splitlines()
            line_count = len(lines)
            header: List[str] = []
            if lines:
                header = next(_csv.reader([lines[0]]), [])
            norm_cols = {c.strip().lower() for c in header}
            is_schema_def = norm_cols == {"feature", "description"} or "features" in lower
            if is_schema_def:
                schema_files.append({
                    "file": entry,
                    "line_count": line_count,
                    "feature_count": max(0, line_count - 1),
                    "columns": header,
                    "type": "schema_definition_only",
                })
            else:
                data_rows = max(0, line_count - 1)
                traffic_rows_found += data_rows
                traffic_files.append({
                    "file": entry,
                    "rows": data_rows,
                    "columns": header,
                    "format": "csv",
                })
        elif lower.endswith(".parquet"):
            has_parquet_traffic = True
            row_count = 0
            try:
                import pandas as pd  # noqa: WPS433

                df_pq = pd.read_parquet(full_path)
                row_count = int(len(df_pq))
            except Exception:
                row_count = 0
            traffic_rows_found += row_count
            traffic_files.append({
                "file": entry,
                "rows": row_count,
                "format": "parquet",
            })

    status = "traffic_available" if traffic_rows_found > 0 else "schema_only"
    if status == "schema_only":
        schema_desc = ", ".join(
            f"{sf['file']} ({sf['line_count']} lines, {sf['feature_count']} feature definitions)"
            for sf in schema_files
        ) or "no schema CSVs"
        msg = (
            f"{nftoniotv2_dir}/ is schema-only: found {schema_desc}, "
            "0 traffic rows, and no NF-ToN-IoT-V2.parquet."
        )
    else:
        msg = f"{nftoniotv2_dir}/ contains {traffic_rows_found} traffic rows across {len(traffic_files)} file(s)."

    return {
        "directory": nftoniotv2_dir,
        "exists": True,
        "status": status,
        "traffic_rows_found": int(traffic_rows_found),
        "has_parquet_traffic": bool(has_parquet_traffic),
        "schema_files": schema_files,
        "traffic_files": traffic_files,
        "cache_files": cache_files,
        "message": msg,
    }


def _filter_kwargs_for_callable(fn: Callable[..., Any], kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Filters keyword arguments to those accepted by fn's signature."""
    sig = inspect.signature(fn)
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _flatten_float_weights(weights: Dict[str, np.ndarray]) -> np.ndarray:
    """Flattens all floating-point arrays in a weight dictionary."""
    parts = [v.reshape(-1).astype(np.float64) for v in weights.values() if np.issubdtype(v.dtype, np.floating)]
    if not parts:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(parts)


def _unflatten_float_weights(flat: np.ndarray, template: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Restores a weight dictionary from a flat vector matching template shapes."""
    out: Dict[str, np.ndarray] = {}
    offset = 0
    for k, v in template.items():
        if np.issubdtype(v.dtype, np.floating):
            size = v.size
            out[k] = flat[offset : offset + size].reshape(v.shape).astype(v.dtype)
            offset += size
        else:
            out[k] = v.copy()
    return out


class CoordinatedCohortAttack(BaseAttack):
    """
    Coordinated Byzantine cohort attack adhering to the BaseAttack contract.

    Supports three standard FL cohort strategies computed across benign updates:
    - 'alie': A Little Is Enough (mean - z_max * std along benign dispersion)
    - 'ipm': Inner Product Manipulation (-epsilon * mean benign delta)
    - 'minmax': Perturbs opposite the benign centroid bounded by max benign diameter
    """

    def __init__(self, mode: str = "alie", z_scale: float = 1.5, ipm_epsilon: float = 2.0):
        self.mode = mode.lower()
        self.z_scale = float(z_scale)
        self.ipm_epsilon = float(ipm_epsilon)
        self.round_idx = 0

    def set_round(self, round_idx: int) -> None:
        """Records the current federation round index."""
        self.round_idx = int(round_idx)

    def poison_data(self, X: np.ndarray, y: np.ndarray, client_id: int) -> Tuple[np.ndarray, np.ndarray]:
        """Cohort gradient attacks do not modify local data."""
        return X, y

    def poison_update(
        self,
        local_weights: Dict[str, np.ndarray],
        global_weights: Dict[str, np.ndarray],
        client_id: int,
    ) -> Dict[str, np.ndarray]:
        """Fallback single-client perturbation when cohort context is absent."""
        poisoned: Dict[str, np.ndarray] = {}
        for k, lw in local_weights.items():
            if np.issubdtype(lw.dtype, np.floating) and k in global_weights:
                delta = lw - global_weights[k]
                poisoned[k] = (global_weights[k] - self.ipm_epsilon * delta).astype(lw.dtype)
            else:
                poisoned[k] = lw.copy()
        return poisoned

    def poison_cohort(
        self,
        malicious_updates: Dict[int, Dict[str, np.ndarray]],
        benign_updates: Dict[int, Dict[str, np.ndarray]],
        global_weights: Dict[str, np.ndarray],
        round_idx: int,
    ) -> Dict[int, Dict[str, np.ndarray]]:
        """Generates coordinated malicious updates using observed benign dispersion."""
        self.set_round(round_idx)
        if not malicious_updates:
            return {}
        if not benign_updates:
            return {
                cid: self.poison_update(w, global_weights, cid)
                for cid, w in malicious_updates.items()
            }

        g_flat = _flatten_float_weights(global_weights)
        benign_deltas = np.stack(
            [_flatten_float_weights(w) - g_flat for w in benign_updates.values()],
            axis=0,
        )
        mu = np.mean(benign_deltas, axis=0)
        sigma = np.std(benign_deltas, axis=0) + 1e-8

        if self.mode == "alie":
            target_delta = mu - self.z_scale * sigma
        elif self.mode == "ipm":
            target_delta = -self.ipm_epsilon * mu
        elif self.mode == "minmax":
            mu_norm = float(np.linalg.norm(mu))
            direction = -mu / (mu_norm + 1e-8) if mu_norm > 1e-8 else -np.ones_like(mu) / np.sqrt(max(1, len(mu)))
            dists = np.linalg.norm(benign_deltas - mu[None, :], axis=1)
            max_disp = float(np.max(dists)) if len(dists) > 0 else 1.0
            target_delta = mu + max_disp * direction
        else:
            raise ValueError(f"Unsupported cohort attack mode: {self.mode}")

        poisoned_flat = g_flat + target_delta
        return {
            cid: _unflatten_float_weights(poisoned_flat, global_weights)
            for cid in malicious_updates
        }


def build_defense(
    defense_name: str,
    num_malicious: int = 2,
    defense_overrides: Optional[Dict[str, Any]] = None,
    seed: Optional[int] = None,
) -> Any:
    """Instantiates benchmark defenses using safe signature filtering."""
    name = defense_name.lower()
    overrides = defense_overrides or {}

    if name == "fedavg":
        return FedAvg()
    if name == "trimmed_mean":
        kwargs = _filter_kwargs_for_callable(TrimmedMean, {"trim_fraction": 0.2, **overrides})
        return TrimmedMean(**kwargs)
    if name == "coordinate_median":
        return CoordinateMedian()
    if name == "multikrum":
        kwargs = _filter_kwargs_for_callable(MultiKrum, {"num_malicious": num_malicious, **overrides})
        return MultiKrum(**kwargs)
    if name == "foolsgold":
        return FoolsGold()
    if name == "fltrust":
        return FLTrust()
    if name == "repguard":
        return RepGuard()
    if name == "facs_fl":
        return FaCSFL(**_filter_kwargs_for_callable(FaCSFL, overrides))
    if name in {"cr_sac", "cr_sac_no_momentum"}:
        defaults = {
            "client_clip_norm": 10.0,
            "anomaly_z_threshold": 3.0,
            "max_rejection_fraction": 0.25,
            "max_rejections": 2,
            "atypical_min_evidence": 3,
            "dominance_mad_multiplier": 3.0,
            "coherence_cosine_floor": 0.25,
            "coherence_blend": 0.25,
            # This is the strict upper bound on the final layer multiplier.
            "gamma_max": 1.25,
        }
        defaults.update(overrides)
        if name == "cr_sac_no_momentum":
            cls = CoherenceRestoredSpectralAngularConsensusNoMomentum
            defaults.pop("enable_momentum", None)
        else:
            cls = CoherenceRestoredSpectralAngularConsensus
            defaults["enable_momentum"] = overrides.get("enable_momentum", True)
        return cls(**_filter_kwargs_for_callable(cls, defaults))
    if name == "cag":
        defaults = {
            "alpha": 0.05,
            "null_model_count": 320,
            "random_seed": int(seed or 0),
        }
        defaults.update(overrides)
        return ConformalAttributionGate(
            **_filter_kwargs_for_callable(ConformalAttributionGate, defaults)
        )
    if name == "classwise_risk_guard":
        defaults = {"max_class_loss_increase": 0.0}
        defaults.update(overrides)
        return ClasswiseRiskGuard(
            base_aggregator=FaCSFL(),
            **_filter_kwargs_for_callable(ClasswiseRiskGuard, defaults)
        )

    raise ValueError(f"Unknown defense: {defense_name}")


def build_attack(
    attack_name: str,
    n_features: int = 48,
    backdoor_target_class: int = 0,
) -> Tuple[Optional[BaseAttack], Optional[BaseAttack]]:
    """
    Constructs an attack instance and optional trigger-test backdoor reference.

    Resolves exported cohort/6G attacks from fl_ids.attacks if available and
    otherwise falls back to BaseAttack-compliant configurations.
    """
    name = attack_name.lower()
    trigger_feats = [i for i in (0, 1, 2) if i < n_features]
    rf_trigger_feats = [i for i in (n_features - 4, n_features - 3, n_features - 2) if i >= 0]
    if not rf_trigger_feats:
        rf_trigger_feats = trigger_feats

    if name == "none":
        return None, None
    if name == "dos_availability":
        return None, None
    if name == "sign_flip":
        return SignFlipAttack(scale=1.5), None
    if name == "label_flip":
        return LabelFlipAttack(target_class=backdoor_target_class), None
    if name == "random_noise":
        return RandomNoiseAttack(std=2.0), None
    if name == "backdoor_2sigma":
        atk = AdditiveBackdoorAttack(
            trigger_features=trigger_feats,
            trigger_magnitude=2.0,
            target_class=backdoor_target_class,
            poison_rate=0.5,
            boost_factor=2.0,
        )
        return atk, atk
    if name == "backdoor_4sigma":
        atk = AdditiveBackdoorAttack(
            trigger_features=trigger_feats,
            trigger_magnitude=4.0,
            target_class=backdoor_target_class,
            poison_rate=0.5,
            boost_factor=2.0,
        )
        return atk, atk
    if name == "adaptive_backdoor":
        base = AdditiveBackdoorAttack(
            trigger_features=trigger_feats,
            trigger_magnitude=3.0,
            target_class=backdoor_target_class,
            poison_rate=0.5,
            boost_factor=2.0,
        )
        return AdaptiveAttacker(base_attack=base, max_norm_deviation=2.5), base
    if name == "subspace_aware_backdoor":
        atk = SubspaceAwareBackdoorAttack(
            trigger_features=trigger_feats,
            trigger_magnitude=2.0,
            target_class=backdoor_target_class,
            poison_rate=0.5,
            subspace_alignment_alpha=0.7,
            head_norm_cap=2.0,
        )
        return atk, atk
    if name == "alie_cohort":
        exported = getattr(fl_attacks, "ALIEAttack", None)
        if exported is not None:
            return exported(**_filter_kwargs_for_callable(exported, {"z_scale": 1.5})), None
        return CoordinatedCohortAttack(mode="alie", z_scale=1.5), None
    if name == "ipm_cohort":
        exported = getattr(fl_attacks, "IPMAttack", None)
        if exported is not None:
            return exported(**_filter_kwargs_for_callable(exported, {"epsilon": 2.0})), None
        return CoordinatedCohortAttack(mode="ipm", ipm_epsilon=2.0), None
    if name == "minmax_cohort":
        exported = getattr(fl_attacks, "MinMaxAttack", None)
        if exported is not None:
            return exported(**_filter_kwargs_for_callable(exported, {})), None
        return CoordinatedCohortAttack(mode="minmax"), None
    if name == "minsum_cohort":
        exported = getattr(fl_attacks, "MinSumAttack", None)
        if exported is not None:
            return exported(**_filter_kwargs_for_callable(exported, {})), None
        return CoordinatedCohortAttack(mode="minmax"), None
    if name == "dba_backdoor":
        exported = getattr(fl_attacks, "DBABackdoorAttack", None)
        if exported is not None:
            atk = exported(**_filter_kwargs_for_callable(exported, {
                "trigger_features": trigger_feats + [i for i in (3,) if i < n_features],
                "trigger_magnitude": 4.0,
                "target_class": backdoor_target_class,
                "poison_rate": 0.5,
                "boost_factor": 2.0,
            }))
            return atk, atk
    if name == "sybil_cohort":
        exported = getattr(fl_attacks, "SybilCollusionAttack", None)
        if exported is not None:
            return exported(**_filter_kwargs_for_callable(exported, {})), None
    if name == "free_rider":
        exported = getattr(fl_attacks, "FreeRiderAttack", None)
        if exported is not None:
            return exported(**_filter_kwargs_for_callable(exported, {"mode": "disguised"})), None
    if name == "slow_drift":
        exported = getattr(fl_attacks, "SlowDriftCamouflageAttack", None)
        if exported is not None:
            return exported(**_filter_kwargs_for_callable(exported, {})), None
    if name == "6g_slice_flooding_backdoor":
        exported = getattr(fl_attacks, "SliceFloodingBackdoorAttack", None)
        if exported is None:
            raise RuntimeError(
                "6G slice-flooding attack is unavailable; refusing to substitute "
                "the generic additive-backdoor scenario."
            )
        if n_features < 48:
            raise ValueError(
                "6G slice-flooding attack requires n_features >= 48 so it can "
                "modify the documented 6G slice-resource telemetry."
            )
        atk = exported(
            **_filter_kwargs_for_callable(
                exported, {"target_class": backdoor_target_class}
            )
        )
        return atk, atk
    if name == "rf_ris_jamming_stealth":
        exported = getattr(fl_attacks, "RFRISJammingAttack", None)
        if exported is not None:
            atk = exported(**_filter_kwargs_for_callable(exported, {"target_class": backdoor_target_class}))
            trig = atk if hasattr(atk, "apply_trigger") else None
            return atk, trig
        base = AdditiveBackdoorAttack(
            trigger_features=rf_trigger_feats,
            trigger_magnitude=2.5,
            target_class=backdoor_target_class,
            poison_rate=0.45,
            boost_factor=2.0,
        )
        return AdaptiveAttacker(base_attack=base, max_norm_deviation=2.0), base
    if name == "ddos":
        atk = DDoSPoisoningAttack(
            **_filter_kwargs_for_callable(
                DDoSPoisoningAttack, {"target_class": backdoor_target_class}
            )
        )
        return atk, atk
    if name == "mqtt":
        atk = MQTTPoisoningAttack(
            **_filter_kwargs_for_callable(
                MQTTPoisoningAttack, {"target_class": backdoor_target_class}
            )
        )
        return atk, atk

    raise ValueError(f"Unknown attack: {attack_name}")


def load_benchmark_dataset(
    dataset_name: str,
    n_samples: int,
    n_features: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, List[int], int, Dict[str, Any]]:
    """Loads the requested dataset while preserving exact rare-class metadata."""
    key = dataset_name.lower()
    if key in ("6g", "synthetic_6g", "6g_iot_netflow"):
        df, labels, meta = generate_6g_iot_netflow(
            n_samples=n_samples,
            n_features=n_features,
            inject_placeholders=False,
            random_state=seed,
        )
        rare_classes = list(meta.get("rare_classes", [12, 13]))
        num_classes = len(meta.get("class_names", list(range(14))))
        return df.to_numpy(dtype=np.float32), labels, rare_classes, num_classes, meta
    if key in ("synthetic", "synthetic_netflow"):
        df, labels, meta = generate_synthetic_netflow(
            n_samples=n_samples,
            n_features=n_features,
            random_state=seed,
        )
        return df.to_numpy(dtype=np.float32), labels, list(LEGACY_RARE_CLASSES), 10, meta
    if key in ("nf-ton-iot-v2", "nftoniotv2", "real"):
        df, labels, meta = load_nf_ton_iot_v2(
            n_samples=n_samples,
            min_rare_samples=min(160, max(20, n_samples // 20)),
            binary=False,
            random_state=seed,
        )
        rare_classes = list(meta.get("rare_classes", [7, 8, 9]))
        return df.to_numpy(dtype=np.float32), labels, rare_classes, int(meta["num_classes"]), meta

    raise ValueError(f"Unknown dataset: {dataset_name}")


def _extract_detection_sets(
    meta: Dict[str, Any],
    all_client_ids: Sequence[int],
) -> Tuple[List[int], Dict[int, float]]:
    """Extracts flagged/rejected client IDs and anomaly scores from aggregator metadata."""
    flagged = set(meta.get("flagged_clients", [])) | set(meta.get("rejected_clients", []))
    flagged |= set(meta.get("soft_projected_clients", []))

    anomaly_scores: Dict[int, float] = {}
    diagnostics = meta.get("diagnostics", {})
    trust_scores = meta.get("trust_scores", {})

    for cid in all_client_ids:
        if isinstance(diagnostics, dict) and cid in diagnostics and isinstance(diagnostics[cid], dict):
            diag = diagnostics[cid]
            score = diag.get("composite_score", diag.get("anomaly_score", diag.get("rho", None)))
            if score is not None and np.isfinite(float(score)):
                anomaly_scores[cid] = float(score)
                continue
        if isinstance(trust_scores, dict) and cid in trust_scores:
            t_val = float(trust_scores[cid])
            if np.isfinite(t_val):
                anomaly_scores[cid] = max(0.0, 1.0 - t_val)
                continue
        anomaly_scores[cid] = 1.0 if cid in flagged else 0.0

    return sorted(flagged), anomaly_scores


def _compute_model_outputs(
    model: torch.nn.Module,
    X_eval: np.ndarray,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray]:
    """Runs batched inference returning predicted classes and softmax probabilities."""
    model.eval()
    with torch.no_grad():
        tensor_x = torch.tensor(X_eval, dtype=torch.float32, device=device)
        logits = model(tensor_x)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        preds = np.argmax(probs, axis=1)
    return preds, probs


def run_single_trial(
    defense_name: str,
    attack_name: str,
    seed: int,
    dataset_name: str = "6g_iot_netflow",
    n_samples: int = 3000,
    n_features: int = 48,
    num_clients: int = 10,
    num_malicious: int = 2,
    alpha: float = 0.3,
    num_rounds: int = 6,
    local_epochs: int = 2,
    batch_size: int = 32,
    lr: float = 0.005,
    root_size: int = 150,
    model_type: str = "residual_mlp",
    slice_type: str = "URLLC",
    compression: str = "none",
    defense_overrides: Optional[Dict[str, Any]] = None,
    device: str = "cpu",
    slice_profiles: Sequence[str] = ("URLLC", "mMTC", "eMBB", "RIS"),
) -> Dict[str, Any]:
    """Executes one deterministic seeded FL-IDS trial and returns rich telemetry."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    X, labels, rare_classes, num_classes, dataset_meta = load_benchmark_dataset(
        dataset_name=dataset_name,
        n_samples=n_samples,
        n_features=n_features,
        seed=seed,
    )
    class_names = {
        int(class_id): str(class_name)
        for class_id, class_name in dataset_meta.get("class_names", {}).items()
    }
    actual_features = X.shape[1]

    X_clients, y_clients, X_root, y_root = LeakageFreePreprocessor.extract_disjoint_root_set(
        X, labels, root_size=min(root_size, max(20, len(X) // 10)), random_state=seed
    )
    n_test = max(1, int(len(X_clients) * 0.25))
    n_train = len(X_clients) - n_test
    X_train_raw, y_train = X_clients[:n_train], y_clients[:n_train]
    X_test_raw, y_test = X_clients[n_train:], y_clients[n_train:]

    preproc = LeakageFreePreprocessor(random_state=seed)
    X_train = preproc.fit_transform(X_train_raw)
    X_test = preproc.transform(X_test_raw)
    X_root_scaled = preproc.transform(X_root)

    canary = NaiveBayesCanary()
    canary_result = canary.audit(X_train, y_train, X_test, y_test)
    if canary_result["is_leakage_suspected"]:
        raise RuntimeError(f"Leakage detected by NaiveBayesCanary on seed={seed}: {canary_result['message']}")

    partitioner = DirichletPartitioner(num_clients=num_clients, alpha=alpha, random_state=seed)
    client_splits, p_meta = partitioner.partition(y_train, atypical_class_ids=rare_classes)
    atypical_clients = list(p_meta.get("atypical_clients", []))

    backdoor_target = 0
    attack_obj, trigger_ref = build_attack(
        attack_name=attack_name,
        n_features=actual_features,
        backdoor_target_class=backdoor_target,
    )
    unavailable_client_ids: List[int] = []
    if attack_name.lower() == "dos_availability":
        if num_clients < 2:
            raise ValueError("dos_availability requires at least two clients.")
        unavailable_count = min(max(1, int(num_malicious)), num_clients - 1)
        unavailable_client_ids = list(range(unavailable_count))
    X_trig_test = trigger_ref.apply_trigger(X_test) if trigger_ref is not None else None

    compressor = SketchCompressor(method=compression, compression_ratio=0.05) if compression != "none" else None
    # Unavailability is a participation state, not evidence that a client is
    # malicious. Keep the two sets disjoint in simulator and detection inputs.
    malicious_ids = (
        list(range(min(num_malicious, num_clients))) if attack_obj is not None else []
    )

    clients: List[FederatedClient] = []
    for cid in range(num_clients):
        c_idxs = client_splits[cid]
        c_atk = attack_obj if cid in malicious_ids else None
        client_kwargs = {
            "client_id": cid,
            "X_train": X_train[c_idxs],
            "y_train": y_train[c_idxs],
            "batch_size": batch_size,
            "local_epochs": local_epochs,
            "learning_rate": lr,
            "attack": c_atk,
            "compressor": compressor,
            "device": device,
            "model_type": model_type,
        }
        clients.append(FederatedClient(**_filter_kwargs_for_callable(FederatedClient, client_kwargs)))

    aggregator = build_defense(
        defense_name=defense_name,
        num_malicious=len(malicious_ids),
        defense_overrides=defense_overrides,
        seed=seed,
    )
    if hasattr(aggregator, "reset_state"):
        aggregator.reset_state()

    server_kwargs = {
        "input_dim": actual_features,
        "num_classes": num_classes,
        "aggregator": aggregator,
        "X_root": X_root_scaled,
        "y_root": y_root,
        "device": device,
        "model_type": model_type,
    }
    server = FederatedServer(**_filter_kwargs_for_callable(FederatedServer, server_kwargs))

    sim = FederatedSimulator(
        server=server,
        clients=clients,
        X_test=X_test,
        y_test=y_test,
        X_triggered_test=X_trig_test,
        atypical_client_ids=atypical_clients,
        rare_class_ids=rare_classes,
        backdoor_target_class=backdoor_target,
        malicious_client_ids=malicious_ids,
        unavailable_client_ids=unavailable_client_ids,
    )

    history = sim.run(num_rounds=num_rounds, verbose=False)
    final_rec = history[-1] if history else {}

    y_pred, y_prob = _compute_model_outputs(server.global_model, X_test, device=device)
    ext_metrics = compute_extended_classification_metrics(
        y_true=y_test,
        y_pred=y_pred,
        y_prob=y_prob,
        rare_class_ids=rare_classes,
        benign_class_id=0,
    )
    cal_metrics = compute_calibration_metrics(y_true=y_test, probs=y_prob, n_bins=15)

    research_metrics: Dict[str, Any] = {}
    research_fn = getattr(fl_metrics, "compute_all_research_metrics", None)
    if callable(research_fn):
        try:
            r_kwargs = _filter_kwargs_for_callable(
                research_fn,
                {
                    "y_true": y_test,
                    "y_pred": y_pred,
                    "y_prob": y_prob,
                    "probs": y_prob,
                    "rare_class_ids": rare_classes,
                    "benign_class_id": 0,
                },
            )
            if "y_true" in r_kwargs and "y_pred" in r_kwargs:
                out_rm = research_fn(**r_kwargs)
                if isinstance(out_rm, dict):
                    research_metrics = out_rm
        except Exception:
            research_metrics = {}

    backdoor_asr = float(final_rec.get("backdoor_asr", 0.0))
    if X_trig_test is not None and "backdoor_asr" not in final_rec:
        trig_preds, _ = _compute_model_outputs(server.global_model, X_trig_test, device=device)
        backdoor_asr = float(compute_backdoor_asr(trig_preds, target_class=backdoor_target, y_true=y_test))

    round_meta = getattr(server, "last_meta", {}) or {}
    all_client_ids = list(range(num_clients))
    if isinstance(final_rec.get("malicious_detection"), dict) and final_rec["malicious_detection"]:
        det_metrics = final_rec["malicious_detection"]
    else:
        flagged_ids, anomaly_scores = _extract_detection_sets(round_meta, all_client_ids)
        det_metrics = compute_malicious_detection_metrics(
            y_malicious_true_ids=malicious_ids,
            flagged_or_rejected_ids=flagged_ids,
            all_client_ids=all_client_ids,
            anomaly_scores=anomaly_scores,
        )

    atypical_acc_rate = float(final_rec.get("atypical_acceptance_rate", 1.0))
    if "accepted_clients" in round_meta and atypical_clients:
        atypical_acc_rate = float(
            compute_atypical_acceptance_rate(round_meta["accepted_clients"], atypical_clients)
        )

    # Privacy leakage telemetry against server root gradient
    global_weights = server.global_model.get_weights_dict()
    root_grad = {}
    if hasattr(server, "compute_root_gradients"):
        rg_out = server.compute_root_gradients()
        if isinstance(rg_out, tuple) and len(rg_out) > 0 and isinstance(rg_out[0], dict):
            root_grad = rg_out[0]
    elif hasattr(server, "compute_root_gradient"):
        root_grad = server.compute_root_gradient() or {}
    sample_client = next(client for client in clients if client.client_id not in unavailable_client_ids)
    sample_client_weights, _ = sample_client.train(global_weights)
    client_delta_dict = {
        k: (sample_client_weights[k] - global_weights[k])
        for k in global_weights
        if k in sample_client_weights and np.issubdtype(global_weights[k].dtype, np.floating)
    }
    if root_grad:
        privacy_metrics = compute_privacy_leakage_metrics(
            client_update_delta=client_delta_dict,
            reference_sample_grad=root_grad,
        )
    else:
        flat_delta = _flatten_float_weights(client_delta_dict)
        privacy_metrics = compute_privacy_leakage_metrics(
            client_update_delta=flat_delta,
            reference_sample_grad=np.zeros_like(flat_delta),
        )

    # 6G edge hardware and slice efficiency telemetry across all requested profiles
    profiler = EdgeProfiler(server.global_model, device=device)
    params_info = profiler.count_parameters()
    latency_info = profiler.measure_inference_latency(input_dim=actual_features, batch_size=1)
    total_params = int(params_info.get("total_params", 0))
    bytes_per_param = 4 if compression == "none" else 1
    payload_bytes = max(1, int(total_params * bytes_per_param * (0.05 if compression == "topk" else 1.0)))
    flops_est = float(
        profiler.count_flops_and_macs(input_dim=actual_features, batch_size=1)["flops_per_sample"]
    )
    active_sample_counts = [
        client.num_samples for client in clients if client.client_id not in unavailable_client_ids
    ]
    samples_per_active_client = max(1, int(round(np.mean(active_sample_counts)))) if active_sample_counts else 1
    active_client_count = num_clients - len(unavailable_client_ids)

    profiles_to_eval = list(dict.fromkeys([slice_type] + list(slice_profiles)))
    slice_profiles_telemetry: Dict[str, Dict[str, Any]] = {}
    for sp in profiles_to_eval:
        sp_metrics = dict(
            estimate_6g_slice_metrics(
                payload_bytes=payload_bytes,
                slice_type=sp,
                snr_db=20.0,
                ris_elements=64,
                batch_size=1,
            )
        )
        sp_energy = estimate_energy_mj(
            flops=flops_est,
            payload_bytes=payload_bytes,
            slice_type=sp,
            local_epochs=local_epochs,
            samples_per_client=samples_per_active_client,
        )
        if isinstance(sp_energy, dict):
            sp_energy_mj = float(sp_energy.get("total_energy_mj", sp_energy.get("round_energy_mj", 0.0)))
            sp_metrics.update({k: float(v) for k, v in sp_energy.items() if isinstance(v, (int, float))})
            sp_metrics["energy_mj"] = sp_energy_mj
            per_client_round_energy = float(sp_energy.get("round_energy_mj", 0.0))
        else:
            sp_energy_mj = float(sp_energy)
            sp_metrics["energy_mj"] = sp_energy_mj
            per_client_round_energy = sp_energy_mj
        sp_metrics["estimated_active_client_round_energy_mj"] = per_client_round_energy
        sp_metrics["estimated_system_round_energy_mj"] = per_client_round_energy * active_client_count
        sp_metrics["estimated_total_system_energy_mj"] = (
            per_client_round_energy * active_client_count * num_rounds
        )
        slice_profiles_telemetry[sp] = sp_metrics

    slice_metrics = slice_profiles_telemetry[slice_type]
    energy_mj = float(slice_metrics.get("energy_mj", 0.0))

    def _pick_float(sources: Sequence[Dict[str, Any]], keys: Sequence[str], default: float = 0.0) -> float:
        for src in sources:
            if not isinstance(src, dict):
                continue
            for k in keys:
                if k in src and src[k] is not None and np.isfinite(float(src[k])):
                    return float(src[k])
        return float(default)

    result = {
        "seed": int(seed),
        "defense": defense_name,
        "attack": attack_name,
        "dataset": dataset_name,
        "dataset_class_names": {str(k): v for k, v in class_names.items()},
        "class_7_name": class_names.get(7, "Class 7"),
        "class_8_name": class_names.get(8, "Class 8"),
        "model_type": model_type,
        "slice_type": slice_type,
        "compression": compression,
        "local_epochs": int(local_epochs),
        "num_rounds": int(num_rounds),
        "aggregation_timing": {
            "process_cpu_clock": "time.process_time_ns",
            "elapsed_wall_clock": "time.perf_counter_ns",
            "per_seed_unit": "nanoseconds",
            "summary_unit": "seconds",
            "measured_scope": (
                "aggregator.aggregate call only; excludes server root-gradient "
                "computation and model evaluation"
            ),
            "resolution_note": (
                "Clock values are reported in nanosecond units; effective "
                "resolution depends on the platform and is not a microsecond "
                "performance guarantee."
            ),
        },
        "dos_simulation_scope": (
            "in-process simulated client-update unavailability; no network traffic generated"
        ),
        "n_samples": int(n_samples),
        "accuracy": _pick_float([ext_metrics, research_metrics, final_rec], ("accuracy",)),
        "balanced_accuracy": _pick_float([ext_metrics, research_metrics, final_rec], ("balanced_accuracy",)),
        "macro_f1": _pick_float([ext_metrics, research_metrics, final_rec], ("macro_f1",)),
        "class_7_recall": _pick_float([ext_metrics, research_metrics], ("recall_class_7",)),
        "class_7_f1": _pick_float([ext_metrics, research_metrics], ("f1_class_7",)),
        "class_8_recall": _pick_float([ext_metrics, research_metrics], ("recall_class_8",)),
        "class_8_f1": _pick_float([ext_metrics, research_metrics], ("f1_class_8",)),
        "rare_class_mean_recall": _pick_float([ext_metrics, research_metrics, final_rec], ("rare_class_mean_recall",)),
        "tail_class_macro_f1": _pick_float([research_metrics, ext_metrics], ("tail_class_macro_f1",)),
        "youden_j": _pick_float([research_metrics, ext_metrics], ("youden_j",)),
        "specificity": _pick_float([research_metrics, ext_metrics], ("specificity",)),
        "g_mean": _pick_float([research_metrics, ext_metrics], ("g_mean",)),
        "mcc": _pick_float([ext_metrics, research_metrics], ("mcc",)),
        "cohen_kappa": _pick_float([ext_metrics, research_metrics], ("cohen_kappa",)),
        "roc_auc": _pick_float([ext_metrics, research_metrics], ("roc_auc",), default=float("nan")),
        "pr_auc": _pick_float([ext_metrics, research_metrics], ("pr_auc",), default=float("nan")),
        "backdoor_asr": float(backdoor_asr),
        "atypical_acceptance_rate": float(atypical_acc_rate),
        "ece": _pick_float([cal_metrics, research_metrics], ("ece",)),
        "mce": _pick_float([cal_metrics, research_metrics], ("mce",)),
        "brier_score": _pick_float([cal_metrics, research_metrics], ("brier_score",)),
        "nll": _pick_float([cal_metrics, research_metrics], ("nll",)),
        "detection_precision": _pick_float([det_metrics], ("precision",)),
        "detection_recall": _pick_float([det_metrics], ("recall",)),
        "detection_f1": _pick_float([det_metrics], ("f1",)),
        "detection_fpr": _pick_float([det_metrics], ("fpr",)),
        "detection_fnr": _pick_float([det_metrics], ("fnr",)),
        "detection_frr": _pick_float([det_metrics], ("frr", "fnr")),
        "detection_auroc": _pick_float([det_metrics], ("auroc",), default=0.5),
        "detection_auprc": _pick_float([det_metrics, research_metrics], ("auprc", "mal_auprc"), default=0.0),
        "privacy_cosine_similarity": _pick_float(
            [privacy_metrics], ("cosine_similarity", "grad_cosine_similarity")
        ),
        "privacy_l2_distance": _pick_float([privacy_metrics], ("l2_distance", "grad_l2_distance")),
        "latency_median_ms": float(latency_info.get("latency_median_ms", 0.0)),
        "latency_p95_ms": float(latency_info.get("latency_p95_ms", 0.0)),
        "total_params": total_params,
        "payload_bytes": payload_bytes,
        "energy_mj": float(energy_mj),
        "estimated_active_client_round_energy_mj": float(
            slice_metrics.get("estimated_active_client_round_energy_mj", 0.0)
        ),
        "simulated_unavailable_clients": int(
            final_rec.get("num_clients_unavailable", len(unavailable_client_ids))
        ),
        "simulated_malicious_clients": int(len(malicious_ids)),
        "simulated_malicious_client_ids": list(malicious_ids),
        "simulated_unavailable_client_ids": list(unavailable_client_ids),
        "simulated_available_clients": int(
            final_rec.get("num_clients_available", active_client_count)
        ),
        "availability_ratio": _pick_float(
            [final_rec],
            ("availability_ratio",),
            default=(float(active_client_count / num_clients) if num_clients else 0.0),
        ),
        "estimated_total_system_energy_mj": float(
            slice_metrics.get("estimated_total_system_energy_mj", 0.0)
        ),
        "aggregation_cpu_time_sec": float(
            sum(float(r.get("aggregation_cpu_time_sec", 0.0)) for r in history)
        ),
        "aggregation_wall_time_sec": float(
            sum(float(r.get("aggregation_wall_time_sec", 0.0)) for r in history)
        ),
        "aggregation_cpu_time_per_round_sec": float(
            sum(float(r.get("aggregation_cpu_time_sec", 0.0)) for r in history)
            / max(1, int(num_rounds))
        ),
        "aggregation_wall_time_per_round_sec": float(
            sum(float(r.get("aggregation_wall_time_sec", 0.0)) for r in history)
            / max(1, int(num_rounds))
        ),
        "aggregation_process_cpu_time_ns": int(
            sum(int(r.get("aggregation_process_cpu_time_ns", 0)) for r in history)
        ),
        "aggregation_wall_time_ns": int(
            sum(int(r.get("aggregation_wall_time_ns", 0)) for r in history)
        ),
        "availability_telemetry": [
            {
                "round": int(r.get("round", index + 1)),
                "available_client_ids": list(r.get("available_client_ids", [])),
                "unavailable_client_ids": list(r.get("unavailable_client_ids", [])),
                "availability_ratio": float(r.get("availability_ratio", 0.0)),
            }
            for index, r in enumerate(history)
        ],
        "defense_telemetry": [
            r["defense_telemetry"]
            for r in history
            if isinstance(r.get("defense_telemetry"), dict)
        ],
        "aggregation_operation_count_estimate": (
            int(sum(int(r["aggregation_operation_count_estimate"]) for r in history))
            if any("aggregation_operation_count_estimate" in r for r in history)
            else None
        ),
        "aggregation_operation_count_label": (
            next(
                (
                    str(r["aggregation_operation_count_label"])
                    for r in history
                    if "aggregation_operation_count_label" in r
                ),
                None,
            )
        ),
        "round_energy_efficiency_bits_per_j": _pick_float(
            [slice_metrics], ("round_energy_efficiency_bits_per_j",)
        ),
        "goodput_mbps": _pick_float([slice_metrics], ("goodput_mbps", "throughput_mbps")),
        "outage_probability": _pick_float([slice_metrics], ("outage_probability",)),
        "total_latency_ms": _pick_float([slice_metrics], ("total_latency_ms",)),
        "throughput_mbps": _pick_float([slice_metrics], ("throughput_mbps",)),
        "slice_metrics": slice_metrics,
        "slice_profiles_telemetry": slice_profiles_telemetry,
        "canary_passed": not canary_result["is_leakage_suspected"],
    }

    del sim, server, clients
    gc.collect()
    return result


def summarize_trial_group(trials: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes mean and sample std (ddof=1) across a list of per-seed trial records."""
    metric_keys = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "class_7_recall",
        "class_7_f1",
        "class_8_recall",
        "class_8_f1",
        "rare_class_mean_recall",
        "tail_class_macro_f1",
        "youden_j",
        "specificity",
        "g_mean",
        "mcc",
        "cohen_kappa",
        "backdoor_asr",
        "atypical_acceptance_rate",
        "ece",
        "mce",
        "brier_score",
        "nll",
        "detection_precision",
        "detection_recall",
        "detection_f1",
        "detection_fpr",
        "detection_fnr",
        "detection_frr",
        "detection_auroc",
        "detection_auprc",
        "privacy_cosine_similarity",
        "latency_median_ms",
        "energy_mj",
        "estimated_active_client_round_energy_mj",
        "estimated_total_system_energy_mj",
        "aggregation_cpu_time_sec",
        "aggregation_wall_time_sec",
        "aggregation_cpu_time_per_round_sec",
        "aggregation_wall_time_per_round_sec",
        "round_energy_efficiency_bits_per_j",
        "availability_ratio",
        "simulated_unavailable_clients",
        "goodput_mbps",
        "outage_probability",
        "total_latency_ms",
        "throughput_mbps",
    ]
    summary: Dict[str, Any] = {"n_seeds": len(trials)}
    for key in metric_keys:
        vals = [float(t[key]) for t in trials if key in t and np.isfinite(float(t[key]))]
        if vals:
            summary[f"{key}_mean"] = float(np.mean(vals))
            summary[f"{key}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        else:
            summary[f"{key}_mean"] = 0.0
            summary[f"{key}_std"] = 0.0
    labels = trials[0].get("dataset_class_names", {}) if trials else {}
    if labels.get("7") == "MQTT_Flood" and labels.get("8") == "MQTT_Malformed":
        for alias, metric in (
            ("mqtt_flood_recall", "class_7_recall"),
            ("mqtt_flood_f1", "class_7_f1"),
            ("mqtt_malformed_recall", "class_8_recall"),
            ("mqtt_malformed_f1", "class_8_f1"),
        ):
            for suffix in ("mean", "std"):
                summary[f"{alias}_{suffix}"] = summary[f"{metric}_{suffix}"]
    return summary


def summarize_slice_telemetry(
    records_by_cell: Dict[str, Dict[str, List[Dict[str, Any]]]],
    slice_profiles: Sequence[str],
) -> Dict[str, Dict[str, Dict[str, Dict[str, float]]]]:
    """Aggregates 6G slice telemetry (latency, throughput, goodput, outage, energy) per profile."""
    telemetry_summary: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    slice_fields = (
        "total_latency_ms",
        "tx_latency_ms",
        "throughput_mbps",
        "goodput_mbps",
        "outage_probability",
        "effective_snr_db",
        "spectral_efficiency_bps_hz",
        "energy_efficiency_bits_per_j",
        "tx_energy_efficiency_bits_per_j",
        "round_energy_efficiency_bits_per_j",
        "energy_mj",
        "total_energy_mj",
        "round_energy_mj",
    )
    for sp in slice_profiles:
        telemetry_summary[sp] = {}
        for atk, def_map in records_by_cell.items():
            telemetry_summary[sp][atk] = {}
            for def_name, trials in def_map.items():
                agg: Dict[str, float] = {"n_seeds": float(len(trials))}
                for field in slice_fields:
                    vals = [
                        float(t["slice_profiles_telemetry"][sp][field])
                        for t in trials
                        if isinstance(t.get("slice_profiles_telemetry", {}).get(sp), dict)
                        and field in t["slice_profiles_telemetry"][sp]
                        and np.isfinite(float(t["slice_profiles_telemetry"][sp][field]))
                    ]
                    if vals:
                        agg[f"{field}_mean"] = float(np.mean(vals))
                        agg[f"{field}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                telemetry_summary[sp][atk][def_name] = agg
    return telemetry_summary


def apply_holm_bonferroni(p_values: List[float]) -> List[float]:
    """Applies step-down Holm-Bonferroni correction to a sequence of p-values."""
    list_fn = getattr(fl_metrics, "holm_adjusted_p", None)
    if callable(list_fn):
        return [float(x) for x in list_fn(p_values)]
    ext_fn = getattr(fl_metrics, "apply_holm_bonferroni", None)
    if callable(ext_fn):
        res = ext_fn(p_values)
        if isinstance(res, dict):
            vals = res.get("holm_adjusted_p", res.get("adjusted_p_values", []))
            return [float(x) for x in vals]
        return [float(x) for x in res]
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=np.float64)
    for rank, idx in enumerate(order):
        adjusted[idx] = min(1.0, float(p_values[idx]) * (m - rank))
    for i in range(1, m):
        adjusted[order[i]] = max(adjusted[order[i]], adjusted[order[i - 1]])
    return [float(x) for x in adjusted]


def build_statistical_comparisons(
    records_by_cell: Dict[str, Dict[str, List[Dict[str, Any]]]],
    proposed_defense: str = "cr_sac",
    comparator_defenses: Optional[List[str]] = None,
    tost_margin: float = 0.02,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Computes Wilcoxon, TOST, and bootstrap CI comparisons across attacks and baselines."""
    comparators = comparator_defenses or [
        defense_name
        for defense_name in ALL_DEFENSES
        if defense_name != proposed_defense
    ]
    metrics_to_test = [
        "macro_f1",
        "rare_class_mean_recall",
        "backdoor_asr",
        "atypical_acceptance_rate",
        "detection_f1",
    ]
    comparisons: Dict[str, Any] = {}
    pvals_to_adjust: List[Tuple[str, str, str, float]] = []

    for attack_name, def_map in records_by_cell.items():
        if proposed_defense not in def_map:
            continue
        prop_trials = def_map[proposed_defense]
        comparisons[attack_name] = {}
        for comp_name in comparators:
            if comp_name not in def_map or comp_name == proposed_defense:
                continue
            comp_trials = def_map[comp_name]
            if len(prop_trials) != len(comp_trials) or len(prop_trials) < 2:
                continue
            cell_stats: Dict[str, Any] = {}
            for m_key in metrics_to_test:
                a = [float(r[m_key]) for r in prop_trials]
                b = [float(r[m_key]) for r in comp_trials]
                sig = compute_statistical_significance(
                    scores_a=a,
                    scores_b=b,
                    tost_margin=tost_margin,
                    n_bootstrap=n_bootstrap,
                    seed=seed,
                )
                cell_stats[m_key] = sig
                w_p = float(sig.get("wilcoxon_p", sig.get("p_value_wilcoxon", 1.0)))
                pvals_to_adjust.append((attack_name, comp_name, m_key, w_p))
            comparisons[attack_name][comp_name] = cell_stats

    if pvals_to_adjust:
        adj = apply_holm_bonferroni([item[3] for item in pvals_to_adjust])
        for (atk, comp, m_key, _), adj_p in zip(pvals_to_adjust, adj):
            comparisons[atk][comp][m_key]["wilcoxon_p_holm"] = adj_p
            comparisons[atk][comp][m_key]["holm_adjusted_p"] = adj_p

    return comparisons


def build_availability_impact(
    records_by_cell: Dict[str, Dict[str, List[Dict[str, Any]]]],
    baseline_attack: str = "none",
    availability_attack: str = "dos_availability",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Compares each defense's availability-attack trials with matching-seed clean trials."""
    baseline_records = records_by_cell.get(baseline_attack, {})
    availability_records = records_by_cell.get(availability_attack, {})
    metrics = (
        "accuracy",
        "macro_f1",
        "class_7_recall",
        "class_7_f1",
        "class_8_recall",
        "class_8_f1",
        "rare_class_mean_recall",
        "detection_f1",
        "estimated_active_client_round_energy_mj",
        "estimated_total_system_energy_mj",
        "round_energy_efficiency_bits_per_j",
        "goodput_mbps",
        "total_latency_ms",
    )
    results: Dict[str, Dict[str, Any]] = {}
    p_values: List[Tuple[str, str, float]] = []

    for defense_name in sorted(set(baseline_records) & set(availability_records)):
        clean_by_seed = {int(row["seed"]): row for row in baseline_records[defense_name]}
        attack_by_seed = {int(row["seed"]): row for row in availability_records[defense_name]}
        paired_seeds = sorted(set(clean_by_seed) & set(attack_by_seed))
        if not paired_seeds:
            continue

        results[defense_name] = {"paired_seeds": paired_seeds, "metrics": {}}
        for metric in metrics:
            if not all(
                metric in clean_by_seed[paired_seed] and metric in attack_by_seed[paired_seed]
                for paired_seed in paired_seeds
            ):
                continue
            stats = compute_statistical_significance(
                scores_a=[attack_by_seed[paired_seed][metric] for paired_seed in paired_seeds],
                scores_b=[clean_by_seed[paired_seed][metric] for paired_seed in paired_seeds],
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            results[defense_name]["metrics"][metric] = stats
            p_values.append((defense_name, metric, float(stats["wilcoxon_p"])))

    if p_values:
        adjusted = apply_holm_bonferroni([item[2] for item in p_values])
        for (defense_name, metric, _), adjusted_p in zip(p_values, adjusted):
            results[defense_name]["metrics"][metric]["wilcoxon_p_holm_across_defenses_and_metrics"] = adjusted_p

    return results


def select_best_defenses(
    summary_by_attack: Dict[str, Dict[str, Dict[str, Any]]],
) -> Dict[str, Any]:
    """Names per-attack and pooled leaders using explicit macro-F1/energy criteria."""
    per_attack: Dict[str, Dict[str, Any]] = {}
    pooled_scores: Dict[str, List[float]] = {}
    pooled_efficiency: Dict[str, List[float]] = {}

    def _leaders(values: Dict[str, float]) -> List[str]:
        best_value = max(values.values())
        return sorted(
            name for name, value in values.items()
            if np.isclose(value, best_value, rtol=1e-9, atol=1e-12)
        )

    for attack_name, defense_stats in summary_by_attack.items():
        if not defense_stats:
            continue
        macro_values = {
            name: float(stats.get("macro_f1_mean", float("-inf")))
            for name, stats in defense_stats.items()
        }
        efficiencies = {
            name: float(stats.get("round_energy_efficiency_bits_per_j_mean", float("-inf")))
            for name, stats in defense_stats.items()
        }
        per_attack[attack_name] = {
            "best_macro_f1": _leaders(macro_values),
            "best_macro_f1_score": max(macro_values.values()),
            "best_estimated_round_energy_efficiency": _leaders(efficiencies),
        }
        for defense_name, stats in defense_stats.items():
            pooled_scores.setdefault(defense_name, []).append(float(stats.get("macro_f1_mean", 0.0)))
            pooled_efficiency.setdefault(defense_name, []).append(
                float(stats.get("round_energy_efficiency_bits_per_j_mean", 0.0))
            )

    if not pooled_scores:
        return {"per_attack": {}, "pooled": {}}
    mean_macro = {name: float(np.mean(values)) for name, values in pooled_scores.items()}
    mean_efficiency = {name: float(np.mean(values)) for name, values in pooled_efficiency.items()}
    macro_leaders = _leaders(mean_macro)
    efficiency_leaders = _leaders(mean_efficiency)
    return {
        "per_attack": per_attack,
        "pooled": {
            "best_mean_macro_f1": macro_leaders,
            "best_mean_macro_f1_tied_defenses": macro_leaders,
            "best_mean_macro_f1_score": max(mean_macro.values()),
            "best_mean_estimated_round_energy_efficiency": efficiency_leaders,
            "best_mean_estimated_round_energy_efficiency_bits_per_j": max(mean_efficiency.values()),
            "mean_macro_f1_by_defense": mean_macro,
            "mean_estimated_round_energy_efficiency_bits_per_j_by_defense": mean_efficiency,
            "energy_comparison_note": (
                "The current model-level estimator omits defense aggregation compute and measured device power; "
                "tied estimates do not establish equal real-world energy use."
            ),
        },
    }


def format_significance_markdown(
    summary_by_cell: Dict[str, Dict[str, Dict[str, Any]]],
    comparisons: Dict[str, Any],
    proposed_defense: str,
    availability_impact: Optional[Dict[str, Dict[str, Any]]] = None,
    best_defenses: Optional[Dict[str, Any]] = None,
    experiment_config: Optional[Dict[str, Any]] = None,
) -> str:
    """Formats summary metrics and Wilcoxon/TOST/bootstrap CI results into Markdown."""
    config = experiment_config or {}
    dataset_name = str(config.get("dataset", "")).lower()
    class_names = {
        int(class_id): str(class_name)
        for class_id, class_name in config.get("dataset_class_names", {}).items()
    }
    class_7_name = class_names.get(7, "Class 7")
    class_8_name = class_names.get(8, "Class 8")
    synthetic_datasets = {
        "6g",
        "synthetic_6g",
        "6g_iot_netflow",
        "synthetic",
        "synthetic_netflow",
    }
    is_synthetic = dataset_name in synthetic_datasets
    has_mqtt_labels = (
        class_7_name.lower() == "mqtt_flood"
        and class_8_name.lower() == "mqtt_malformed"
    )
    class_7_header = (
        "MQTT Flood Recall"
        if has_mqtt_labels
        else f"Class 7 ({class_7_name}) Recall"
    )
    class_8_header = (
        "MQTT Malformed Recall"
        if has_mqtt_labels
        else f"Class 8 ({class_8_name}) Recall"
    )
    sample_description = "synthetic samples" if is_synthetic else "sampled records"
    mqtt_note = (
        "MQTT_Flood and MQTT_Malformed are synthetic labels/features; no live MQTT client, broker, or packet traffic is used."
        if has_mqtt_labels
        else "Class-specific metrics use the dataset's actual label names; MQTT protocol traffic was not separately evaluated and no live MQTT client or broker is used."
    )
    evaluated_cells = (
        len(config.get("attacks", []))
        * len(config.get("defenses", []))
        * len(config.get("seeds", []))
    )
    lines = [
        f"# 6G Comprehensive Benchmark Statistical Significance ({proposed_defense})",
        "",
        (
            f"Screening matrix: {len(config.get('attacks', []))} attacks x "
            f"{len(config.get('defenses', []))} defenses x {len(config.get('seeds', []))} seeds "
            f"= {evaluated_cells} trials; {config.get('n_samples', 'n/a')} {sample_description}, "
            f"{config.get('num_rounds', 'n/a')} FL round(s), {config.get('local_epochs', 'n/a')} local epoch(s), "
            f"{config.get('model_type', 'n/a')} model."
        ),
        f"{mqtt_note} DoS availability withholds client updates in-process and generates no network traffic.",
        "Energy and radio figures are model-based estimates, not hardware measurements. The estimator omits defense aggregation compute and attack-generated network overhead; server aggregation CPU process time is measured separately and is not physical energy.",
        "Aggregation timing covers the `aggregator.aggregate` call only (not root-gradient computation or model evaluation); it uses `process_time_ns` for process CPU and `perf_counter_ns` for elapsed wall time. The table rounds seconds to 4 decimals; nanosecond units do not imply nanosecond clock resolution or microsecond-level performance claims.",
        "",
        "## Aggregated Defense Summary by Attack",
        "",
        f"| Attack | Defense | Availability | Macro-F1 | {class_7_header} | {class_8_header} | Rare Recall | Backdoor ASR | Atypical Acc | Det F1 | Inference+tx (mJ) | Est. client-round energy (mJ) | Est. system energy (mJ) | Aggregation CPU (s) | Aggregation CPU/round (s) | Aggregation wall (s) | Aggregation wall/round (s) | Round energy efficiency (bits/J) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for atk, def_map in summary_by_cell.items():
        for d_name, st in def_map.items():
            lines.append(
                f"| {atk} | {d_name} | {st['availability_ratio_mean']:.3f} | "
                f"{st['macro_f1_mean']:.4f} +/- {st['macro_f1_std']:.4f} | "
                f"{st['class_7_recall_mean']:.4f} | "
                f"{st['class_8_recall_mean']:.4f} | "
                f"{st['rare_class_mean_recall_mean']:.4f} +/- {st['rare_class_mean_recall_std']:.4f} | "
                f"{st['backdoor_asr_mean']:.4f} +/- {st['backdoor_asr_std']:.4f} | "
                f"{st['atypical_acceptance_rate_mean']:.4f} | "
                f"{st['detection_f1_mean']:.4f} | "
                f"{st['energy_mj_mean']:.4f} | "
                f"{st['estimated_active_client_round_energy_mj_mean']:.4f} | "
                f"{st['estimated_total_system_energy_mj_mean']:.4f} | "
                f"{st['aggregation_cpu_time_sec_mean']:.4f} | "
                f"{st['aggregation_cpu_time_per_round_sec_mean']:.4f} | "
                f"{st['aggregation_wall_time_sec_mean']:.4f} | "
                f"{st['aggregation_wall_time_per_round_sec_mean']:.4f} | "
                f"{st['round_energy_efficiency_bits_per_j_mean']:.2f} |"
            )

    if best_defenses and best_defenses.get("pooled"):
        pooled = best_defenses["pooled"]
        overall_energy_leaders = pooled["best_mean_estimated_round_energy_efficiency"]
        if len(overall_energy_leaders) == len(pooled["mean_estimated_round_energy_efficiency_bits_per_j_by_defense"]):
            overall_energy_label = f"all {len(overall_energy_leaders)} evaluated defenses (tie)"
        elif len(overall_energy_leaders) > 1:
            overall_energy_label = f"tie: {', '.join(overall_energy_leaders)}"
        else:
            overall_energy_label = overall_energy_leaders[0]
        lines.extend([
            "",
            "## Best methods (selection criteria shown)",
            "",
            f"Overall mean Macro-F1 leader: **{', '.join(pooled['best_mean_macro_f1_tied_defenses'])}** "
            f"({pooled['best_mean_macro_f1_score']:.4f}; unweighted mean across attack scenarios).",
            f"Highest estimated round energy efficiency is tied across: "
            f"**{overall_energy_label}** "
            f"({pooled['best_mean_estimated_round_energy_efficiency_bits_per_j']:.2f} bits/J; "
            "simulator estimate, not device measurement). Defense aggregation cost is omitted, so no energy winner can be selected.",
            "",
            "| Attack | Best Macro-F1 defense | Best estimated energy-efficiency defense |",
            "| :--- | :--- | :--- |",
        ])
        for attack_name, winners in best_defenses.get("per_attack", {}).items():
            attack_energy_leaders = winners["best_estimated_round_energy_efficiency"]
            if len(attack_energy_leaders) == len(summary_by_cell[attack_name]):
                attack_energy_label = f"tie across all {len(attack_energy_leaders)}"
            elif len(attack_energy_leaders) > 1:
                attack_energy_label = f"tie: {', '.join(attack_energy_leaders)}"
            else:
                attack_energy_label = attack_energy_leaders[0]
            lines.append(
                f"| {attack_name} | {', '.join(winners['best_macro_f1'])} | "
                f"{attack_energy_label} |"
            )

    if availability_impact:
        lines.extend([
            "",
            "## Paired availability impact by defense",
            "",
            "Mean differences are DoS availability minus no-attack control, paired by seed. Unavailable clients consume no simulated training/transmission energy; the estimated decrease is not an attack-efficiency benefit. Network flooding overhead and device power are not modeled.",
            "",
            "| Defense | Paired seeds | Macro-F1 delta (95% CI) | Holm p | Est. system energy delta (mJ) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for defense_name, impact in availability_impact.items():
            macro = impact["metrics"].get("macro_f1", {})
            energy = impact["metrics"].get("estimated_total_system_energy_mj", {})
            lines.append(
                f"| {defense_name} | {len(impact['paired_seeds'])} | "
                f"{macro.get('mean_diff', float('nan')):+.4f} "
                f"[{macro.get('ci_low', float('nan')):+.4f}, {macro.get('ci_high', float('nan')):+.4f}] | "
                f"{macro.get('wilcoxon_p_holm_across_defenses_and_metrics', float('nan')):.4g} | "
                f"{energy.get('mean_diff', float('nan')):+.4f} |"
            )

    lines.extend([
        "",
        f"## Pairwise Wilcoxon, TOST, and Bootstrap CI ({proposed_defense} vs Baselines)",
        "",
        "| Attack | Baseline | Metric | Mean Diff | 95% Bootstrap CI | Wilcoxon p (Holm) | TOST p |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ])
    for atk, comp_map in comparisons.items():
        for comp_name, metric_map in comp_map.items():
            for m_key, s in metric_map.items():
                diff_val = float(s.get("mean_diff", 0.0))
                ci_low = s.get("ci_low", s.get("bootstrap_ci_lower", s.get("ci_lower", 0.0)))
                ci_high = s.get("ci_high", s.get("bootstrap_ci_upper", s.get("ci_upper", 0.0)))
                if "bootstrap_ci" in s and isinstance(s["bootstrap_ci"], (list, tuple)) and len(s["bootstrap_ci"]) == 2:
                    ci_low, ci_high = s["bootstrap_ci"]
                w_p = float(s.get("wilcoxon_p_holm", s.get("wilcoxon_p", 1.0)))
                tost_p = float(s.get("tost_p", s.get("p_tost", 1.0)))
                lines.append(
                    f"| {atk} | {comp_name} | {m_key} | {diff_val:+.4f} | "
                    f"[{float(ci_low):+.4f}, {float(ci_high):+.4f}] | {w_p:.4e} | {tost_p:.4e} |"
                )
    return "\n".join(lines) + "\n"


def _init_worker() -> None:
    """Pins BLAS/OMP/PyTorch threads to 1 in each worker to prevent oversubscription stalls."""
    for env_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[env_var] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def _run_trial_worker(task_item: Any) -> Any:
    """ProcessPoolExecutor worker executing one deterministic trial with 1 thread."""
    torch.set_num_threads(1)
    if isinstance(task_item, tuple) and len(task_item) == 2 and isinstance(task_item[0], int):
        idx, kwargs = task_item
        return idx, run_single_trial(**kwargs)
    return run_single_trial(**task_item)


def run_benchmark_suite(
    defenses: Sequence[str],
    attacks: Sequence[str],
    seeds: Sequence[int],
    dataset_name: str = "6g_iot_netflow",
    n_samples: int = 3000,
    n_features: int = 48,
    num_clients: int = 10,
    num_malicious: int = 2,
    alpha: float = 0.3,
    num_rounds: int = 6,
    local_epochs: int = 2,
    model_type: str = "residual_mlp",
    slice_type: str = "URLLC",
    compressions: Sequence[str] = ("none", "topk"),
    slice_profiles: Sequence[str] = ALL_SLICE_PROFILES,
    output_dir: str = "results",
    verbose: bool = True,
    workers: int = 1,
    defense_overrides_by_name: Optional[Dict[str, Dict[str, Any]]] = None,
    proposed_defense: Optional[str] = None,
) -> Dict[str, Any]:
    """Runs the full multi-seed benchmark matrix and writes JSON and Markdown outputs."""
    t0 = time.time()
    comp_list = list(dict.fromkeys(compressions)) if compressions else ["none"]
    profile_list = list(dict.fromkeys([slice_type] + list(slice_profiles)))

    records_by_compression: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]] = {}
    summary_by_compression: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
    comparisons_by_compression: Dict[str, Dict[str, Any]] = {}
    summary_by_slice_profile: Dict[str, Dict[str, Any]] = {}

    proposed_def = proposed_defense or (
        "facs_fl"
        if "facs_fl" in defenses
        else ("cr_sac" if "cr_sac" in defenses else defenses[-1])
    )
    if proposed_def not in defenses:
        raise ValueError(f"proposed_defense {proposed_def!r} must be included in defenses")
    defense_overrides_by_name = defense_overrides_by_name or {}

    task_specs: List[Tuple[str, str, str, int, Dict[str, Any]]] = []
    for comp_mode in comp_list:
        for atk in attacks:
            for def_name in defenses:
                for seed in seeds:
                    task_specs.append((
                        comp_mode,
                        atk,
                        def_name,
                        seed,
                        {
                            "defense_name": def_name,
                            "attack_name": atk,
                            "seed": seed,
                            "dataset_name": dataset_name,
                            "n_samples": n_samples,
                            "n_features": n_features,
                            "num_clients": num_clients,
                            "num_malicious": num_malicious,
                            "alpha": alpha,
                            "num_rounds": num_rounds,
                            "local_epochs": local_epochs,
                            "model_type": model_type,
                            "slice_type": slice_type,
                            "compression": comp_mode,
                            "slice_profiles": profile_list,
                            "defense_overrides": defense_overrides_by_name.get(def_name),
                        },
                    ))

    total_tasks = len(task_specs)
    trial_results: List[Optional[Dict[str, Any]]] = [None] * total_tasks
    if int(workers) > 1 and total_tasks > 1:
        max_workers = min(int(workers), total_tasks)
        max_in_flight = max(max_workers, min(total_tasks, max_workers * 2))
        progress_step = max(1, max_workers)
        completed_count = 0
        next_idx = 0
        with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker) as pool:
            in_flight = {}
            while next_idx < total_tasks and len(in_flight) < max_in_flight:
                fut = pool.submit(_run_trial_worker, (next_idx, task_specs[next_idx][4]))
                in_flight[fut] = next_idx
                next_idx += 1

            while in_flight:
                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    in_flight.pop(fut)
                    res_idx, res = fut.result()
                    trial_results[res_idx] = res
                    completed_count += 1
                    if next_idx < total_tasks:
                        new_fut = pool.submit(_run_trial_worker, (next_idx, task_specs[next_idx][4]))
                        in_flight[new_fut] = next_idx
                        next_idx += 1
                    if verbose and (completed_count % progress_step == 0 or completed_count == total_tasks):
                        elapsed = time.time() - t0
                        rate = completed_count / max(elapsed, 1e-6)
                        eta = (total_tasks - completed_count) / max(rate, 1e-6)
                        print(
                            f"[Benchmark Progress] {completed_count}/{total_tasks} trials "
                            f"({100.0 * completed_count / total_tasks:.1f}%) | "
                            f"elapsed={elapsed:.1f}s | eta={eta:.1f}s",
                            flush=True,
                        )
    else:
        torch.set_num_threads(1)
        for idx, spec in enumerate(task_specs):
            trial_results[idx] = run_single_trial(**spec[4])
            if verbose and (((idx + 1) % max(1, min(10, total_tasks))) == 0 or (idx + 1) == total_tasks):
                elapsed = time.time() - t0
                print(
                    f"[Benchmark Progress] {idx + 1}/{total_tasks} trials "
                    f"({100.0 * (idx + 1) / total_tasks:.1f}%) | elapsed={elapsed:.1f}s",
                    flush=True,
                )

    for comp_mode in comp_list:
        records_by_compression[comp_mode] = {atk: {d: [] for d in defenses} for atk in attacks}

    for (comp_mode, atk, def_name, _seed, _kw), res in zip(task_specs, trial_results):
        if res is None:
            raise RuntimeError(f"Missing trial result for ({comp_mode}, {atk}, {def_name})")
        records_by_compression[comp_mode][atk][def_name].append(res)

    for comp_mode in comp_list:
        records_by_cell = records_by_compression[comp_mode]
        summary_by_cell: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for atk in attacks:
            summary_by_cell[atk] = {}
            for def_name in defenses:
                trials = records_by_cell[atk][def_name]
                summary = summarize_trial_group(trials)
                summary_by_cell[atk][def_name] = summary
                if verbose:
                    print(
                        f"[{comp_mode} | {atk} | {def_name}] Macro-F1={summary['macro_f1_mean']:.4f} "
                        f"RareRec={summary['rare_class_mean_recall_mean']:.4f} "
                        f"ASR={summary['backdoor_asr_mean']:.4f} "
                        f"AtypAcc={summary['atypical_acceptance_rate_mean']:.4f} "
                        f"DetF1={summary['detection_f1_mean']:.4f}",
                        flush=True,
                    )

        summary_by_compression[comp_mode] = summary_by_cell
        comparisons_by_compression[comp_mode] = build_statistical_comparisons(
            records_by_cell=records_by_cell,
            proposed_defense=proposed_def,
        )
        summary_by_slice_profile[comp_mode] = summarize_slice_telemetry(
            records_by_cell=records_by_cell,
            slice_profiles=profile_list,
        )

    primary_comp = "none" if "none" in comp_list else comp_list[0]
    primary_records = records_by_compression[primary_comp]
    primary_summary = summary_by_compression[primary_comp]
    primary_comparisons = comparisons_by_compression[primary_comp]
    primary_availability_impact = build_availability_impact(primary_records)
    primary_best_defenses = select_best_defenses(primary_summary)
    dataset_status = inspect_nftoniotv2_dir("nftoniotv2")
    elapsed_sec = time.time() - t0
    first_trial = next(
        (
            trials[0]
            for attack_records in primary_records.values()
            for trials in attack_records.values()
            if trials
        ),
        {},
    )
    dataset_class_names = first_trial.get("dataset_class_names", {})

    payload = {
        "config": {
            "defenses": list(defenses),
            "proposed_defense": proposed_def,
            "defense_overrides_by_name": defense_overrides_by_name,
            "attacks": list(attacks),
            "seeds": list(seeds),
            "dataset": dataset_name,
            "dataset_class_names": dataset_class_names,
            "n_samples": int(n_samples),
            "n_features": int(n_features),
            "num_clients": int(num_clients),
            "num_malicious": int(num_malicious),
            "alpha": float(alpha),
            "num_rounds": int(num_rounds),
            "dos_simulation_scope": (
                "in-process simulated client-update unavailability; no network traffic generated"
            ),
            "mqtt_scope": (
                "MQTT labels are synthetic only when present; no live MQTT client or broker is used"
            ),
            "local_epochs": int(local_epochs),
            "model_type": model_type,
            "slice_type": slice_type,
            "slice_profiles": profile_list,
            "compressions": comp_list,
            "primary_compression": primary_comp,
            "elapsed_sec": elapsed_sec,
        },
        "dataset_status": dataset_status,
        "summary_by_attack": primary_summary,
        "summary_by_compression": summary_by_compression,
        "summary_by_slice_profile": summary_by_slice_profile,
        "statistical_comparisons": primary_comparisons,
        "statistical_comparisons_by_compression": comparisons_by_compression,
        "availability_impact_by_defense": primary_availability_impact,
        "best_defense_selection": primary_best_defenses,
        "per_seed_records": primary_records,
        "per_seed_records_by_compression": records_by_compression,
    }

    os.makedirs(output_dir, exist_ok=True)
    bench_path = os.path.join(output_dir, "6g_comprehensive_benchmark.json")
    with open(bench_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    sig_json_path = os.path.join(output_dir, "6g_statistical_significance_table.json")
    with open(sig_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": payload["config"],
                "dataset_status": dataset_status,
                "summary_by_attack": primary_summary,
                "summary_by_compression": summary_by_compression,
                "statistical_comparisons": primary_comparisons,
                "statistical_comparisons_by_compression": comparisons_by_compression,
            },
            f,
            indent=2,
        )

    sig_md_path = os.path.join(output_dir, "6g_statistical_significance_table.md")
    md_text = format_significance_markdown(
        summary_by_cell=primary_summary,
        comparisons=primary_comparisons,
        proposed_defense=proposed_def,
        availability_impact=primary_availability_impact,
        best_defenses=primary_best_defenses,
        experiment_config=payload["config"],
    )
    with open(sig_md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    if verbose:
        print(f"Completed benchmark in {elapsed_sec:.2f}s. Saved outputs to {output_dir}.", flush=True)

    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 6G Comprehensive Federated IDS Benchmark")
    parser.add_argument("--defenses", nargs="+", default=ALL_DEFENSES, choices=ALL_DEFENSES)
    parser.add_argument("--attacks", nargs="+", default=DEFAULT_ATTACKS, choices=ALL_ATTACKS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[3001, 3002, 3003, 3004, 3005])
    parser.add_argument("--dataset", type=str, default="6g_iot_netflow")
    parser.add_argument("--samples", type=int, default=3000)
    parser.add_argument("--features", type=int, default=48)
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--malicious-clients", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--model-type", type=str, default="residual_mlp", choices=["mlp", "residual_mlp"])
    parser.add_argument("--slice-type", type=str, default="URLLC", choices=ALL_SLICE_PROFILES)
    parser.add_argument("--slice-profiles", nargs="+", default=ALL_SLICE_PROFILES, choices=ALL_SLICE_PROFILES)
    parser.add_argument("--compressions", nargs="+", default=ALL_COMPRESSION_MODES, choices=ALL_COMPRESSION_MODES)
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--proposed-defense", choices=ALL_DEFENSES)
    parser.add_argument(
        "--defense-overrides-file",
        type=str,
        help="JSON object mapping defense names to parameter override objects",
    )
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--quick", action="store_true", help="Fast smoke preset (2 seeds, 2 rounds, 1500 samples)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = args.seeds[:2] if args.quick else args.seeds
    rounds = 2 if args.quick else args.rounds
    local_epochs = 1 if args.quick else args.local_epochs
    samples = min(args.samples, 1500) if args.quick else args.samples
    attacks = args.attacks[:3] if args.quick else args.attacks
    if args.quick and "dos_availability" in args.attacks:
        attacks = list(dict.fromkeys(attacks + ["dos_availability"]))

    defense_overrides_by_name: Dict[str, Dict[str, Any]] = {}
    if args.defense_overrides_file:
        with open(args.defense_overrides_file, "r", encoding="utf-8") as f:
            loaded_overrides = json.load(f)
        if not isinstance(loaded_overrides, dict) or any(
            not isinstance(name, str) or not isinstance(values, dict)
            for name, values in loaded_overrides.items()
        ):
            raise ValueError(
                "defense override file must be a JSON object mapping names to objects"
            )
        unknown_defenses = set(loaded_overrides) - set(ALL_DEFENSES)
        if unknown_defenses:
            raise ValueError(
                f"Unknown defenses in override file: {sorted(unknown_defenses)}"
            )
        defense_overrides_by_name = loaded_overrides

    run_benchmark_suite(
        defenses=args.defenses,
        attacks=attacks,
        seeds=seeds,
        dataset_name=args.dataset,
        n_samples=samples,
        n_features=args.features,
        num_clients=args.clients,
        num_malicious=args.malicious_clients,
        alpha=args.alpha,
        num_rounds=rounds,
        local_epochs=local_epochs,
        model_type=args.model_type,
        slice_type=args.slice_type,
        compressions=args.compressions,
        slice_profiles=args.slice_profiles,
        output_dir=args.output_dir,
        verbose=True,
        workers=args.workers,
        defense_overrides_by_name=defense_overrides_by_name,
        proposed_defense=args.proposed_defense,
    )


if __name__ == "__main__":
    main()
