"""
Factory registries and YAML configuration builders for 6G FL-IDS federation.
Provides lazy, reflection-safe resolution of models, attacks, defenses, and datasets
without introducing tight coupling or breaking backward compatibility.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import importlib
import inspect
import pkgutil

import numpy as np
import torch
import torch.nn as nn
import yaml

from fl_ids.attacks.base import BaseAttack
from fl_ids.defense.base import BaseAggregator
from fl_ids.defense.compression import SketchCompressor


MODEL_SPECS: Dict[str, Tuple[str, ...]] = {
    "mlp": ("EdgeIDSMLP",),
    "edge_ids_mlp": ("EdgeIDSMLP",),
    "edgeidsmlp": ("EdgeIDSMLP",),
    "residual_mlp": ("EdgeResidualIDSNet",),
    "residual": ("EdgeResidualIDSNet",),
    "edge_residual_ids_net": ("EdgeResidualIDSNet",),
    "edgeresidualidsnet": ("EdgeResidualIDSNet",),
}

ATTACK_SPECS: Dict[str, Optional[Tuple[str, ...]]] = {
    "none": None,
    "clean": None,
    "sign_flip": ("SignFlipAttack",),
    "signflip": ("SignFlipAttack",),
    "label_flip": ("LabelFlipAttack",),
    "labelflip": ("LabelFlipAttack",),
    "random_noise": ("RandomNoiseAttack",),
    "noise": ("RandomNoiseAttack",),
    "backdoor": ("AdditiveBackdoorAttack",),
    "additive_backdoor": ("AdditiveBackdoorAttack",),
    "adaptive": ("AdaptiveAttacker",),
    "mimicry": ("AtypicalMimicryAttack", "MimicryAttack"),
    "subspace_aware": ("SubspaceAwareBackdoorAttack", "SubspaceAwareAttack"),
    "subspaceaware": ("SubspaceAwareBackdoorAttack", "SubspaceAwareAttack"),
    "subspace": ("SubspaceAwareBackdoorAttack", "SubspaceAwareAttack"),
    "alie": ("ALIEAttack", "AlieAttack"),
    "ipm": ("IPMAttack", "IpmAttack"),
    "min_max": ("MinMaxAttack",),
    "minmax": ("MinMaxAttack",),
    "min_sum": ("MinSumAttack",),
    "minsum": ("MinSumAttack",),
    "dba": ("DBABackdoorAttack", "DBAAttack"),
    "distributed_backdoor": ("DBABackdoorAttack", "DBAAttack"),
    "sybil": ("SybilCollusionAttack", "SybilAttack"),
    "sybil_collusion": ("SybilCollusionAttack", "SybilAttack"),
    "free_rider": ("FreeRiderAttack",),
    "freerider": ("FreeRiderAttack",),
    "slow_drift": ("SlowDriftCamouflageAttack", "SlowDriftAttack"),
    "slowdrift": ("SlowDriftCamouflageAttack", "SlowDriftAttack"),
    "slow_drift_camouflage": ("SlowDriftCamouflageAttack", "SlowDriftAttack"),
    "privacy_leakage_probe": ("PrivacyLeakageProbeAttack", "PrivacyLeakageProbe", "PrivacyLeakageAttack"),
    "privacyleakageprobe": ("PrivacyLeakageProbeAttack", "PrivacyLeakageProbe", "PrivacyLeakageAttack"),
    "privacy_probe": ("PrivacyLeakageProbeAttack", "PrivacyLeakageProbe", "PrivacyLeakageAttack"),
    "privacy_leakage": ("PrivacyLeakageProbeAttack", "PrivacyLeakageProbe", "PrivacyLeakageAttack"),
    "ddos": ("DDoSPoisoningAttack",),
    "ddos_poisoning": ("DDoSPoisoningAttack",),
    "ddos_evasion": ("DDoSPoisoningAttack",),
    "mqtt": ("MQTTPoisoningAttack",),
    "mqtt_poisoning": ("MQTTPoisoningAttack",),
    "mqtt_evasion": ("MQTTPoisoningAttack",),
    "6g_slice_flooding": ("SliceFloodingBackdoorAttack",),
    "6g_slice_flooding_backdoor": ("SliceFloodingBackdoorAttack",),
    "slice_flooding": ("SliceFloodingBackdoorAttack",),
    "slice_flooding_backdoor": ("SliceFloodingBackdoorAttack",),
}

CANONICAL_ATTACK_ALIASES: Dict[str, str] = {
    "none": "none",
    "clean": "clean",
    "sign_flip": "sign_flip",
    "signflip": "sign_flip",
    "label_flip": "label_flip",
    "labelflip": "label_flip",
    "random_noise": "random_noise",
    "noise": "random_noise",
    "backdoor": "backdoor",
    "additive_backdoor": "backdoor",
    "dba": "dba",
    "distributed_backdoor": "dba",
    "alie": "alie",
    "ipm": "ipm",
    "min_max": "min_max",
    "minmax": "min_max",
    "min_sum": "min_sum",
    "minsum": "min_sum",
    "sybil": "sybil",
    "sybil_collusion": "sybil",
    "free_rider": "free_rider",
    "freerider": "free_rider",
    "slow_drift": "slow_drift",
    "slowdrift": "slow_drift",
    "slow_drift_camouflage": "slow_drift",
    "adaptive": "adaptive",
    "subspace_aware": "subspace_aware",
    "subspaceaware": "subspace_aware",
    "subspace": "subspace_aware",
    "mimicry": "mimicry",
    "privacy_leakage_probe": "privacy_leakage_probe",
    "privacyleakageprobe": "privacy_leakage_probe",
    "privacy_probe": "privacy_leakage_probe",
    "privacy_leakage": "privacy_leakage_probe",
    "ddos": "ddos",
    "ddos_poisoning": "ddos",
    "ddos_evasion": "ddos",
    "mqtt": "mqtt",
    "mqtt_poisoning": "mqtt",
    "mqtt_evasion": "mqtt",
    "6g_slice_flooding": "6g_slice_flooding",
    "6g_slice_flooding_backdoor": "6g_slice_flooding",
    "slice_flooding": "6g_slice_flooding",
    "slice_flooding_backdoor": "6g_slice_flooding",
}

PRIVACY_PROBE_ATTACK_TYPES = {
    "privacy_leakage_probe",
    "privacyleakageprobe",
    "privacy_probe",
    "privacy_leakage",
}

COMPRESSION_SPECS: Dict[str, Optional[str]] = {
    "none": None,
    "off": None,
    "disabled": None,
    "topk": "topk",
    "top_k": "topk",
    "top-k": "topk",
    "sign": "sign",
}

SLICE_NAMES_6G: Dict[str, str] = {
    "urllc": "URLLC",
    "embb": "eMBB",
    "mmtc": "mMTC",
}

DEFENSE_SPECS: Dict[str, Tuple[str, ...]] = {
    "fedavg": ("FedAvg",),
    "trimmed_mean": ("TrimmedMean",),
    "coordinate_median": ("CoordinateMedian",),
    "median": ("CoordinateMedian",),
    "multikrum": ("MultiKrum",),
    "multi_krum": ("MultiKrum",),
    "foolsgold": ("FoolsGold",),
    "fltrust": ("FLTrust",),
    "repguard": ("RepGuard",),
    "cr_sac": ("CoherenceRestoredSpectralAngularConsensus",),
    "cr_sac_no_momentum": ("CoherenceRestoredSpectralAngularConsensusNoMomentum",),
    "cag": ("ConformalAttributionGate",),
    "facs_fl": ("FaCSFL",),
    "classwise_risk_guard": ("ClasswiseRiskGuard",),
}

COHORT_ATTACK_TYPES = {
    "alie",
    "ipm",
    "min_max",
    "minmax",
    "min_sum",
    "minsum",
    "sybil",
    "sybil_collusion",
}


def _resolve_symbol_in_package(package_name: str, candidate_names: Sequence[str]) -> Any:
    """Resolves a class or function from a package __init__ or any of its submodules."""
    pkg = importlib.import_module(package_name)
    for name in candidate_names:
        attr = getattr(pkg, name, None)
        if attr is not None:
            return attr

    if hasattr(pkg, "__path__"):
        for _, mod_name, _ in pkgutil.iter_modules(pkg.__path__, f"{package_name}."):
            mod = importlib.import_module(mod_name)
            for name in candidate_names:
                attr = getattr(mod, name, None)
                if attr is not None:
                    return attr

    raise ImportError(
        f"Could not resolve any of {list(candidate_names)} in package '{package_name}'."
    )


def _filter_init_kwargs(cls: type, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Filters keyword arguments to those accepted by cls.__init__."""
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params and k != "self"}


def list_supported_models() -> List[str]:
    """Returns canonical supported model keys."""
    return ["mlp", "residual_mlp"]


def list_supported_attacks() -> List[str]:
    """Returns canonical supported attack keys."""
    return [
        "clean",
        "none",
        "backdoor",
        "dba",
        "alie",
        "ipm",
        "min_max",
        "min_sum",
        "sybil",
        "free_rider",
        "slow_drift",
        "adaptive",
        "subspace_aware",
        "mimicry",
        "privacy_leakage_probe",
        "sign_flip",
        "label_flip",
        "random_noise",
        "ddos",
        "mqtt",
        "6g_slice_flooding",
    ]


def list_supported_compressions() -> List[str]:
    """Returns canonical supported gradient compression keys."""
    return ["none", "topk"]


def list_supported_slices() -> List[str]:
    """Returns canonical supported 6G network slice names."""
    return ["URLLC", "eMBB", "mMTC"]


def normalize_attack_name(attack_type: Optional[str]) -> str:
    """Normalizes an attack alias or PascalCase name to its canonical registry key."""
    if attack_type is None:
        return "none"
    key = attack_type.strip().lower().replace("-", "_")
    if key in CANONICAL_ATTACK_ALIASES:
        return CANONICAL_ATTACK_ALIASES[key]
    compact = key.replace("_", "")
    return CANONICAL_ATTACK_ALIASES.get(compact, key)


def is_privacy_probe_attack(attack_type: Optional[str]) -> bool:
    """Returns True when the configured threat regime activates privacy leakage probing."""
    if attack_type is None:
        return False
    return normalize_attack_name(attack_type) == "privacy_leakage_probe"


def normalize_slice_type(slice_type: Optional[str]) -> str:
    """Normalizes a 6G slice name to canonical URLLC, eMBB, or mMTC."""
    key = (slice_type or "URLLC").strip().lower()
    if key not in SLICE_NAMES_6G:
        raise ValueError(
            f"Unknown slice_type '{slice_type}'. Supported: {list_supported_slices()}"
        )
    return SLICE_NAMES_6G[key]


def create_compressor(
    method: Optional[str] = "none",
    ratio: float = 0.05,
    enabled: Optional[bool] = None,
    **kwargs: Any,
) -> Optional[SketchCompressor]:
    """Instantiates a gradient compressor from canonical compression settings (none vs topk)."""
    if enabled is False:
        return None
    key = (method if method is not None else ("topk" if enabled is True else "none")).strip().lower()
    if key not in COMPRESSION_SPECS:
        raise ValueError(
            f"Unknown compression method '{method}'. Supported: {list_supported_compressions()}"
        )
    resolved_method = COMPRESSION_SPECS[key]
    if resolved_method is None:
        return None
    comp_ratio = float(kwargs.get("compression_ratio", ratio))
    return SketchCompressor(method=resolved_method, compression_ratio=comp_ratio)


def list_supported_defenses() -> List[str]:
    """Returns canonical supported defense keys."""
    return [
        "fedavg",
        "trimmed_mean",
        "coordinate_median",
        "multikrum",
        "foolsgold",
        "fltrust",
        "repguard",
        "cr_sac",
        "cr_sac_no_momentum",
        "cag",
        "facs_fl",
        "classwise_risk_guard",
    ]


def create_model(
    model_type: str = "mlp",
    input_dim: int = 40,
    num_classes: int = 10,
    **kwargs: Any,
) -> nn.Module:
    """Instantiates an edge IDS neural model from the model registry."""
    key = (model_type or "mlp").strip().lower()
    if key not in MODEL_SPECS:
        raise ValueError(
            f"Unknown model_type '{model_type}'. Supported: {list_supported_models()}"
        )
    model_cls = _resolve_symbol_in_package("fl_ids.models", MODEL_SPECS[key])
    init_kwargs = {"input_dim": input_dim, "num_classes": num_classes, **kwargs}
    filtered = _filter_init_kwargs(model_cls, init_kwargs)
    return model_cls(**filtered)


def create_attack(
    attack_type: Optional[str],
    **kwargs: Any,
) -> Optional[BaseAttack]:
    """Instantiates an attack generator from the attack registry."""
    if attack_type is None:
        return None
    key = attack_type.strip().lower().replace("-", "_")
    if key not in ATTACK_SPECS:
        compact = key.replace("_", "")
        if compact in ATTACK_SPECS:
            key = compact
        else:
            raise ValueError(
                f"Unknown attack_type '{attack_type}'. Supported: {list_supported_attacks()}"
            )
    candidates = ATTACK_SPECS[key]
    if candidates is None:
        return None

    try:
        attack_cls = _resolve_symbol_in_package("fl_ids.attacks", candidates)
    except ImportError:
        # Privacy leakage probing can run passively without client weight poisoning
        if key in PRIVACY_PROBE_ATTACK_TYPES:
            return None
        raise

    canonical_key = normalize_attack_name(key)
    if canonical_key == "adaptive" and kwargs.get("base_attack") is None:
        base_cls = _resolve_symbol_in_package("fl_ids.attacks", ("AdditiveBackdoorAttack",))
        base_kwargs = _filter_init_kwargs(base_cls, kwargs)
        kwargs = dict(kwargs)
        kwargs["base_attack"] = base_cls(**base_kwargs)

    filtered = _filter_init_kwargs(attack_cls, kwargs)
    return attack_cls(**filtered)


def create_defense(
    defense_name: str,
    **kwargs: Any,
) -> BaseAggregator:
    """Instantiates a robust aggregator from the defense registry."""
    key = (defense_name or "fedavg").strip().lower().replace("-", "_")
    if key not in DEFENSE_SPECS:
        raise ValueError(
            f"Unknown defense '{defense_name}'. Supported: {list_supported_defenses()}"
        )
    defense_cls = _resolve_symbol_in_package("fl_ids.defense", DEFENSE_SPECS[key])
    filtered = _filter_init_kwargs(defense_cls, kwargs)
    return defense_cls(**filtered)


def load_dataset_from_config(
    dataset_cfg: Dict[str, Any],
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Loads dataset features, integer labels, and metadata from a dataset config block."""
    name = str(dataset_cfg.get("name", "synthetic_netflow")).strip().lower()
    n_samples = int(dataset_cfg.get("samples", 3000))
    n_features = int(dataset_cfg.get("features", 40))

    if name in {"synthetic_6g", "6g", "synthetic_6g_iot"}:
        gen_fn = _resolve_symbol_in_package("fl_ids.data", ("generate_6g_iot_netflow",))
        df, labels, meta = gen_fn(
            n_samples=n_samples,
            n_features=int(dataset_cfg.get("features", 48)),
            inject_placeholders=bool(dataset_cfg.get("inject_placeholders", False)),
            random_state=seed,
        )
        return df.to_numpy(dtype=np.float32), labels, meta

    if name in {"nf_ton_iot_v2", "nftoniotv2", "nf-ton-iot-v2"}:
        load_fn = _resolve_symbol_in_package("fl_ids.data", ("load_nf_ton_iot_v2",))
        df, labels, meta = load_fn(
            n_samples=n_samples,
            binary=bool(dataset_cfg.get("binary", False)),
            random_state=seed,
        )
        return df.to_numpy(dtype=np.float32), labels, meta

    if name in {"synthetic_netflow", "synthetic"}:
        gen_fn = _resolve_symbol_in_package("fl_ids.data", ("generate_synthetic_netflow",))
        df, labels, meta = gen_fn(
            n_samples=n_samples,
            n_features=n_features,
            random_state=seed,
        )
        return df.to_numpy(dtype=np.float32), labels, meta

    raise ValueError(
        f"Unknown dataset name '{name}'. Supported: synthetic_netflow, synthetic_6g, nf_ton_iot_v2"
    )


def load_experiment_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Loads and validates a YAML experiment configuration file."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Experiment config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(cfg).__name__}")
    return cfg


def build_simulator_from_config(
    config: Union[Dict[str, Any], str, Path],
) -> Tuple[Any, Dict[str, Any]]:
    """
    Constructs a full FederatedSimulator and metadata context from a YAML config dict or path.
    Preserves leakage-free disjoint root extraction and train-only feature scaling.
    """
    if isinstance(config, (str, Path)):
        cfg = load_experiment_config(config)
    else:
        cfg = config

    exp_cfg = cfg.get("experiment", {})
    dataset_cfg = cfg.get("dataset", {})
    model_cfg = cfg.get("model", {})
    fed_cfg = cfg.get("federation", {})
    threat_cfg = cfg.get("threat_model", {})
    defense_cfg = cfg.get("defense", {})
    comp_cfg = cfg.get("compression", {})
    edge_cfg = cfg.get("edge_6g", {})
    privacy_cfg = cfg.get("privacy_probe", {})

    seed = int(exp_cfg.get("seed", 42))
    device = str(exp_cfg.get("device", "cpu"))
    np.random.seed(seed)
    torch.manual_seed(seed)

    X, y, data_meta = load_dataset_from_config(dataset_cfg, seed=seed)

    preproc_cls = _resolve_symbol_in_package("fl_ids.data", ("LeakageFreePreprocessor",))
    partitioner_cls = _resolve_symbol_in_package("fl_ids.data", ("DirichletPartitioner",))

    root_size = int(dataset_cfg.get("root_size", 100))
    X_clients, y_clients, X_root, y_root = preproc_cls.extract_disjoint_root_set(
        X, y, root_size=root_size, random_state=seed
    )

    test_fraction = float(dataset_cfg.get("test_fraction", 0.2))
    n_total_clients = len(X_clients)
    n_test = max(1, int(round(n_total_clients * test_fraction)))
    n_train = max(1, n_total_clients - n_test)

    # Fit scaler strictly on training split before transforming root and test splits
    preproc = preproc_cls(random_state=seed)
    X_train_raw, y_train = X_clients[:n_train], y_clients[:n_train]
    X_test_raw, y_test = X_clients[n_train:], y_clients[n_train:]

    X_train = preproc.fit_transform(X_train_raw)
    X_test = preproc.transform(X_test_raw)
    X_root_scaled = preproc.transform(X_root)

    num_clients = int(fed_cfg.get("num_clients", 10))
    num_malicious = int(fed_cfg.get("num_malicious", 2))
    alpha = float(dataset_cfg.get("alpha", 0.3))
    rare_classes = list(data_meta.get("rare_classes", []))

    partitioner = partitioner_cls(num_clients=num_clients, alpha=alpha, random_state=seed)
    client_splits, part_meta = partitioner.partition(y_train, atypical_class_ids=rare_classes)

    model_type = str(model_cfg.get("type", "mlp"))
    model_kwargs = {k: v for k, v in model_cfg.items() if k != "type"}

    comp_enabled_cfg = comp_cfg.get("enabled", None)
    comp_method_cfg = comp_cfg.get(
        "method",
        "topk" if comp_enabled_cfg is True else "none",
    )
    comp_ratio = float(comp_cfg.get("ratio", 0.05))
    compressor = create_compressor(
        method=str(comp_method_cfg),
        ratio=comp_ratio,
        enabled=comp_enabled_cfg if comp_enabled_cfg is None else bool(comp_enabled_cfg),
    )

    attack_type = normalize_attack_name(threat_cfg.get("attack_type", "none"))
    is_clean_regime = attack_type in {"none", "clean"}
    is_priv_probe = is_privacy_probe_attack(attack_type)

    attack_kwargs = {k: v for k, v in threat_cfg.items() if k != "attack_type"}
    attack_kwargs.setdefault("random_state", seed)
    attack_kwargs.setdefault("seed", seed)
    attack_kwargs.setdefault("num_attackers", num_malicious)

    malicious_cids = list(range(min(num_malicious, num_clients)))
    shared_cohort_attack = None
    if not is_clean_regime and attack_type in COHORT_ATTACK_TYPES and malicious_cids:
        shared_cohort_attack = create_attack(attack_type, **attack_kwargs)

    from fl_ids.federation.client import FederatedClient
    from fl_ids.federation.server import FederatedServer
    from fl_ids.federation.simulator import FederatedSimulator

    clients: List[FederatedClient] = []
    first_attack = shared_cohort_attack
    for cid in range(num_clients):
        c_idxs = client_splits[cid]
        c_atk = None
        if cid in malicious_cids and not is_clean_regime:
            if shared_cohort_attack is not None:
                c_atk = shared_cohort_attack
            else:
                per_client_kwargs = dict(attack_kwargs)
                per_client_kwargs["attacker_idx"] = malicious_cids.index(cid)
                per_client_kwargs["client_rank"] = malicious_cids.index(cid)
                c_atk = create_attack(attack_type, **per_client_kwargs)
                if first_attack is None and c_atk is not None:
                    first_attack = c_atk

        clients.append(
            FederatedClient(
                client_id=cid,
                X_train=X_train[c_idxs],
                y_train=y_train[c_idxs],
                batch_size=int(fed_cfg.get("batch_size", 32)),
                local_epochs=int(fed_cfg.get("local_epochs", 1)),
                learning_rate=float(fed_cfg.get("learning_rate", 0.005)),
                attack=c_atk,
                compressor=compressor,
                device=device,
                model_type=model_type,
                model_kwargs=model_kwargs,
                num_classes=int(data_meta.get("num_classes", len(np.unique(y)))),
            )
        )

    defense_name = str(defense_cfg.get("name", "facs_fl"))
    defense_kwargs = {k: v for k, v in defense_cfg.items() if k != "name"}
    aggregator = create_defense(defense_name, **defense_kwargs)

    num_classes = int(data_meta.get("num_classes", len(data_meta.get("class_names", [])) or len(np.unique(y))))
    server = FederatedServer(
        input_dim=X_train.shape[1],
        num_classes=num_classes,
        aggregator=aggregator,
        X_root=X_root_scaled,
        y_root=y_root,
        device=device,
        model_type=model_type,
        model_kwargs=model_kwargs,
    )

    X_triggered_test = None
    if first_attack is not None:
        trigger_fn = getattr(first_attack, "apply_trigger", None)
        if not callable(trigger_fn) and hasattr(first_attack, "base_attack"):
            trigger_fn = getattr(first_attack.base_attack, "apply_trigger", None)
        if callable(trigger_fn):
            X_triggered_test = trigger_fn(X_test)

    active_malicious_cids = [c.client_id for c in clients if c.attack is not None]

    edge_enabled = bool(edge_cfg.get("enabled", False))
    normalized_edge_cfg = dict(edge_cfg)
    if edge_enabled:
        normalized_edge_cfg["slice_type"] = normalize_slice_type(edge_cfg.get("slice_type", "URLLC"))

    enable_privacy_probe = bool(privacy_cfg.get("enabled", False) or is_priv_probe)
    effective_privacy_cfg = dict(privacy_cfg) if enable_privacy_probe else None

    simulator = FederatedSimulator(
        server=server,
        clients=clients,
        X_test=X_test,
        y_test=y_test,
        X_triggered_test=X_triggered_test,
        atypical_client_ids=part_meta.get("atypical_clients", []),
        rare_class_ids=rare_classes,
        backdoor_target_class=int(threat_cfg.get("target_class", 0)),
        malicious_client_ids=active_malicious_cids,
        enable_6g_profiling=edge_enabled,
        edge_profile_config=normalized_edge_cfg if edge_enabled else None,
        enable_privacy_probe=enable_privacy_probe,
        privacy_probe_config=effective_privacy_cfg,
        include_extended_metrics=bool(exp_cfg.get("log_extended_metrics", False)),
    )

    context = {
        "dataset_meta": data_meta,
        "partition_meta": part_meta,
        "malicious_client_ids": active_malicious_cids,
        "attack_type": attack_type,
        "compression": {
            "enabled": compressor is not None,
            "method": getattr(compressor, "method", "none") if compressor is not None else "none",
            "ratio": comp_ratio,
        },
        "edge_6g_enabled": edge_enabled,
        "privacy_probe_enabled": enable_privacy_probe,
        "num_rounds": int(fed_cfg.get("num_rounds", 5)),
    }
    return simulator, context
