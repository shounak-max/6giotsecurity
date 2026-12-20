"""Federated learning simulation core."""

from fl_ids.federation.client import FederatedClient
from fl_ids.federation.server import FederatedServer
from fl_ids.federation.simulator import FederatedSimulator
from fl_ids.federation.registry import (
    create_model,
    create_attack,
    create_defense,
    create_compressor,
    load_dataset_from_config,
    load_experiment_config,
    build_simulator_from_config,
    list_supported_models,
    list_supported_attacks,
    list_supported_defenses,
    list_supported_compressions,
    list_supported_slices,
    normalize_attack_name,
    normalize_slice_type,
    is_privacy_probe_attack,
)

__all__ = [
    "FederatedClient",
    "FederatedServer",
    "FederatedSimulator",
    "create_model",
    "create_attack",
    "create_defense",
    "create_compressor",
    "load_dataset_from_config",
    "load_experiment_config",
    "build_simulator_from_config",
    "list_supported_models",
    "list_supported_attacks",
    "list_supported_defenses",
    "list_supported_compressions",
    "list_supported_slices",
    "normalize_attack_name",
    "normalize_slice_type",
    "is_privacy_probe_attack",
]
