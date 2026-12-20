"""Data loading, preprocessing, partitioning, and leakage canary utilities."""

from fl_ids.data.preprocessor import LeakageFreePreprocessor
from fl_ids.data.canary import NaiveBayesCanary
from fl_ids.data.partitioner import DirichletPartitioner
from fl_ids.data.synthetic import generate_synthetic_netflow
from fl_ids.data.synthetic_6g import (
    CLASS_NAMES_6G,
    RARE_CLASSES_6G,
    SLICE_PROFILES_6G,
    generate_6g_iot_netflow,
)
from fl_ids.data.nftoniot import (
    inspect_nftoniotv2_availability,
    load_nf_ton_iot_v2,
)

__all__ = [
    "LeakageFreePreprocessor",
    "NaiveBayesCanary",
    "DirichletPartitioner",
    "generate_synthetic_netflow",
    "generate_6g_iot_netflow",
    "CLASS_NAMES_6G",
    "RARE_CLASSES_6G",
    "SLICE_PROFILES_6G",
    "load_nf_ton_iot_v2",
    "inspect_nftoniotv2_availability",
]
