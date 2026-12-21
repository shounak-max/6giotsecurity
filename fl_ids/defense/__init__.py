"""Robust aggregators and defense modules."""

from fl_ids.defense.base import BaseAggregator
from fl_ids.defense.fedavg import FedAvg
from fl_ids.defense.coordinate_filters import TrimmedMean, CoordinateMedian
from fl_ids.defense.distance_filters import MultiKrum, FoolsGold
from fl_ids.defense.trust_filters import FLTrust, RepGuard
from fl_ids.defense.compression import SketchCompressor
from fl_ids.defense.pareto_optimizer import MultiObjectiveParetoOptimizer
from fl_ids.defense.cr_sac import (
    CoherenceRestoredSpectralAngularConsensus,
    CoherenceRestoredSpectralAngularConsensusNoMomentum,
)
from fl_ids.defense.facs_fl import FaCSFL
from fl_ids.defense.conformal_attribution import ConformalAttributionGate
from fl_ids.defense.classwise_risk_guard import ClasswiseRiskGuard

__all__ = [
    "BaseAggregator",
    "FedAvg",
    "TrimmedMean",
    "CoordinateMedian",
    "MultiKrum",
    "FoolsGold",
    "FLTrust",
    "RepGuard",
    "SketchCompressor",
    "MultiObjectiveParetoOptimizer",
    "CoherenceRestoredSpectralAngularConsensus",
    "CoherenceRestoredSpectralAngularConsensusNoMomentum",
    "FaCSFL",
    "ConformalAttributionGate",
    "ClasswiseRiskGuard",
]


