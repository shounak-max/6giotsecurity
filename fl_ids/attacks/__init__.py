"""Threat models and poisoning attack implementations."""

from fl_ids.attacks.base import BaseAttack
from fl_ids.attacks.byzantine import SignFlipAttack, LabelFlipAttack, RandomNoiseAttack
from fl_ids.attacks.backdoor import (
    AdditiveBackdoorAttack,
    DBABackdoorAttack,
    SliceFloodingBackdoorAttack,
)
from fl_ids.attacks.adaptive import AdaptiveAttacker
from fl_ids.attacks.mimicry import AtypicalMimicryAttack
from fl_ids.attacks.subspace_aware import SubspaceAwareBackdoorAttack
from fl_ids.attacks.coordinated import (
    ALIEAttack,
    IPMAttack,
    MinMaxAttack,
    MinSumAttack,
    SybilCollusionAttack,
)
from fl_ids.attacks.stealth import FreeRiderAttack, SlowDriftCamouflageAttack
from fl_ids.attacks.privacy import PrivacyLeakageProbe
from fl_ids.attacks.ddos import DDoSPoisoningAttack
from fl_ids.attacks.mqtt import MQTTPoisoningAttack

__all__ = [
    "BaseAttack",
    "SignFlipAttack",
    "LabelFlipAttack",
    "RandomNoiseAttack",
    "AdditiveBackdoorAttack",
    "DBABackdoorAttack",
    "SliceFloodingBackdoorAttack",
    "AdaptiveAttacker",
    "AtypicalMimicryAttack",
    "SubspaceAwareBackdoorAttack",
    "ALIEAttack",
    "IPMAttack",
    "MinMaxAttack",
    "MinSumAttack",
    "SybilCollusionAttack",
    "FreeRiderAttack",
    "SlowDriftCamouflageAttack",
    "PrivacyLeakageProbe",
    "DDoSPoisoningAttack",
    "MQTTPoisoningAttack",
]

