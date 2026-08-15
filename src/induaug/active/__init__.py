"""Failure-driven active data augmentation."""

from .blind_spots import BlindSpotDetector
from .loop import ActiveAugmentationLoop, AugmentationRound
from .policy import GenerationPolicySolver
from .safety import FuseDecision, NegativeTransferFuse

__all__ = [
    "ActiveAugmentationLoop",
    "AugmentationRound",
    "BlindSpotDetector",
    "FuseDecision",
    "GenerationPolicySolver",
    "NegativeTransferFuse",
]
