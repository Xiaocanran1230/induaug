"""InduAug core algorithms.

The package keeps the public-benchmark baseline and the research model clearly
separated.  ``ResidualFewShotGenerator`` is runnable without a GPU, while the
optional ``models`` package contains a trainable latent conditional DiT core.
"""

from .ontology import ConstraintViolation, IndustrialOntology
from .types import (
    BlindSpot,
    DefectCondition,
    FailureRecord,
    GateDecision,
    GeneratedSample,
    GenerationPlanItem,
    QualityScores,
    Route,
    SeedSample,
)

__all__ = [
    "BlindSpot",
    "ConstraintViolation",
    "DefectCondition",
    "FailureRecord",
    "GateDecision",
    "GeneratedSample",
    "GenerationPlanItem",
    "IndustrialOntology",
    "QualityScores",
    "Route",
    "SeedSample",
]

__version__ = "0.1.0"
