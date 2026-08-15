"""Typed contracts shared by generation, evaluation, and active augmentation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

BBox = Tuple[int, int, int, int]
NormalizedBBox = Tuple[float, float, float, float]


class Route(str, Enum):
    """Trusted-gate routing result."""

    ACCEPT = "accept"
    REVIEW = "review"
    REJECT = "reject"


@dataclass(frozen=True)
class DefectCondition:
    """Structured product-part-material-process-defect condition.

    ``target_bbox`` uses normalized ``(x1, y1, x2, y2)`` coordinates so that a
    generation plan can move across cameras with different resolutions.
    """

    product_id: str
    part_id: str
    material: str
    process: str
    defect_type: str
    severity: float = 0.5
    target_bbox: Optional[NormalizedBBox] = None
    lighting: str = "unknown"
    camera_id: str = "unknown"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        required = {
            "product_id": self.product_id,
            "part_id": self.part_id,
            "material": self.material,
            "process": self.process,
            "defect_type": self.defect_type,
        }
        missing = [name for name, value in required.items() if not str(value).strip()]
        if missing:
            raise ValueError("empty condition fields: " + ", ".join(missing))
        if not 0.0 <= float(self.severity) <= 1.0:
            raise ValueError("severity must be in [0, 1]")
        if self.target_bbox is not None:
            x1, y1, x2, y2 = self.target_bbox
            if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                raise ValueError("target_bbox must be normalized and non-empty")

    def cell_key(self) -> Tuple[str, ...]:
        """Discrete cell used by coverage and blind-spot accounting."""

        if self.target_bbox is None:
            location = "free"
            size = "free"
        else:
            x1, y1, x2, y2 = self.target_bbox
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            area = (x2 - x1) * (y2 - y1)
            location = "%d-%d" % (min(2, int(cx * 3)), min(2, int(cy * 3)))
            size = "small" if area < 0.03 else "medium" if area < 0.15 else "large"
        severity = "low" if self.severity < 0.34 else "medium" if self.severity < 0.67 else "high"
        return (
            self.product_id,
            self.part_id,
            self.material,
            self.process,
            self.defect_type,
            severity,
            location,
            size,
            self.lighting,
        )


@dataclass
class SeedSample:
    """A legally usable real seed and its synchronized annotation."""

    image: np.ndarray
    condition: DefectCondition
    bbox: BBox
    mask: Optional[np.ndarray] = None
    sample_id: str = ""


@dataclass
class GeneratedSample:
    """Image-label asset produced from a single generation request."""

    image: np.ndarray
    mask: np.ndarray
    bbox: BBox
    condition: DefectCondition
    sample_id: str
    source_ids: Sequence[str] = field(default_factory=tuple)
    base_image: Optional[np.ndarray] = None
    provenance: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QualityScores:
    """Interpretable scores in [0, 1]; unavailable utility remains ``None``."""

    process: float
    geometry: float
    seam: float
    contrast: float
    label: float
    novelty: float
    coverage: float = 0.5
    utility: Optional[float] = None
    total: float = 0.0

    def as_dict(self) -> Dict[str, Optional[float]]:
        return {
            "process": self.process,
            "geometry": self.geometry,
            "seam": self.seam,
            "contrast": self.contrast,
            "label": self.label,
            "novelty": self.novelty,
            "coverage": self.coverage,
            "utility": self.utility,
            "total": self.total,
        }


@dataclass(frozen=True)
class GateDecision:
    sample_id: str
    route: Route
    scores: QualityScores
    reason_codes: Tuple[str, ...] = ()
    nearest_similarity: float = 0.0


@dataclass
class FailureRecord:
    """One production error used by the active-augmentation loop."""

    failure_id: str
    error_type: str
    feature: np.ndarray
    condition: DefectCondition
    confidence: float
    business_weight: float = 1.0
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BlindSpot:
    blind_spot_id: str
    cluster_label: int
    representative: DefectCondition
    failure_count: int
    reference_coverage: int
    mean_error_weight: float
    priority: float
    centroid: Tuple[float, ...]
    member_ids: Tuple[str, ...]


@dataclass(frozen=True)
class GenerationPlanItem:
    blind_spot_id: str
    condition: DefectCondition
    target_count: int
    difficulty: float
    max_synthetic_ratio: float
    priority: float
