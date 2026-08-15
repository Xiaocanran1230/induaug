"""Industrial process constraints used as hard, auditable generation rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import yaml

from .types import DefectCondition, GeneratedSample, NormalizedBBox
from .utils import normalized_bbox


@dataclass(frozen=True)
class ConstraintViolation:
    code: str
    message: str


@dataclass(frozen=True)
class DefectRule:
    """Allow-list rule for one defect type.

    Empty allow lists mean "not constrained".  Locations are normalized boxes;
    the generated defect center must fall into at least one allowed location.
    """

    defect_type: str
    allowed_materials: Tuple[str, ...] = ()
    allowed_processes: Tuple[str, ...] = ()
    allowed_parts: Tuple[str, ...] = ()
    allowed_locations: Tuple[NormalizedBBox, ...] = ()
    area_fraction_range: Tuple[float, float] = (0.0001, 0.75)
    severity_range: Tuple[float, float] = (0.0, 1.0)
    forbidden_metadata: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, defect_type: str, value: Mapping[str, object]) -> "DefectRule":
        locations = tuple(
            tuple(float(x) for x in item) for item in value.get("allowed_locations", [])
        )
        for location in locations:
            if len(location) != 4:
                raise ValueError("allowed_locations entries must have four values")
        forbidden = {
            str(key): tuple(str(x) for x in values)
            for key, values in dict(value.get("forbidden_metadata", {})).items()
        }
        return cls(
            defect_type=defect_type,
            allowed_materials=tuple(str(x) for x in value.get("allowed_materials", [])),
            allowed_processes=tuple(str(x) for x in value.get("allowed_processes", [])),
            allowed_parts=tuple(str(x) for x in value.get("allowed_parts", [])),
            allowed_locations=locations,
            area_fraction_range=tuple(
                float(x) for x in value.get("area_fraction_range", (0.0001, 0.75))
            ),
            severity_range=tuple(float(x) for x in value.get("severity_range", (0.0, 1.0))),
            forbidden_metadata=forbidden,
        )


class IndustrialOntology:
    """Versioned constraint registry.

    The ontology intentionally executes deterministic rules only.  A VLM or
    expert review can add a soft score later, but cannot silently override a
    hard process violation.
    """

    def __init__(self, rules: Iterable[DefectRule] = (), version: str = "unversioned"):
        self.rules: Dict[str, DefectRule] = {rule.defect_type: rule for rule in rules}
        self.version = version

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "IndustrialOntology":
        rules = [
            DefectRule.from_mapping(str(name), value)
            for name, value in dict(data.get("defects", {})).items()
        ]
        return cls(rules=rules, version=str(data.get("version", "unversioned")))

    @classmethod
    def from_yaml(cls, path: Path) -> "IndustrialOntology":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError("ontology YAML must contain a mapping")
        return cls.from_dict(data)

    def validate_condition(self, condition: DefectCondition) -> List[ConstraintViolation]:
        condition.validate()
        rule = self.rules.get(condition.defect_type)
        if rule is None:
            return [ConstraintViolation("RULE_MISSING", "no frozen rule for defect type")]
        violations: List[ConstraintViolation] = []
        if rule.allowed_materials and condition.material not in rule.allowed_materials:
            violations.append(ConstraintViolation("MATERIAL_FORBIDDEN", condition.material))
        if rule.allowed_processes and condition.process not in rule.allowed_processes:
            violations.append(ConstraintViolation("PROCESS_FORBIDDEN", condition.process))
        if rule.allowed_parts and condition.part_id not in rule.allowed_parts:
            violations.append(ConstraintViolation("PART_FORBIDDEN", condition.part_id))
        lo, hi = rule.severity_range
        if not lo <= condition.severity <= hi:
            violations.append(ConstraintViolation("SEVERITY_OUT_OF_RANGE", str(condition.severity)))
        for key, forbidden_values in rule.forbidden_metadata.items():
            if str(condition.metadata.get(key, "")) in forbidden_values:
                violations.append(
                    ConstraintViolation(
                        "METADATA_FORBIDDEN", "%s=%s" % (key, condition.metadata[key])
                    )
                )
        return violations

    def validate_sample(self, sample: GeneratedSample) -> List[ConstraintViolation]:
        violations = self.validate_condition(sample.condition)
        rule = self.rules.get(sample.condition.defect_type)
        if rule is None:
            return violations
        height, width = sample.image.shape[:2]
        x1, y1, x2, y2 = sample.bbox
        area_fraction = max(0, x2 - x1) * max(0, y2 - y1) / float(width * height)
        lo, hi = rule.area_fraction_range
        if not lo <= area_fraction <= hi:
            violations.append(ConstraintViolation("AREA_OUT_OF_RANGE", "%.6f" % area_fraction))
        if rule.allowed_locations:
            bx1, by1, bx2, by2 = normalized_bbox(sample.bbox, width, height)
            cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
            allowed = any(
                ax1 <= cx <= ax2 and ay1 <= cy <= ay2
                for ax1, ay1, ax2, ay2 in rule.allowed_locations
            )
            if not allowed:
                violations.append(ConstraintViolation("LOCATION_FORBIDDEN", "%.3f,%.3f" % (cx, cy)))
        return violations

    def require_known_defects(self, defect_types: Sequence[str]) -> None:
        missing = sorted(set(defect_types) - set(self.rules))
        if missing:
            raise ValueError("ontology is missing rules for: " + ", ".join(missing))
