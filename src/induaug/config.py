"""Small, explicit YAML configuration loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping

import yaml

from .active.blind_spots import BlindSpotDetector
from .active.policy import GenerationPolicySolver
from .active.safety import NegativeTransferFuse
from .evaluation.trusted_gate import GatePolicy
from .ontology import IndustrialOntology


def load_config(path: Path) -> Dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("configuration root must be a mapping")
    return data


def build_ontology(config: Mapping[str, Any]) -> IndustrialOntology:
    return IndustrialOntology.from_dict(dict(config.get("ontology", {})))


def build_gate_policy(config: Mapping[str, Any]) -> GatePolicy:
    value = dict(config.get("gate", {}))
    return GatePolicy(
        accept_threshold=float(value.get("accept_threshold", 0.72)),
        review_threshold=float(value.get("review_threshold", 0.55)),
        minimum_mask_pixels=int(value.get("minimum_mask_pixels", 12)),
        minimum_label_iou=float(value.get("minimum_label_iou", 0.80)),
        near_duplicate_similarity=float(value.get("near_duplicate_similarity", 0.985)),
        weights=dict(value.get("weights", {})) or None,
    )


def build_active_components(config: Mapping[str, Any]):
    value = dict(config.get("active_loop", {}))
    detector = BlindSpotDetector(
        error_weights=dict(value.get("error_weights", {})) or None,
        dbscan_eps=float(value.get("dbscan_eps", 1.3)),
        dbscan_min_samples=int(value.get("dbscan_min_samples", 2)),
    )
    solver = GenerationPolicySolver(
        maximum_synthetic_ratio=float(value.get("maximum_synthetic_ratio", 0.60))
    )
    fuse = NegativeTransferFuse(
        drop_threshold_points=float(value.get("fuse_drop_points", 1.0)),
        consecutive_rounds=int(value.get("fuse_consecutive_rounds", 2)),
    )
    return detector, solver, fuse
