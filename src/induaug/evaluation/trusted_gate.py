"""Auditable multi-stage trusted quality gate.

Hard industrial constraints are evaluated before soft scores.  The gate never
accesses test labels; run-level downstream utility can be attached explicitly
as a separately governed score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

from ..ontology import IndustrialOntology
from ..types import GateDecision, GeneratedSample, QualityScores, Route, SeedSample
from ..utils import bbox_iou, ensure_gray_float, image_descriptor, mask_bbox, robust_location_scale


@dataclass(frozen=True)
class GatePolicy:
    accept_threshold: float = 0.72
    review_threshold: float = 0.55
    minimum_mask_pixels: int = 12
    minimum_label_iou: float = 0.80
    near_duplicate_similarity: float = 0.985
    hard_process_rules: bool = True
    weights: Mapping[str, float] = None

    def __post_init__(self) -> None:
        if self.weights is None:
            object.__setattr__(
                self,
                "weights",
                {
                    "process": 0.18,
                    "geometry": 0.16,
                    "seam": 0.16,
                    "contrast": 0.12,
                    "label": 0.16,
                    "novelty": 0.10,
                    "coverage": 0.07,
                    "utility": 0.05,
                },
            )
        if not 0.0 <= self.review_threshold <= self.accept_threshold <= 1.0:
            raise ValueError("gate thresholds must satisfy 0 <= review <= accept <= 1")
        if any(float(weight) < 0.0 for weight in self.weights.values()):
            raise ValueError("gate weights cannot be negative")


@dataclass
class _ReferenceProfile:
    log_area_center: float
    log_area_scale: float
    log_aspect_center: float
    log_aspect_scale: float
    contrast_center: float
    contrast_scale: float
    descriptors: np.ndarray


def _effect_contrast(image: np.ndarray, mask: np.ndarray, bbox: Tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = bbox
    height, width = image.shape
    margin = max(3, int(round(0.06 * max(x2 - x1, y2 - y1))))
    rx1, ry1, rx2, ry2 = (
        max(0, x1 - margin),
        max(0, y1 - margin),
        min(width, x2 + margin),
        min(height, y2 + margin),
    )
    hard = mask > 0.15
    ring = np.zeros_like(hard)
    ring[ry1:ry2, rx1:rx2] = True
    ring &= ~binary_dilation(hard, iterations=1)
    if hard.sum() < 4 or ring.sum() < 4:
        return 0.0
    global_scale = float(np.std(image)) + 0.02
    return abs(float(image[hard].mean()) - float(image[ring].mean())) / global_scale


class TrustedQualityGate:
    """Seven-component quality gate with deterministic reason codes."""

    def __init__(
        self,
        ontology: IndustrialOntology,
        policy: Optional[GatePolicy] = None,
    ):
        self.ontology = ontology
        self.policy = policy or GatePolicy()
        self.profiles: Dict[str, _ReferenceProfile] = {}

    def fit(self, seeds: Sequence[SeedSample]) -> "TrustedQualityGate":
        if not seeds:
            raise ValueError("trusted gate requires real training seeds")
        grouped: Dict[str, List[SeedSample]] = {}
        for seed in seeds:
            grouped.setdefault(seed.condition.defect_type, []).append(seed)
        self.ontology.require_known_defects(grouped)
        profiles: Dict[str, _ReferenceProfile] = {}
        for defect_type, items in grouped.items():
            log_areas, log_aspects, contrasts, descriptors = [], [], [], []
            for seed in items:
                image = ensure_gray_float(seed.image)
                height, width = image.shape
                x1, y1, x2, y2 = seed.bbox
                log_areas.append(math.log(max(1e-7, (x2 - x1) * (y2 - y1) / float(width * height))))
                log_aspects.append(math.log(max(1e-5, (x2 - x1) / float(max(1, y2 - y1)))))
                if seed.mask is None:
                    mask = np.zeros_like(image)
                    mask[y1:y2, x1:x2] = 1.0
                else:
                    mask = np.asarray(seed.mask, dtype=np.float32)
                    if mask.max() > 1.5:
                        mask = mask / 255.0
                contrasts.append(math.log(_effect_contrast(image, mask, seed.bbox) + 0.08))
                descriptors.append(image_descriptor(image))
            area_center, area_scale = robust_location_scale(log_areas, 0.50)
            aspect_center, aspect_scale = robust_location_scale(log_aspects, 0.40)
            contrast_center, contrast_scale = robust_location_scale(contrasts, 0.30)
            profiles[defect_type] = _ReferenceProfile(
                log_area_center=area_center,
                log_area_scale=area_scale,
                log_aspect_center=aspect_center,
                log_aspect_scale=aspect_scale,
                contrast_center=contrast_center,
                contrast_scale=contrast_scale,
                descriptors=np.stack(descriptors),
            )
        self.profiles = profiles
        return self

    def _geometry_score(self, sample: GeneratedSample, profile: _ReferenceProfile) -> float:
        height, width = sample.image.shape[:2]
        x1, y1, x2, y2 = sample.bbox
        log_area = math.log(max(1e-7, (x2 - x1) * (y2 - y1) / float(width * height)))
        log_aspect = math.log(max(1e-5, (x2 - x1) / float(max(1, y2 - y1))))
        z2 = ((log_area - profile.log_area_center) / profile.log_area_scale) ** 2
        z2 += ((log_aspect - profile.log_aspect_center) / profile.log_aspect_scale) ** 2
        return float(math.exp(-0.25 * z2))

    @staticmethod
    def _seam_score(sample: GeneratedSample) -> float:
        image = ensure_gray_float(sample.image)
        mask = np.asarray(sample.mask, dtype=np.float32)
        if mask.max() > 1.5:
            mask = mask / 255.0
        hard = mask > 0.15
        boundary = binary_dilation(hard, iterations=2) ^ binary_erosion(hard, iterations=2)
        if boundary.sum() < 4:
            return 0.0
        if sample.base_image is not None:
            delta = np.abs(image - ensure_gray_float(sample.base_image))
            seam_energy = float(delta[boundary].mean())
        else:
            gy, gx = np.gradient(image)
            seam_energy = float(np.sqrt(gx * gx + gy * gy)[boundary].mean())
        scale = float(np.std(image)) + 0.03
        return float(math.exp(-3.0 * seam_energy / scale))

    @staticmethod
    def _novelty_score(
        image: np.ndarray, profile: _ReferenceProfile, duplicate_threshold: float
    ) -> Tuple[float, float]:
        descriptor = image_descriptor(image)
        similarity = float(np.max(profile.descriptors @ descriptor))
        diversity = np.clip(
            (duplicate_threshold - similarity) / max(1e-6, duplicate_threshold - 0.78), 0.0, 1.0
        )
        plausibility = np.clip((similarity - 0.20) / 0.45, 0.0, 1.0)
        return float(min(diversity, plausibility)), similarity

    @staticmethod
    def _bounded(value: float) -> float:
        return float(np.clip(float(value), 0.0, 1.0))

    def evaluate(
        self,
        sample: GeneratedSample,
        coverage_score: float = 0.5,
        utility_score: Optional[float] = None,
    ) -> GateDecision:
        if sample.condition.defect_type not in self.profiles:
            raise KeyError("gate was not fitted for defect type %r" % sample.condition.defect_type)
        profile = self.profiles[sample.condition.defect_type]
        image = ensure_gray_float(sample.image)
        mask = np.asarray(sample.mask, dtype=np.float32)
        if mask.shape != image.shape:
            raise ValueError("image and mask shapes differ for %s" % sample.sample_id)
        if mask.max() > 1.5:
            mask = mask / 255.0

        reason_codes: List[str] = []
        process_violations = self.ontology.validate_sample(sample)
        reason_codes.extend(item.code for item in process_violations)
        process_score = 1.0 if not process_violations else 0.0
        actual_bbox = mask_bbox(mask, threshold=0.15)
        if actual_bbox is None or int((mask > 0.15).sum()) < self.policy.minimum_mask_pixels:
            label_score = 0.0
            reason_codes.append("MASK_EMPTY")
        else:
            label_score = bbox_iou(actual_bbox, sample.bbox)
            if label_score < self.policy.minimum_label_iou:
                reason_codes.append("LABEL_BBOX_MISMATCH")

        geometry = self._geometry_score(sample, profile)
        seam = self._seam_score(sample)
        contrast_value = math.log(_effect_contrast(image, mask, sample.bbox) + 0.08)
        contrast = float(
            math.exp(
                -0.5 * ((contrast_value - profile.contrast_center) / profile.contrast_scale) ** 2
            )
        )
        novelty, nearest_similarity = self._novelty_score(
            image, profile, self.policy.near_duplicate_similarity
        )
        if nearest_similarity >= self.policy.near_duplicate_similarity:
            reason_codes.append("NEAR_DUPLICATE_SEED")

        components: Dict[str, Optional[float]] = {
            "process": process_score,
            "geometry": geometry,
            "seam": seam,
            "contrast": contrast,
            "label": label_score,
            "novelty": novelty,
            "coverage": self._bounded(coverage_score),
            "utility": None if utility_score is None else self._bounded(utility_score),
        }
        denominator = sum(
            float(self.policy.weights.get(name, 0.0))
            for name, value in components.items()
            if value is not None
        )
        total = sum(
            float(self.policy.weights.get(name, 0.0)) * float(value)
            for name, value in components.items()
            if value is not None
        ) / max(denominator, 1e-8)

        hard_failure = bool(process_violations and self.policy.hard_process_rules)
        hard_failure = hard_failure or label_score < self.policy.minimum_label_iou
        if hard_failure:
            route = Route.REJECT
        elif (
            total >= self.policy.accept_threshold
            and nearest_similarity < self.policy.near_duplicate_similarity
        ):
            route = Route.ACCEPT
        elif total >= self.policy.review_threshold:
            route = Route.REVIEW
        else:
            route = Route.REJECT
        if not reason_codes and route == Route.ACCEPT:
            reason_codes.append("ACCEPTED")
        elif not reason_codes:
            weakest = min(
                (name for name in components if components[name] is not None),
                key=lambda x: float(components[x]),
            )
            reason_codes.append("LOW_%s" % weakest.upper())

        scores = QualityScores(
            process=process_score,
            geometry=geometry,
            seam=seam,
            contrast=contrast,
            label=label_score,
            novelty=novelty,
            coverage=self._bounded(coverage_score),
            utility=None if utility_score is None else self._bounded(utility_score),
            total=float(total),
        )
        return GateDecision(
            sample_id=sample.sample_id,
            route=route,
            scores=scores,
            reason_codes=tuple(dict.fromkeys(reason_codes)),
            nearest_similarity=nearest_similarity,
        )

    def evaluate_batch(
        self,
        samples: Sequence[GeneratedSample],
        coverage_scores: Optional[Mapping[str, float]] = None,
        utility_scores: Optional[Mapping[str, float]] = None,
        deduplicate_accepted: bool = True,
    ) -> List[GateDecision]:
        coverage_scores = coverage_scores or {}
        utility_scores = utility_scores or {}
        decisions = [
            self.evaluate(
                sample,
                coverage_score=coverage_scores.get(sample.sample_id, 0.5),
                utility_score=utility_scores.get(sample.sample_id),
            )
            for sample in samples
        ]
        if not deduplicate_accepted:
            return decisions
        index = {sample.sample_id: sample for sample in samples}
        accepted = sorted(
            (decision for decision in decisions if decision.route == Route.ACCEPT),
            key=lambda item: item.scores.total,
            reverse=True,
        )
        kept_descriptors: List[np.ndarray] = []
        downgraded = set()
        for decision in accepted:
            descriptor = image_descriptor(index[decision.sample_id].image)
            if (
                kept_descriptors
                and max(float(item @ descriptor) for item in kept_descriptors)
                >= self.policy.near_duplicate_similarity
            ):
                downgraded.add(decision.sample_id)
            else:
                kept_descriptors.append(descriptor)
        output = []
        for decision in decisions:
            if decision.sample_id in downgraded:
                output.append(
                    GateDecision(
                        sample_id=decision.sample_id,
                        route=Route.REJECT,
                        scores=decision.scores,
                        reason_codes=decision.reason_codes + ("NEAR_DUPLICATE_BATCH",),
                        nearest_similarity=decision.nearest_similarity,
                    )
                )
            else:
                output.append(decision)
        return output
