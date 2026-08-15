"""CPU-runnable few-shot industrial residual generator.

This is a transparent, CPU-runnable baseline. It transfers the
high-frequency defect residual rather than the complete source crop, controls
geometry from robust 1--5-shot statistics, and always emits a synchronized
soft mask and box.  It is intentionally not presented as a diffusion model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter

from ..types import DefectCondition, GeneratedSample, SeedSample
from ..utils import (
    denormalize_bbox,
    ensure_gray_float,
    image_descriptor,
    mask_bbox,
    robust_location_scale,
)


@dataclass
class _ClassProfile:
    seeds: List[SeedSample]
    log_area_center: float
    log_area_scale: float
    log_aspect_center: float
    log_aspect_scale: float
    descriptors: np.ndarray


class ResidualFewShotGenerator:
    """Constraint-aware residual synthesis for a transparent baseline."""

    def __init__(
        self,
        saliency_percentile: Tuple[float, float] = (50.0, 70.0),
        blur_sigma: Tuple[float, float] = (2.0, 5.0),
        angle_range: Tuple[float, float] = (-22.0, 22.0),
    ):
        self.saliency_percentile = saliency_percentile
        self.blur_sigma = blur_sigma
        self.angle_range = angle_range
        self.profiles: Dict[str, _ClassProfile] = {}
        self.normal_images: List[np.ndarray] = []

    def fit(
        self,
        seeds: Sequence[SeedSample],
        normal_images: Sequence[np.ndarray] = (),
    ) -> "ResidualFewShotGenerator":
        if not seeds:
            raise ValueError("at least one few-shot seed is required")
        grouped: Dict[str, List[SeedSample]] = {}
        for seed in seeds:
            seed.condition.validate()
            image = ensure_gray_float(seed.image)
            height, width = image.shape
            x1, y1, x2, y2 = seed.bbox
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError("seed bbox is outside image: %s" % (seed.sample_id or "unnamed"))
            grouped.setdefault(seed.condition.defect_type, []).append(seed)
        self.normal_images = [ensure_gray_float(image) for image in normal_images]
        self.profiles = {}
        for defect_type, class_seeds in grouped.items():
            log_areas, log_aspects, descriptors = [], [], []
            for seed in class_seeds:
                image = ensure_gray_float(seed.image)
                height, width = image.shape
                x1, y1, x2, y2 = seed.bbox
                area = (x2 - x1) * (y2 - y1) / float(width * height)
                aspect = (x2 - x1) / float(max(1, y2 - y1))
                log_areas.append(math.log(max(area, 1e-6)))
                log_aspects.append(math.log(max(aspect, 1e-4)))
                descriptors.append(image_descriptor(image))
            area_center, area_scale = robust_location_scale(log_areas, 0.50)
            aspect_center, aspect_scale = robust_location_scale(log_aspects, 0.40)
            self.profiles[defect_type] = _ClassProfile(
                seeds=list(class_seeds),
                log_area_center=area_center,
                log_area_scale=area_scale,
                log_aspect_center=aspect_center,
                log_aspect_scale=aspect_scale,
                descriptors=np.stack(descriptors),
            )
        return self

    @staticmethod
    def _resize_float(array: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
        image = Image.fromarray(np.asarray(array, dtype=np.float32))
        return np.asarray(image.resize(size, Image.Resampling.BICUBIC), dtype=np.float32)

    @staticmethod
    def _rotate_float(array: np.ndarray, angle: float) -> np.ndarray:
        image = Image.fromarray(np.asarray(array, dtype=np.float32))
        return np.asarray(
            image.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC, fillcolor=0.0),
            dtype=np.float32,
        )

    def _target_geometry(
        self,
        condition: DefectCondition,
        profile: _ClassProfile,
        width: int,
        height: int,
        rng: np.random.Generator,
    ) -> Tuple[int, int, int, int]:
        if condition.target_bbox is not None:
            return denormalize_bbox(condition.target_bbox, width, height)
        log_area = rng.normal(profile.log_area_center, 0.55 * profile.log_area_scale)
        log_aspect = rng.normal(profile.log_aspect_center, 0.55 * profile.log_aspect_scale)
        area_fraction = float(np.clip(math.exp(log_area), 0.0003, 0.45))
        aspect = float(np.clip(math.exp(log_aspect), 0.08, 12.0))
        target_w = int(round(math.sqrt(area_fraction * width * height * aspect)))
        target_h = int(round(math.sqrt(area_fraction * width * height / aspect)))
        target_w, target_h = max(4, min(width - 1, target_w)), max(4, min(height - 1, target_h))
        x1 = int(rng.integers(0, max(1, width - target_w + 1)))
        y1 = int(rng.integers(0, max(1, height - target_h + 1)))
        return x1, y1, x1 + target_w, y1 + target_h

    def _background(
        self, seed_image: np.ndarray, rng: np.random.Generator
    ) -> Tuple[np.ndarray, str]:
        compatible = [item for item in self.normal_images if item.shape == seed_image.shape]
        if compatible:
            index = int(rng.integers(0, len(compatible)))
            base = compatible[index].copy()
            source = "normal:%d" % index
        else:
            # Explicit fallback for public few-shot datasets without normal-only
            # images.  The strong low-pass filter suppresses the seed defect but
            # is not equivalent to a production normal-image bank.
            base = gaussian_filter(seed_image, sigma=7.0)
            source = "pseudo-normal:low-pass"
        gain = float(rng.uniform(0.94, 1.06))
        contrast = float(rng.uniform(0.90, 1.10))
        median = float(np.median(base))
        base = (base - median) * contrast + median
        base = np.clip(base * gain + rng.normal(0.0, 0.006, size=base.shape), 0.0, 1.0)
        return base.astype(np.float32), source

    def generate(
        self,
        condition: DefectCondition,
        count: int,
        rng: np.random.Generator,
    ) -> Sequence[GeneratedSample]:
        condition.validate()
        if count < 1:
            raise ValueError("count must be positive")
        if condition.defect_type not in self.profiles:
            raise KeyError("no fitted seeds for defect type %r" % condition.defect_type)
        profile = self.profiles[condition.defect_type]
        outputs: List[GeneratedSample] = []
        for index in range(count):
            seed = profile.seeds[int(rng.integers(0, len(profile.seeds)))]
            source = ensure_gray_float(seed.image)
            height, width = source.shape
            x1, y1, x2, y2 = seed.bbox
            sigma = float(rng.uniform(*self.blur_sigma))
            residual = source - gaussian_filter(source, sigma=sigma)
            crop = residual[y1:y2, x1:x2]
            magnitude = np.abs(crop)
            threshold = float(np.percentile(magnitude, rng.uniform(*self.saliency_percentile)))
            scale = float(np.std(magnitude)) + 1e-6
            alpha = np.clip((magnitude - threshold) / scale, 0.0, 1.0)
            alpha = gaussian_filter(maximum_filter(alpha, size=3), sigma=1.0)

            tx1, ty1, tx2, ty2 = self._target_geometry(condition, profile, width, height, rng)
            target_w, target_h = tx2 - tx1, ty2 - ty1
            crop = self._resize_float(crop, (target_w, target_h))
            alpha = np.clip(self._resize_float(alpha, (target_w, target_h)), 0.0, 1.0)
            angle = float(condition.metadata.get("angle_degrees", rng.uniform(*self.angle_range)))
            crop = self._rotate_float(crop, angle)
            alpha = np.clip(self._rotate_float(alpha, angle), 0.0, 1.0)

            base, base_source = self._background(source, rng)
            patch_h, patch_w = crop.shape
            center_x, center_y = (tx1 + tx2) // 2, (ty1 + ty2) // 2
            px = int(np.clip(center_x - patch_w // 2, 0, max(0, width - patch_w)))
            py = int(np.clip(center_y - patch_h // 2, 0, max(0, height - patch_h)))
            patch_w, patch_h = min(patch_w, width), min(patch_h, height)
            crop, alpha = crop[:patch_h, :patch_w], alpha[:patch_h, :patch_w]
            severity_gain = 0.55 + 1.25 * condition.severity
            image = base.copy()
            region = image[py : py + patch_h, px : px + patch_w]
            image[py : py + patch_h, px : px + patch_w] = np.clip(
                region + severity_gain * crop * alpha, 0.0, 1.0
            )
            mask = np.zeros_like(image, dtype=np.float32)
            mask[py : py + patch_h, px : px + patch_w] = alpha
            actual_bbox = mask_bbox(mask, threshold=0.12)
            if actual_bbox is None:
                actual_bbox = (px, py, px + patch_w, py + patch_h)
            sample_id = "%s-%06d" % (condition.defect_type, index)
            outputs.append(
                GeneratedSample(
                    image=image.astype(np.float32),
                    mask=mask,
                    bbox=actual_bbox,
                    condition=condition,
                    sample_id=sample_id,
                    source_ids=(seed.sample_id,),
                    base_image=base,
                    provenance={
                        "generator": "ResidualFewShotGenerator",
                        "generator_version": "0.1.0",
                        "source_seed": seed.sample_id,
                        "base_source": base_source,
                        "blur_sigma": sigma,
                        "angle_degrees": angle,
                        "severity_gain": severity_gain,
                    },
                )
            )
        return outputs
