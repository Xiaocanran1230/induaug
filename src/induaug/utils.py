"""Numerical utilities with no dependency on project-specific data layouts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Optional, Tuple

import numpy as np
from PIL import Image

from .types import BBox, NormalizedBBox


def ensure_gray_float(image: np.ndarray) -> np.ndarray:
    """Return an HxW float32 image in [0, 1]."""

    array = np.asarray(image)
    if array.ndim == 3:
        if array.shape[2] not in (3, 4):
            raise ValueError("expected HxW, HxWx3, or HxWx4 image")
        array = array[..., :3].astype(np.float32)
        array = 0.299 * array[..., 0] + 0.587 * array[..., 1] + 0.114 * array[..., 2]
    if array.ndim != 2:
        raise ValueError("expected a two-dimensional image")
    array = array.astype(np.float32)
    if not np.isfinite(array).all():
        raise ValueError("image contains NaN or infinity")
    if array.size and float(array.max()) > 1.5:
        array = array / 255.0
    return np.clip(array, 0.0, 1.0)


def mask_bbox(mask: np.ndarray, threshold: float = 0.15) -> Optional[BBox]:
    array = np.asarray(mask, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("mask must be HxW")
    ys, xs = np.where(array > threshold)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def clip_bbox(bbox: BBox, width: int, height: int) -> BBox:
    x1, y1, x2, y2 = bbox
    x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
    y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox is empty after clipping")
    return x1, y1, x2, y2


def bbox_iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return float(intersection / union) if union > 0 else 0.0


def denormalize_bbox(bbox: NormalizedBBox, width: int, height: int) -> BBox:
    x1, y1, x2, y2 = bbox
    return clip_bbox(
        (
            int(round(x1 * width)),
            int(round(y1 * height)),
            int(round(x2 * width)),
            int(round(y2 * height)),
        ),
        width,
        height,
    )


def normalized_bbox(bbox: BBox, width: int, height: int) -> NormalizedBBox:
    x1, y1, x2, y2 = bbox
    return x1 / width, y1 / height, x2 / width, y2 / height


def image_descriptor(image: np.ndarray, side: int = 32) -> np.ndarray:
    array = ensure_gray_float(image)
    pil = Image.fromarray(np.uint8(np.clip(array * 255.0, 0, 255)))
    resized = (
        np.asarray(pil.resize((side, side), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    )
    vector = resized - float(resized.mean())
    return (vector / (float(np.linalg.norm(vector)) + 1e-8)).reshape(-1)


def robust_location_scale(
    values: Iterable[float], minimum_scale: float = 0.15
) -> Tuple[float, float]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        raise ValueError("cannot estimate a profile from zero values")
    median = float(np.median(array))
    mad = float(np.median(np.abs(array - median))) * 1.4826
    return median, max(float(minimum_scale), mad)


def canonical_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
