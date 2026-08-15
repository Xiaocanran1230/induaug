"""Detect model blind spots from production failures and training coverage."""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

from ..types import BlindSpot, DefectCondition, FailureRecord


class BlindSpotDetector:
    """Density clusters + structured coverage rarity.

    Image-model embeddings discover visual failure modes; condition cells make
    the result actionable in product/material/process/defect coordinates.
    """

    def __init__(
        self,
        error_weights: Mapping[str, float] = None,
        dbscan_eps: float = 1.3,
        dbscan_min_samples: int = 2,
    ):
        self.error_weights = dict(
            error_weights
            or {
                "false_negative": 1.0,
                "false_positive": 0.65,
                "low_confidence": 0.50,
                "out_of_distribution": 0.85,
            }
        )
        self.dbscan_eps = dbscan_eps
        self.dbscan_min_samples = dbscan_min_samples
        self.reference_coverage: Counter = Counter()

    def fit_reference(self, training_conditions: Iterable[DefectCondition]) -> "BlindSpotDetector":
        self.reference_coverage = Counter(condition.cell_key() for condition in training_conditions)
        return self

    def _record_weight(self, record: FailureRecord) -> float:
        base = float(self.error_weights.get(record.error_type, 0.5))
        uncertainty = 1.0 + 0.35 * (
            1.0 - abs(2.0 * float(np.clip(record.confidence, 0.0, 1.0)) - 1.0)
        )
        return base * uncertainty * max(0.0, float(record.business_weight))

    def detect(self, failures: Sequence[FailureRecord]) -> List[BlindSpot]:
        if not failures:
            return []
        dimensions = {np.asarray(item.feature).reshape(-1).shape[0] for item in failures}
        if len(dimensions) != 1:
            raise ValueError("all failure features must have the same dimension")
        matrix = np.stack(
            [np.asarray(item.feature, dtype=np.float64).reshape(-1) for item in failures]
        )
        if not np.isfinite(matrix).all():
            raise ValueError("failure features contain NaN or infinity")
        standardized = (
            StandardScaler().fit_transform(matrix) if len(failures) > 1 else np.zeros_like(matrix)
        )
        if len(failures) >= self.dbscan_min_samples:
            labels = DBSCAN(eps=self.dbscan_eps, min_samples=self.dbscan_min_samples).fit_predict(
                standardized
            )
        else:
            labels = np.full(len(failures), -1, dtype=int)

        groups: Dict[Tuple[object, ...], List[int]] = {}
        for index, label in enumerate(labels):
            if label >= 0:
                key = ("cluster", int(label))
            else:
                # DBSCAN noise is still actionable: merge it only when the
                # structured industrial condition cell is identical.
                key = ("noise",) + failures[index].condition.cell_key()
            groups.setdefault(key, []).append(index)

        blind_spots: List[BlindSpot] = []
        for ordinal, (_key, indices) in enumerate(groups.items()):
            centroid = standardized[indices].mean(axis=0)
            distances = np.linalg.norm(standardized[indices] - centroid, axis=1)
            representative_index = indices[int(np.argmin(distances))]
            representative = failures[representative_index].condition
            coverage = int(self.reference_coverage.get(representative.cell_key(), 0))
            weights = [self._record_weight(failures[index]) for index in indices]
            mean_error_weight = float(np.mean(weights))
            rarity = 1.0 / math.sqrt(1.0 + coverage)
            recurrence = math.log1p(len(indices))
            priority = mean_error_weight * recurrence * (1.0 + rarity)
            cluster_label = int(labels[indices[0]]) if labels[indices[0]] >= 0 else -(ordinal + 1)
            blind_spots.append(
                BlindSpot(
                    blind_spot_id="BS-%03d" % (ordinal + 1),
                    cluster_label=cluster_label,
                    representative=representative,
                    failure_count=len(indices),
                    reference_coverage=coverage,
                    mean_error_weight=mean_error_weight,
                    priority=float(priority),
                    centroid=tuple(float(x) for x in centroid),
                    member_ids=tuple(failures[index].failure_id for index in indices),
                )
            )
        return sorted(blind_spots, key=lambda item: item.priority, reverse=True)
