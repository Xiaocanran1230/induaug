"""Budgeted generation policy for detected blind spots."""

from __future__ import annotations

import math
from typing import List, Sequence

import numpy as np

from ..types import BlindSpot, GenerationPlanItem


class GenerationPolicySolver:
    def __init__(
        self,
        maximum_synthetic_ratio: float = 0.60,
        minimum_per_selected_spot: int = 1,
        maximum_per_spot: int = 256,
    ):
        if not 0.0 < maximum_synthetic_ratio <= 1.0:
            raise ValueError("maximum_synthetic_ratio must be in (0, 1]")
        self.maximum_synthetic_ratio = maximum_synthetic_ratio
        self.minimum_per_selected_spot = minimum_per_selected_spot
        self.maximum_per_spot = maximum_per_spot

    def solve(
        self, blind_spots: Sequence[BlindSpot], total_budget: int
    ) -> List[GenerationPlanItem]:
        if total_budget < 0:
            raise ValueError("total_budget cannot be negative")
        if not blind_spots or total_budget == 0:
            return []
        ranked = sorted(blind_spots, key=lambda item: item.priority, reverse=True)
        selected_count = min(len(ranked), max(1, total_budget // self.minimum_per_selected_spot))
        selected = ranked[:selected_count]
        counts = np.full(selected_count, self.minimum_per_selected_spot, dtype=int)
        remaining = total_budget - int(counts.sum())
        if remaining < 0:
            counts[:] = 0
            counts[:total_budget] = 1
            remaining = 0
        priorities = np.asarray([max(1e-8, item.priority) for item in selected], dtype=np.float64)
        priorities = priorities / priorities.sum()
        ideal = priorities * remaining
        counts += np.floor(ideal).astype(int)
        left = total_budget - int(counts.sum())
        for index in np.argsort(-(ideal - np.floor(ideal)))[:left]:
            counts[index] += 1

        plan: List[GenerationPlanItem] = []
        for blind_spot, count in zip(selected, counts):
            count = int(min(self.maximum_per_spot, count))
            if count <= 0:
                continue
            rarity = 1.0 / math.sqrt(1.0 + blind_spot.reference_coverage)
            difficulty = float(
                np.clip(0.45 * rarity + 0.35 * blind_spot.mean_error_weight + 0.20, 0.0, 1.0)
            )
            ratio = min(self.maximum_synthetic_ratio, 0.15 + 0.45 * difficulty)
            plan.append(
                GenerationPlanItem(
                    blind_spot_id=blind_spot.blind_spot_id,
                    condition=blind_spot.representative,
                    target_count=count,
                    difficulty=difficulty,
                    max_synthetic_ratio=float(ratio),
                    priority=blind_spot.priority,
                )
            )
        return plan
