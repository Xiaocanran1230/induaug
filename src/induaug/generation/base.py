"""Generator contract used by the active loop and service layer."""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from ..types import DefectCondition, GeneratedSample, SeedSample


class FewShotGenerator(Protocol):
    def fit(
        self, seeds: Sequence[SeedSample], normal_images: Sequence[np.ndarray] = ()
    ) -> "FewShotGenerator":
        """Fit only on authorized training seeds, never on the gold set."""

    def generate(
        self,
        condition: DefectCondition,
        count: int,
        rng: np.random.Generator,
    ) -> Sequence[GeneratedSample]:
        """Generate synchronized image, mask, bbox, condition, and provenance."""
