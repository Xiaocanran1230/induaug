"""Orchestration of failure diagnosis, directed generation, and trusted gating."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from ..evaluation.trusted_gate import TrustedQualityGate
from ..generation.base import FewShotGenerator
from ..types import (
    BlindSpot,
    FailureRecord,
    GateDecision,
    GeneratedSample,
    GenerationPlanItem,
    Route,
)
from .blind_spots import BlindSpotDetector
from .policy import GenerationPolicySolver


@dataclass
class AugmentationRound:
    blind_spots: Sequence[BlindSpot]
    plan: Sequence[GenerationPlanItem]
    samples: Sequence[GeneratedSample]
    decisions: Sequence[GateDecision]

    @property
    def accepted(self) -> Sequence[GeneratedSample]:
        accepted_ids = {item.sample_id for item in self.decisions if item.route == Route.ACCEPT}
        return tuple(item for item in self.samples if item.sample_id in accepted_ids)

    @property
    def review(self) -> Sequence[GeneratedSample]:
        review_ids = {item.sample_id for item in self.decisions if item.route == Route.REVIEW}
        return tuple(item for item in self.samples if item.sample_id in review_ids)


class ActiveAugmentationLoop:
    def __init__(
        self,
        detector: BlindSpotDetector,
        solver: GenerationPolicySolver,
        generator: FewShotGenerator,
        gate: TrustedQualityGate,
    ):
        self.detector = detector
        self.solver = solver
        self.generator = generator
        self.gate = gate

    def run_round(
        self,
        failures: Sequence[FailureRecord],
        generation_budget: int,
        rng: np.random.Generator,
    ) -> AugmentationRound:
        blind_spots = self.detector.detect(failures)
        plan = self.solver.solve(blind_spots, generation_budget)
        samples: List[GeneratedSample] = []
        coverage = {}
        for item in plan:
            generated = list(self.generator.generate(item.condition, item.target_count, rng))
            for sample in generated:
                sample.sample_id = "%s-%s" % (item.blind_spot_id, sample.sample_id)
                sample.provenance["blind_spot_id"] = item.blind_spot_id
                sample.provenance["plan_difficulty"] = item.difficulty
                sample.provenance["max_synthetic_ratio"] = item.max_synthetic_ratio
                coverage[sample.sample_id] = min(
                    1.0,
                    1.0
                    / (
                        1.0
                        + next(
                            spot.reference_coverage
                            for spot in blind_spots
                            if spot.blind_spot_id == item.blind_spot_id
                        )
                    ),
                )
            samples.extend(generated)
        decisions = self.gate.evaluate_batch(samples, coverage_scores=coverage)
        return AugmentationRound(
            blind_spots=blind_spots, plan=plan, samples=samples, decisions=decisions
        )
