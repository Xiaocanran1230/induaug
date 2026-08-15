"""Minimal end-to-end pipeline using only synthetic toy inputs."""

from pathlib import Path

import numpy as np

from induaug.active import ActiveAugmentationLoop
from induaug.cli import _toy_samples
from induaug.config import build_active_components, build_gate_policy, build_ontology, load_config
from induaug.evaluation import TrustedQualityGate
from induaug.generation import ResidualFewShotGenerator
from induaug.types import FailureRecord


def main() -> None:
    config = load_config(Path("configs/default.yaml"))
    seeds, normals = _toy_samples()
    generator = ResidualFewShotGenerator().fit(seeds, normals)
    gate = TrustedQualityGate(build_ontology(config), build_gate_policy(config)).fit(seeds)
    detector, solver, _ = build_active_components(config)
    detector.fit_reference(seed.condition for seed in seeds)
    failures = [
        FailureRecord(
            failure_id="fn-%d" % index,
            error_type="false_negative",
            feature=np.asarray([0.1 * index, index % 2, 0.2], dtype=np.float32),
            condition=seeds[0].condition,
            confidence=0.2,
        )
        for index in range(6)
    ]
    result = ActiveAugmentationLoop(detector, solver, generator, gate).run_round(
        failures, generation_budget=8, rng=np.random.default_rng(3407)
    )
    print("blind spots:", len(result.blind_spots))
    print("generated:", len(result.samples))
    print("accepted:", len(result.accepted))
    print("review:", len(result.review))


if __name__ == "__main__":
    main()
