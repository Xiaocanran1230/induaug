import unittest

import numpy as np

from induaug.cli import _toy_samples
from induaug.evaluation import GatePolicy, TrustedQualityGate
from induaug.generation import ResidualFewShotGenerator
from induaug.ontology import IndustrialOntology
from induaug.types import DefectCondition, GeneratedSample, Route
from induaug.utils import bbox_iou, mask_bbox


class GenerationGateTest(unittest.TestCase):
    def setUp(self):
        self.seeds, self.normals = _toy_samples(123)
        self.ontology = IndustrialOntology.from_dict(
            {
                "version": "test",
                "defects": {
                    "scratch": {
                        "allowed_materials": ["steel"],
                        "allowed_processes": ["stamping"],
                        "allowed_parts": ["outer_panel"],
                        "allowed_locations": [[0.05, 0.05, 0.95, 0.95]],
                        "area_fraction_range": [0.0001, 0.30],
                    }
                },
            }
        )

    def test_generation_emits_synchronized_assets(self):
        generator = ResidualFewShotGenerator().fit(self.seeds, self.normals)
        samples = generator.generate(self.seeds[0].condition, 4, np.random.default_rng(5))
        self.assertEqual(len(samples), 4)
        for sample in samples:
            self.assertEqual(sample.image.shape, sample.mask.shape)
            self.assertGreater(int((sample.mask > 0.12).sum()), 10)
            self.assertGreater(bbox_iou(sample.bbox, mask_bbox(sample.mask)), 0.95)
            self.assertEqual(sample.provenance["generator"], "ResidualFewShotGenerator")

    def test_process_violation_is_one_vote_reject(self):
        generator = ResidualFewShotGenerator().fit(self.seeds, self.normals)
        sample = generator.generate(self.seeds[0].condition, 1, np.random.default_rng(7))[0]
        invalid = DefectCondition(
            product_id=sample.condition.product_id,
            part_id=sample.condition.part_id,
            material="plastic",
            process=sample.condition.process,
            defect_type=sample.condition.defect_type,
            severity=sample.condition.severity,
            target_bbox=sample.condition.target_bbox,
        )
        sample.condition = invalid
        gate = TrustedQualityGate(self.ontology, GatePolicy(review_threshold=0.0)).fit(self.seeds)
        decision = gate.evaluate(sample)
        self.assertEqual(decision.route, Route.REJECT)
        self.assertIn("MATERIAL_FORBIDDEN", decision.reason_codes)

    def test_batch_deduplication_never_increases_accepts(self):
        generator = ResidualFewShotGenerator().fit(self.seeds, self.normals)
        samples = list(generator.generate(self.seeds[0].condition, 3, np.random.default_rng(9)))
        clone = GeneratedSample(
            image=samples[0].image.copy(),
            mask=samples[0].mask.copy(),
            bbox=samples[0].bbox,
            condition=samples[0].condition,
            sample_id="clone",
            base_image=samples[0].base_image,
        )
        samples.append(clone)
        policy = GatePolicy(
            accept_threshold=0.0, review_threshold=0.0, near_duplicate_similarity=0.995
        )
        gate = TrustedQualityGate(self.ontology, policy).fit(self.seeds)
        without = gate.evaluate_batch(samples, deduplicate_accepted=False)
        with_dedup = gate.evaluate_batch(samples, deduplicate_accepted=True)
        self.assertLessEqual(
            sum(item.route == Route.ACCEPT for item in with_dedup),
            sum(item.route == Route.ACCEPT for item in without),
        )


if __name__ == "__main__":
    unittest.main()
