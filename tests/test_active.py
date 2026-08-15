import unittest

import numpy as np

from induaug.active import BlindSpotDetector, GenerationPolicySolver, NegativeTransferFuse
from induaug.types import DefectCondition, FailureRecord


class ActiveLoopTest(unittest.TestCase):
    def condition(self, severity=0.5):
        return DefectCondition("p", "panel", "steel", "stamping", "scratch", severity=severity)

    def test_detector_and_budgeted_policy(self):
        detector = BlindSpotDetector(dbscan_eps=0.8, dbscan_min_samples=2)
        detector.fit_reference([self.condition()] * 3)
        failures = []
        for index in range(7):
            center = 0.0 if index < 4 else 5.0
            failures.append(
                FailureRecord(
                    failure_id="f%d" % index,
                    error_type="false_negative",
                    feature=np.asarray([center + 0.02 * index, center], dtype=np.float32),
                    condition=self.condition(),
                    confidence=0.2,
                )
            )
        spots = detector.detect(failures)
        self.assertGreaterEqual(len(spots), 2)
        plan = GenerationPolicySolver().solve(spots, total_budget=17)
        self.assertEqual(sum(item.target_count for item in plan), 17)
        self.assertTrue(all(0 < item.max_synthetic_ratio <= 0.60 for item in plan))

    def test_negative_transfer_requires_two_global_drops(self):
        fuse = NegativeTransferFuse(drop_threshold_points=1.0, consecutive_rounds=2)
        first = fuse.update(90.0, 88.5)
        second = fuse.update(90.0, 88.0)
        self.assertFalse(first.triggered)
        self.assertTrue(second.triggered)
        self.assertTrue(second.rollback_to_real_only)

    def test_critical_class_drop_triggers_immediately(self):
        decision = NegativeTransferFuse().update(90.0, 91.0, {"safety-critical": -1.5})
        self.assertTrue(decision.triggered)


if __name__ == "__main__":
    unittest.main()
