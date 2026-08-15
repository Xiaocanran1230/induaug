import unittest

import numpy as np

from induaug.ontology import IndustrialOntology
from induaug.types import DefectCondition, GeneratedSample


class TypesOntologyTest(unittest.TestCase):
    def setUp(self):
        self.ontology = IndustrialOntology.from_dict(
            {
                "version": "test",
                "defects": {
                    "scratch": {
                        "allowed_materials": ["steel"],
                        "allowed_processes": ["stamping"],
                        "allowed_parts": ["panel"],
                        "allowed_locations": [[0.1, 0.1, 0.9, 0.9]],
                        "area_fraction_range": [0.001, 0.20],
                    }
                },
            }
        )

    def condition(self, **updates):
        values = dict(
            product_id="p1",
            part_id="panel",
            material="steel",
            process="stamping",
            defect_type="scratch",
            severity=0.5,
            target_bbox=(0.2, 0.2, 0.5, 0.3),
        )
        values.update(updates)
        return DefectCondition(**values)

    def test_condition_cell_is_stable(self):
        condition = self.condition()
        condition.validate()
        self.assertEqual(condition.cell_key(), condition.cell_key())
        self.assertIn("scratch", condition.cell_key())

    def test_hard_rule_violation(self):
        violations = self.ontology.validate_condition(self.condition(material="plastic"))
        self.assertIn("MATERIAL_FORBIDDEN", {item.code for item in violations})

    def test_sample_location_and_area(self):
        image = np.zeros((100, 100), dtype=np.float32)
        mask = np.zeros_like(image)
        mask[20:30, 20:50] = 1
        sample = GeneratedSample(image, mask, (20, 20, 50, 30), self.condition(), "s1")
        self.assertEqual(self.ontology.validate_sample(sample), [])


if __name__ == "__main__":
    unittest.main()
