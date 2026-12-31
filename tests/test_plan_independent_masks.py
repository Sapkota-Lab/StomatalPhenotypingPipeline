import unittest

from plan_independent_masks import capacity, plan


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.plants = {str(i): "watered" if i < 16 else "drought_stressed"
                       for i in range(32)}
        self.manifest = [dict(plant_unit_id=p, water_status=t)
                         for p, t in self.plants.items()]

    def test_total_cannot_compensate_for_plant_shortfall(self):
        counts = dict.fromkeys(self.plants, 6)
        counts["0"] = 1
        report = capacity(self.plants, counts)
        self.assertFalse(report["feasible_if_all_usable"])
        self.assertEqual(report["minimum_additional_usable_objects"], 2)

    def test_plant_and_treatment_deficits_not_double_counted(self):
        counts = {str(i): 3 if i < 16 else 6 for i in range(32)}
        counts["0"] = 1
        self.assertEqual(capacity(self.plants, counts)["minimum_additional_usable_objects"], 14)
        self.assertTrue(capacity(self.plants, dict.fromkeys(self.plants, 4))["feasible_if_all_usable"])

    def test_excludes_skips_and_development_outside_queue(self):
        boxes = [dict(self.manifest[0], object_id=str(i), image="a", box={"x": i})
                 for i in range(5)]
        reviews = [dict(boxes[i], status="skipped" if i == 1 else "complete")
                   for i in (0, 1, 4)]
        result = plan(self.manifest, boxes, boxes[:3], reviews)
        self.assertEqual(result["original_random_frame"]["available"], 1)
        self.assertEqual(result["all_boxes_in_existing_images"]["available"], 2)
        self.assertEqual(result["reviews_for_128_in_expectation"], 256)
        reviews[0]["box"] = {"x": -1}
        with self.assertRaisesRegex(ValueError, "identity"):
            plan(self.manifest, boxes, boxes[:3], reviews)
