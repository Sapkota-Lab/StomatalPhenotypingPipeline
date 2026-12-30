import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from audit_mask_coverage import audit


class CoverageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "combined_study_manifest.csv").write_text("plant_unit_id\nA\nB\n")
        self.manual = self.root / "complex_mask_annotations"
        self.manual.mkdir()
        pilot = self.root / "validation_artifacts/complex_mask_proposals_v1/json"
        pilot.mkdir(parents=True)
        self.queue = []
        for i, plant in enumerate("AABB"):
            item = dict(object_id=f"{plant}:{i}", image=plant, plant_unit_id=plant,
                        water_status="watered", box={"x1": i})
            self.queue.append(item)
            (pilot / f"{plant}_{i}.json").write_text(json.dumps(item))

    def review(self, item, status="complete", blinded=True):
        record = dict(item, status=status, annotation_blinded_to_proposal=blinded,
                      polygon=[[0, 0], [1, 0], [0, 1]])
        (self.manual / (item["object_id"].replace(":", "_") + ".json")).write_text(
            json.dumps(record))

    def test_only_blinded_queue_completions_count(self):
        self.review(self.queue[0])
        self.review(self.queue[1], "skipped")
        self.review(self.queue[2], blinded=False)
        self.review(dict(self.queue[3], object_id="B:99"))
        with patch("audit_mask_coverage.balanced_queue", return_value=self.queue):
            report = audit(self.root)
        self.assertEqual(report["in_queue"], dict(complete=1, skipped=1,
                                                 unblinded=1, unreviewed=1))
        self.assertEqual(report["plants_with_completed_masks"], 1)

    def test_wrong_plant_is_rejected(self):
        self.review(dict(self.queue[0], plant_unit_id="B"))
        with patch("audit_mask_coverage.balanced_queue", return_value=self.queue):
            with self.assertRaisesRegex(ValueError, "plant_unit_id"):
                audit(self.root)
