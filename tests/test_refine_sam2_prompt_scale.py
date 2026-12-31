import unittest

import numpy as np

from refine_sam2_prompt_scale import (
    collapse_guardrail_pick,
    geometry_mask,
    score_prediction,
    make_plant_folds,
    summarize_metrics,
    tightness_step_pick,
)


class RefineSam2PromptScaleTests(unittest.TestCase):
    def test_polygon_endpoint_and_missing_masks(self):
        manual = [[102,202], [106,202], [106,206], [102,206]]
        ref = np.zeros((10,10), np.uint8)
        ref[2:7,2:7] = 1
        raw = np.zeros_like(ref)
        raw[2:8,2:8] = 1
        def score():
            return score_prediction(raw, np.array([1,1,8,8]), "external_contour",
                                    manual, ref, 100, 200)
        row = score()
        self.assertEqual(row["manual_area"], 16)
        self.assertEqual(row["pred_area"], 25)
        self.assertEqual(row["abs_pct_err"], 56.25)
        self.assertAlmostEqual(row["raster_abs_pct_err"], 44)
        self.assertAlmostEqual(row["iou"], 25 / 36)
        raw[:] = 0
        self.assertTrue(score()["missing_prediction"])
        self.assertEqual(score()["abs_pct_err"], 100)

    def test_make_plant_folds_are_disjoint_and_complete(self):
        plants = [f"P{i:02d}" for i in range(12)]
        folds = make_plant_folds(plants, n_folds=5)
        self.assertEqual(len(folds), 5)
        seen = set()
        for fold in folds:
            self.assertTrue(seen.isdisjoint(fold))
            seen.update(fold)
        self.assertEqual(seen, set(plants))

    def test_collapse_guardrail_falls_back_only_below_threshold(self):
        by_scale = {
            0.75: {"fill_ratio": 0.15, "scale": 0.75},
            0.85: {"fill_ratio": 0.42, "scale": 0.85},
        }
        self.assertEqual(
            collapse_guardrail_pick(by_scale, 0.75, 0.20, 0.85)["scale"],
            0.85,
        )
        self.assertEqual(
            collapse_guardrail_pick(by_scale, 0.75, 0.10, 0.85)["scale"],
            0.75,
        )

    def test_tightness_step_uses_fill_100(self):
        by_scale = {
            1.0: {"fill_ratio": 0.52, "scale": 1.0},
            0.74: {"fill_ratio": 0.35, "scale": 0.74},
            0.78: {"fill_ratio": 0.44, "scale": 0.78},
        }
        self.assertEqual(
            tightness_step_pick(by_scale, 0.55, 0.78, 0.74)["scale"],
            0.78,
        )
        self.assertEqual(
            tightness_step_pick(by_scale, 0.50, 0.78, 0.74)["scale"],
            0.74,
        )

    def test_geometry_mask_rejects_corner_fragment(self):
        mask = np.zeros((50, 50), dtype=np.uint8)
        mask[18:32, 18:32] = 1
        mask[9:13, 9:13] = 1
        out = geometry_mask(mask, np.asarray([10, 10, 40, 40], dtype=float), "external_contour")
        self.assertEqual(int(out[25, 25]), 1)
        self.assertEqual(int(out[10, 10]), 0)

    def test_summarize_metrics_computes_treatment_gap(self):
        rows = [
            {
                "iou": 0.8,
                "dice": 0.9,
                "precision": 0.9,
                "recall": 0.9,
                "rel_area_err": 0.05,
                "abs_pct_err": 5.0,
                "water_status": "watered",
            },
            {
                "iou": 0.8,
                "dice": 0.9,
                "precision": 0.9,
                "recall": 0.9,
                "rel_area_err": -0.01,
                "abs_pct_err": 1.0,
                "water_status": "drought_stressed",
            },
        ]
        summary = summarize_metrics(rows)
        self.assertAlmostEqual(summary["watered_bias_pct"], 5.0)
        self.assertAlmostEqual(summary["drought_bias_pct"], -1.0)
        self.assertAlmostEqual(summary["treatment_bias_gap_pp"], 6.0)


if __name__ == "__main__":
    unittest.main()
