import unittest

import numpy as np

from propose_complex_masks import (
    box_iou,
    candidate_rank,
    crop_bounds,
    prompted_geometry_method,
    scale_box,
    select_center_component,
    select_prompted_mask,
)


class ProposalGeometryTests(unittest.TestCase):
    def test_identical_boxes_have_unit_iou(self):
        box = np.asarray([1, 2, 11, 12], dtype=float)
        self.assertEqual(box_iou(box, box), 1)

    def test_centered_candidate_ranks_above_displaced_candidate(self):
        expert = np.asarray([10, 10, 30, 30], dtype=float)
        centered = np.asarray([11, 11, 29, 29], dtype=float)
        displaced = np.asarray([25, 25, 45, 45], dtype=float)
        self.assertGreater(
            candidate_rank(centered, expert, 0.8)[0],
            candidate_rank(displaced, expert, 0.8)[0],
        )

    def test_crop_is_clipped_to_image(self):
        box = {"x1": 1, "y1": 2, "x2": 11, "y2": 12}
        self.assertEqual(crop_bounds(box, 20, 20, 1), (0, 0, 20, 20))

    def test_prompted_mask_uses_polygon_bounds(self):
        class Tensor:
            def __init__(self, value):
                self.value = np.asarray(value)

            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self.value

            def __float__(self):
                return float(self.value)

        class Boxes:
            conf = [Tensor(0.9)]

            def __len__(self):
                return 1

        class Masks:
            data = [
                Tensor(np.pad(
                    np.ones((20, 20)),
                    ((10, 10), (10, 10)),
                ))
            ]

        result = type("Result", (), {"masks": Masks(), "boxes": Boxes()})()
        selected = select_prompted_mask(
            result,
            np.asarray([10, 10, 30, 30], dtype=float),
        )
        self.assertGreater(selected["box_iou_with_expert"], 0.9)

    def test_geometry_identifier_preserves_scale(self):
        def key(scale):
            return prompted_geometry_method(scale, True, "external_contour")
        self.assertNotEqual(key(0.751), key(0.754))
        for value in (float("nan"), float("inf"), 0.0):
            with self.assertRaises(ValueError):
                key(value)

    def test_scale_box_shrinks_around_center(self):
        box = np.asarray([10, 20, 30, 60], dtype=float)
        scaled = scale_box(box, 0.75)
        np.testing.assert_allclose(scaled, [12.5, 25.0, 27.5, 55.0])
        with self.assertRaises(ValueError):
            scale_box(box, 0.0)

    def test_select_center_component_ignores_corner_fragment(self):
        mask = np.zeros((50, 50), dtype=np.uint8)
        # Centered stomatal mask
        mask[18:32, 18:32] = 1
        # Stray corner blob near the edge of the clipped box
        mask[8:13, 8:13] = 1
        filtered = select_center_component(
            mask,
            np.asarray([10, 10, 40, 40], dtype=float),
        )
        self.assertEqual(int(filtered[25, 25]), 1)
        self.assertEqual(int(filtered[10, 10]), 0)

    def test_prompted_mask_external_contour_and_center_component(self):
        class Tensor:
            def __init__(self, value):
                self.value = np.asarray(value)

            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self.value

            def __float__(self):
                return float(self.value)

        class Boxes:
            conf = [Tensor(0.85)]

            def __len__(self):
                return 1

        mask = np.zeros((50, 50), dtype=np.uint8)
        mask[18:32, 18:32] = 1
        mask[9:13, 9:13] = 1

        class Masks:
            data = [Tensor(mask)]

        result = type("Result", (), {"masks": Masks(), "boxes": Boxes()})()
        selected = select_prompted_mask(
            result,
            np.asarray([10, 10, 40, 40], dtype=float),
            center_component=True,
            geometry_mode="external_contour",
        )
        polygon = selected["polygon"]
        self.assertGreaterEqual(float(polygon[:, 0].min()), 17.0)
        self.assertGreaterEqual(float(polygon[:, 1].min()), 17.0)
        self.assertEqual(
            prompted_geometry_method(1.0, False, "convex_hull"),
            "convex_hull_clip_margin_10pct_per_side_prompt_scale_1.0",
        )
        self.assertEqual(
            prompted_geometry_method(0.75, True, "external_contour"),
            "external_contour_center_cc_clip_margin_10pct_per_side_prompt_scale_0.75",
        )
        with self.assertRaises(ValueError):
            select_prompted_mask(
                result,
                np.asarray([10, 10, 40, 40], dtype=float),
                geometry_mode="invalid",
            )


if __name__ == "__main__":
    unittest.main()
