"""End-to-end geometric checks on artificial ruled panels, without private photos."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageOps

import crop_grid

# The compute package is registered by crop_grid on import.
# isort: split
from tools import grid_locator, printed_grid, spot_lab
from tools.grid_boxes import square_tiles


def template(empty=False):
    im = Image.new("L", (520, 380), 108)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((6, 7, 509, 365), radius=18, outline=212, width=5)
    for col in range(7):
        d.line((50 + 70 * col, 50, 50 + 70 * col, 330), fill=196, width=2)
    for row in range(5):
        d.line((50, 50 + 70 * row, 470, 50 + 70 * row), fill=196, width=2)
    for x in [22, 478]:
        for y in range(80, 320, 70):
            d.text((x, y), "#", fill=8, stroke_width=3)
    if not empty:
        for i, j in np.ndindex(4, 6):
            x, y = j * 70 + 85, i * 70 + 85
            if (i, j) == (2, 3):
                d.line(
                    (x - 20, y - 20, x + 10, y + 12, x - 6, y + 18), fill=10, width=5
                )
            elif (i, j) != (1, 4):
                d.ellipse((x - 14, y - 14, x + 14, y + 14), fill=222)
    return im


class PrintedGridTests(unittest.TestCase):
    def test_orientations_and_ink(self):
        frame = template()
        for image, shape, blank, ink in (
            (frame, (4, 6), (1, 4), (2, 3)),
            (ImageOps.invert(frame), (4, 6), (1, 4), (2, 3)),
            (frame.rotate(5, expand=True), (4, 6), (1, 4), (2, 3)),
            (frame.transpose(Image.Transpose.ROTATE_90), (6, 4), (1, 1), (2, 2)),
        ):
            with self.subTest(shape=shape):
                result = spot_lab.analyze(image)
                self.assertEqual((result["rows"], result["cols"]), shape)
                self.assertEqual(
                    np.shape(result["grid_nodes"]), (shape[0] + 1, shape[1] + 1, 2)
                )
                spots = np.asarray(result["spots"], object).reshape(shape)
                self.assertTrue(spots[blank]["grid_inferred"])
                self.assertTrue(spots[ink]["grid_review"])
                self.assertEqual(
                    [i for i in np.ndindex(shape) if spots[i]["grid_ink"]], [ink]
                )
                centers = (
                    np.array([[s["x"], s["y"]] for s in spots.flat]).reshape(*shape, 2)
                    * image.size
                )
                boxes = square_tiles(centers, image.size, result["grid_nodes"])
                for center, s, t in zip(
                    centers.reshape(-1, 2), spots.flat, boxes, strict=True
                ):
                    left, top, right, bottom = t["box"]
                    self.assertEqual(right - left, bottom - top)
                    r = round(s["rx"] * image.width)
                    x, y = np.floor(center)
                    self.assertTrue(
                        left <= x - r
                        and x + r < right
                        and top <= y - r
                        and y + r < bottom
                    )

    def test_replay_uses_original_pixels_and_validates_nodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.png"
            image = template()
            image.save(path)
            out = path.parent / "auto"
            data = crop_grid.crop(path, out)
            self.assertEqual(
                [t["key"] for t in data["tiles"] if t["review_ink"]], ["3-4"]
            )
            self.assertTrue(data["tiles"][15]["review"])
            layout = out / "grid.json"
            replay = path.parent / "replay"
            with patch.object(grid_locator, "_session", side_effect=AssertionError):
                other = crop_grid.crop(path, replay, layout=layout)
            self.assertEqual(data["tiles"], other["tiles"])
            for i, t in enumerate(data["tiles"]):
                row, col = divmod(i, 6)
                left, top, right, bottom = t["box"]
                self.assertTrue(50 + col * 70 < left < right < 120 + col * 70)
                self.assertTrue(50 + row * 70 < top < bottom < 120 + row * 70)
                self.assertEqual(
                    (out / t["file"]).read_bytes(), (replay / t["file"]).read_bytes()
                )
                with Image.open(out / t["file"]) as tile:
                    np.testing.assert_array_equal(
                        np.asarray(tile),
                        np.asarray(image.crop(t["box"]).convert("RGB")),
                    )
            for bad in (None, True, -1, 700, "1", 260, float("nan")):
                data["grid_nodes"][0][0][0] = bad
                bad_layout = path.parent / "bad.json"
                bad_layout.write_text(json.dumps(data), encoding="utf8")
                with self.assertRaises(ValueError):
                    crop_grid.crop(path, path.parent / "invalid", layout=bad_layout)
                self.assertFalse((path.parent / "invalid").exists())

    def test_blank_grid_and_single_family_are_not_evidence(self):
        frame = template(empty=True)
        self.assertIsNotNone(printed_grid.find_nodes(frame))
        self.assertIsNone(grid_locator.locate(frame))
        stripes = Image.new("L", frame.size, 100)
        for k in range(8):
            ImageDraw.Draw(stripes).line(
                (20 + 64 * k, 10, 20 + 64 * k, 340), fill=240, width=2
            )
        self.assertIsNone(printed_grid.find_nodes(stripes))

    def test_unconfirmed_correction_keeps_raw_result_with_warning(self):
        frame = template()
        old = {"centers": np.ones((4, 5, 2)), "review": False}
        with patch.object(
            grid_locator, "_locate_view", side_effect=[old, None, None, None, None]
        ):
            result = grid_locator.locate(frame)
        self.assertTrue(result["review"])
        self.assertNotIn("grid_nodes", result)
        self.assertEqual(result["centers"].shape, (4, 5, 2))

    def test_90_degree_tiebreak_restores_order_and_scores(self):
        def view(shape):
            center = (np.indices(shape)[::-1].transpose(1, 2, 0) + 0.5) * 40
            return {
                "centers": center,
                "scores": np.full(shape, 0.6),
                "inferred": np.zeros(shape, bool),
                "review": False,
            }

        rotated = view((6, 4))
        rotated["scores"][5, 1] = 0.9
        rotated["inferred"][1, 3] = True
        with patch.object(
            grid_locator, "_locate_view", side_effect=[view((4, 6)), None, rotated]
        ):
            result = grid_locator._panel_views(Image.new("L", (240, 160)), 40)
        np.testing.assert_allclose(result["centers"], view((4, 6))["centers"])
        self.assertEqual(result["scores"][1, 0], 0.9)
        self.assertTrue(result["inferred"][3, 4])
