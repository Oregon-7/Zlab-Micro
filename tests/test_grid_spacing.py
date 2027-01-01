"""Image-only regressions for repeated spacing, false edge rows and empty sites."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageOps

import crop_grid

# isort: split
from tools import grid_locator, grid_spacing, spot_lab
from tools.grid_boxes import square_tiles


def template(rows=5, cols=7, gap=3):
    step = 40
    w, h = (cols + 2) * step, (rows + 2) * step
    image = Image.new("L", (w, h), 60)
    draw = ImageDraw.Draw(image)
    draw.rectangle((4, 4, w - 5, h - 5), outline=220, width=3)
    grid = (np.indices((rows, cols))[::-1].transpose(1, 2, 0) + 1.5) * step
    for i, j in np.ndindex(rows, cols):
        if j == gap or (i, j) == (1, 1):
            continue
        x, y = grid[i, j]
        r = 6 + (3 * i + 2 * j) % 5
        draw.ellipse((x - r, y - r, x + r, y + r), fill=160 + 4 * i)
    return image, grid


def peaks(xy, size, pitch):
    points = xy.reshape(-1, 2)
    n = len(points)
    return (
        points,
        np.full(n, 0.9),
        np.full((n, 2), pitch),
        np.zeros((n, 2)),
        np.zeros((n, 4)),
        np.zeros(2),
        np.asarray(size),
    )


class SpacingTests(unittest.TestCase):
    def test_reflective_row_and_missing_column(self):
        photo, target = template()
        # Simulated raw responses include a false row exactly one pitch above
        # the array. Even a confident network peak alone must not fill a hole.
        raw = peaks(np.concatenate([target[:1] - [0, 40], target]), photo.size, 40)
        verified = peaks(target - [40, 40], [280, 200], 40)
        for image in (photo, ImageOps.invert(photo)):
            with self.subTest(image=image.getpixel((0, 0))):
                self.assertEqual(
                    grid_locator._decode(image, raw)["scores"].shape, (6, 7)
                )
                with patch.object(
                    grid_locator, "_detect", side_effect=[raw, verified]
                ) as detect:
                    result = grid_locator.locate(image)
                self.assertEqual(detect.call_count, 2)
                self.assertEqual(result["grid_method"], "spacing")
                self.assertTrue(result["review"])
                np.testing.assert_allclose(result["centers"], target, atol=1)
                np.testing.assert_allclose(result["pitch_px"], [40, 40], atol=0.2)
                blank = np.zeros((5, 7), bool)
                blank[:, 3] = True
                blank[1, 1] = True
                np.testing.assert_array_equal(result["inferred"], blank)
                self.assertEqual(len(square_tiles(result["centers"], image.size)), 35)

    def test_no_confirmation_preserves_direct_solution(self):
        photo, target = template(rows=4, cols=6)
        raw = peaks(np.concatenate([target[:1] - [0, 40], target]), photo.size, 40)
        direct = grid_locator._decode(photo, raw)
        with patch.object(grid_locator, "_detect", side_effect=[raw, None]):
            result = grid_locator.locate(photo)
        self.assertNotIn("grid_method", result)
        np.testing.assert_array_equal(result["centers"], direct["centers"])

    def test_tiled_retry_places_local_responses_in_global_order(self):
        photo, target = template(rows=7, cols=8)

        # The first verification fails. Subwindows have unequal row counts.
        def partial(h, w):
            cells = np.indices((h, w))[::-1].transpose(1, 2, 0) + 0.5
            return peaks(cells[:1, :1], [w, h], 1)

        responses = iter(
            [None, partial(4, 4), partial(4, 4), partial(3, 4), partial(3, 4)]
        )
        evidence = grid_spacing._verify(
            photo,
            target,
            np.eye(2) * 40,
            np.ones((7, 8), bool),
            lambda _: next(responses),
        )
        self.assertIsNone(evidence)

        def quadrants(h, w, score):
            cells = np.indices((h, w))[::-1].transpose(1, 2, 0) + 0.5
            result = peaks(cells, [w, h], 1)
            result[1][:] = score
            return result

        responses = iter(
            [
                None,
                quadrants(4, 4, 0.6),
                quadrants(4, 4, 0.7),
                quadrants(3, 4, 0.8),
                quadrants(3, 4, 0.9),
            ]
        )
        evidence = grid_spacing._verify(
            photo,
            target,
            np.eye(2) * 40,
            np.ones((7, 8), bool),
            lambda _: next(responses),
        )
        np.testing.assert_allclose(
            evidence[[0, 0, -1, -1], [0, -1, 0, -1]], [0.6, 0.7, 0.8, 0.9]
        )

    def test_tight_crop_does_not_remove_real_outer_peaks(self):
        y, x = np.indices((6, 8))
        entire = np.stack((x, y), axis=2)
        interior = entire[1:-1, 1:-1].reshape(-1, 2)
        displaced = np.array([20.0, 20.0])
        basis = np.eye(2) * 40
        peaks = (entire @ basis + displaced).reshape(-1, 2)
        self.assertIsNone(
            grid_spacing._bounds(
                np.array([320, 240]), None, displaced, basis, interior, peaks
            )
        )

    def test_spacing_requires_two_directions(self):
        for n in (1, 5, 12):
            line = np.column_stack((np.arange(n) * 24, np.full(n, 42)))
            self.assertIsNone(grid_spacing._fit(line, np.ones(n), 24))

    def test_aligned_marks_are_not_disks(self):
        image = Image.new("L", (160, 80), 40)
        draw = ImageDraw.Draw(image)
        draw.ellipse((26, 26, 54, 54), fill=220)
        draw.rectangle((104, 37, 136, 43), fill=220)
        centers = np.array([[40.5, 40.5], [120.5, 40.5]])
        for view in (image, ImageOps.invert(image)):
            result = grid_spacing._round_centers(
                np.asarray(view, dtype=np.float32), centers, 60
            )
            np.testing.assert_array_equal(result, [True, False])

    def test_do_not_add_two_empty_sides_even_if_the_network_predicts_them(self):
        image, target = template(rows=5, cols=7, gap=-1)
        draw = ImageDraw.Draw(image)
        for x, y in target[:, [0, -1]].reshape(-1, 2):
            draw.rectangle((x - 13, y - 13, x + 13, y + 13), fill=60)
        raw = peaks(target, image.size, 40)
        original = {"scores": np.ones((5, 5)), "review": False}
        with (
            patch.object(grid_locator, "_detect", return_value=raw),
            patch.object(grid_locator, "_decode", return_value=original),
        ):
            self.assertIs(grid_locator.locate(image), original)

    def test_low_confidence_perimeter_only_is_rejected(self):
        photo, target = template()
        ImageDraw.Draw(photo).rectangle((15, 15, 345, 265), fill=60)
        with (
            patch.object(
                grid_locator, "_detect", return_value=peaks(target, photo.size, 40)
            ),
            patch.object(
                grid_locator,
                "_decode",
                return_value={"scores": np.ones((5, 7)), "review": True},
            ),
        ):
            self.assertIsNone(grid_locator.locate(photo))

    def test_real_network_with_peripheral_marks_and_replay(self):
        image, target = template()
        draw = ImageDraw.Draw(image)
        for x, y in target[0]:
            draw.text((x - 6, 13), "8X", fill=240, stroke_width=1)
        for x, y in target[:, 0]:
            draw.text((12, y - 6), "K", fill=220, stroke_width=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "photo.png"
            image.save(path)
            auto = Path(tmp) / "auto"
            result = crop_grid.crop(path, auto)
            self.assertEqual((result["rows"], result["cols"]), target.shape[:2])
            self.assertEqual(result["grid_method"], "spacing")
            self.assertEqual(result["pitch_px"], spot_lab.analyze(image)["pitch_px"])
            with patch.object(grid_locator, "_session", side_effect=AssertionError):
                replay = crop_grid.crop(
                    path, Path(tmp) / "replay", layout=auto / "grid.json"
                )
            self.assertEqual(result["tiles"], replay["tiles"])
            self.assertNotIn("grid_method", replay)
            for tile in result["tiles"]:
                with Image.open(auto / tile["file"]) as sample:
                    self.assertEqual(
                        sample.tobytes(),
                        image.crop(tile["box"]).convert("RGB").tobytes(),
                    )
