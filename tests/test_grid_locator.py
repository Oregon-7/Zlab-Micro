"""GridNet CPU smoke checks and deterministic geometric regressions."""

import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Zlab-New-Modules" / "compute"))
from tools import grid_locator as locator
from tools import spot_lab
from tools.grid_boxes import square_tiles


class LocalizationTest(unittest.TestCase):
    def test_weights_and_cpu_smoke(self):
        meta = json.loads((ROOT / "grid_training/run.json").read_text(encoding="utf8"))
        self.assertEqual(
            hashlib.sha256(locator.WEIGHTS.read_bytes()).hexdigest(), meta["sha256"]
        )
        photo = spot_lab.read_photo(ROOT / "点样识别数据与验证/photos/H36.png")
        with patch.object(
            spot_lab.spot_policy, "proposals", side_effect=AssertionError
        ):
            grid = locator.locate(photo)
            self.assertEqual(grid["centers"].shape, (6, 4, 2))
            self.assertEqual(len(square_tiles(grid["centers"], photo.size)), 24)
            result = spot_lab.analyze(photo)
        self.assertEqual(result["model"], locator.MODEL)
        self.assertEqual((result["rows"], result["cols"]), (6, 4))
        normalized = [[s["x"], s["y"]] for s in result["spots"]]
        np.testing.assert_allclose(
            np.array(normalized) * photo.size,
            grid["centers"].reshape(-1, 2),
            atol=0.002,
        )
        self.assertTrue(all("grid_review" in s for s in result["spots"]))

    def test_missing_column_under_perspective(self):
        row, col = np.indices((6, 7))
        xy = np.stack([26 + 26 * col + 4 * row, 23 + 31 * row + col], axis=-1) / (
            1 + 0.024 * row[..., None]
        )
        dy, dx = np.gradient(xy, axis=(0, 1))
        step = np.stack([dx[..., 0], dy[..., 1]], axis=-1)
        skew = np.stack([dx[..., 1], dy[..., 0]], axis=-1) / step
        edges = np.stack([col == 0, col == 6, row == 0, row == 5], axis=-1)
        observed = col != 3
        det = (
            xy[observed],
            np.full(observed.sum(), 0.9),
            step[observed],
            skew[observed],
            edges[observed],
            np.zeros(2),
            np.array([224, 224]),
        )
        image = Image.fromarray(
            np.random.default_rng(9).integers(0, 255, (224, 224), dtype=np.uint8)
        )
        with patch.object(locator, "_detect", return_value=det):
            grid = locator.locate(image)
        np.testing.assert_allclose(grid["centers"], xy, atol=0.1)
        self.assertTrue(grid["review"])
        np.testing.assert_array_equal(grid["inferred"], ~observed)
        self.assertTrue(np.all(grid["scores"][:, 3] == 0))

    def test_one_empty_position_keeps_its_address_including_corners(self):
        # This is a postprocessing regression on a training example, not a benchmark.
        photo = spot_lab.read_photo(ROOT / "点样识别数据与验证/photos/H36.png")
        source = np.array(photo.convert("L"))
        h, w = source.shape
        for i, j in np.ndindex(6, 4):
            with self.subTest(row=i + 1, col=j + 1):
                pixels = source.copy()
                x1, x2 = round(j * w / 4), round((j + 1) * w / 4)
                y1, y2 = round(i * h / 6), round((i + 1) * h / 6)
                site = pixels[y1:y2, x1:x2]
                site[:] = int(np.median(site))
                empty = Image.fromarray(pixels)
                pred = locator.locate(empty)
                self.assertEqual(pred["centers"].shape, (6, 4, 2))
                self.assertTrue(pred["inferred"][i, j])
                entry = square_tiles(pred["centers"], photo.size)[i * 4 + j]
                self.assertEqual(entry["key"], f"{i + 1}-{j + 1}")
                lft, top, right, bottom = entry["box"]
                self.assertTrue(
                    lft < (x1 + x2) / 2 < right and top < (y1 + y2) / 2 < bottom
                )
                if (i, j) == (2, 3):
                    result = spot_lab.analyze(empty)
                    self.assertEqual(len(result["spots"]), 24)
                    blank = result["spots"][11]
                    self.assertTrue(blank["grid_inferred"])
                    self.assertEqual(
                        (blank["state"], blank["count"], blank["marks"]),
                        ("empty", None, []),
                    )

    def test_no_layout_on_blank_noise_or_bare_rim(self):
        blank = Image.new("L", (400, 400), 40)
        rim = blank.copy()
        ImageDraw.Draw(rim).ellipse((15, 15, 375, 375), fill=90, outline=230, width=5)
        noise = Image.fromarray(
            np.random.default_rng(3).integers(50, 230, (400, 400), dtype=np.uint8)
        )
        for img in (blank, noise, rim):
            with self.subTest():
                self.assertIsNone(locator.locate(img))

    def test_manual_overrides_model(self):
        image = Image.new("L", (300, 200), 90)
        with patch.object(locator, "_session", side_effect=AssertionError):
            x = spot_lab.analyze(
                image,
                {"rows": 2, "cols": 3, "anchors": [[0.2, 0.3], [0.8, 0.3], [0.2, 0.7]]},
            )
        self.assertEqual(len(x["spots"]), 6)
        self.assertAlmostEqual(x["spots"][4]["x"], 0.5)


if __name__ == "__main__":
    unittest.main()
