"""Regressions for per-point crop geometry, replay and legacy compatibility."""

import json
import sys
import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import crop_grid


class GridExportTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.path = self.folder / "image.png"
        self.size = (150, 100)
        image = np.arange(150 * 100, dtype=np.uint8).reshape(100, 150)
        Image.fromarray(image).save(self.path)
        self.xy = np.array(
            [[[3, 15], [47, 24], [125, 30]], [[20, 65], [65, 70], [132, 95]]],
            dtype=np.float32,
        )

    def test_distinct_spacing_and_square_edges(self):
        from tools.grid_boxes import local_spacing, square_tiles

        expected = np.hypot(44, 9)
        spacing = local_spacing(self.xy)
        self.assertAlmostEqual(spacing[0, 0], expected)
        self.assertGreater(spacing[0, 2], expected)
        tiles = square_tiles(self.xy, self.size)
        for (x, y), entry in zip(self.xy.reshape(-1, 2), tiles, strict=True):
            lft, top, right, bottom = entry["box"]
            self.assertTrue(0 <= lft <= x < right <= self.size[0])
            self.assertTrue(0 <= top <= y < bottom <= self.size[1])
            self.assertEqual(right - lft, bottom - top)
        for first, second in combinations(tiles, 2):
            a, b, c, d = first["box"]
            e, f, g, h = second["box"]
            self.assertTrue(c <= e or g <= a or d <= f or h <= b)

    def test_auto_and_replay(self):
        result = {
            "centers": self.xy,
            "scores": np.array([[1, 0.15, 1], [1, 1, 1]], dtype=np.float32),
            "inferred": np.array([[False, False, False], [False, True, False]]),
            "review": True,
            "model": "test-detector",
        }
        detector = Mock()
        detector.locate.return_value = result
        auto = self.folder / "auto"
        with patch.dict(sys.modules, {"tools.grid_locator": detector}):
            info = crop_grid.crop(self.path, auto)
            detector.locate.assert_called_once()
        self.assertEqual(info["centers_px"], self.xy.tolist())
        self.assertTrue(info["review"])
        self.assertTrue(info["tiles"][0]["review_edge"])
        self.assertTrue(info["tiles"][1]["low_score"])
        self.assertTrue(info["tiles"][4]["inferred"])
        self.assertTrue(all(t["square"] for t in info["tiles"]))
        self.assertTrue(all(info["tiles"][i]["review"] for i in [0, 1, 4]))
        self.assertEqual(info["review_tiles"], sum(t["review"] for t in info["tiles"]))

        replay = self.folder / "replay"
        manual = self.folder / "manual.json"
        # Derived metadata, including paths supplied by an importer, must be ignored.
        forged = json.loads((auto / "grid.json").read_text(encoding="utf8"))
        forged["tiles"][0].update(file="../bad.png", box=[1, 2, 3, 4])
        manual.write_text(json.dumps(forged), encoding="utf8")
        again = crop_grid.crop(self.path, replay, layout=manual)
        self.assertEqual(info["tiles"], again["tiles"])
        self.assertFalse((self.folder / "bad.png").exists())
        for entry in info["tiles"]:
            self.assertEqual(
                (auto / entry["file"]).read_bytes(),
                (replay / entry["file"]).read_bytes(),
            )
        with self.assertRaises(ValueError):
            crop_grid.crop(self.path, replay, layout=manual)

    def test_no_silent_legacy_fallback(self):
        detector = Mock()
        detector.locate.return_value = None
        with (
            patch.dict(sys.modules, {"tools.grid_locator": detector}),
            self.assertRaisesRegex(ValueError, "--layout"),
        ):
            crop_grid.crop(self.path, self.folder / "missing")
        self.assertFalse((self.folder / "missing").exists())

    def test_reject_malformed_point_layouts(self):
        layout = self.folder / "layout.json"
        original = {
            "rows": 2,
            "cols": 3,
            "centers_px": self.xy.tolist(),
            "size": list(self.size),
        }
        for bad in [
            {"size": [100, 150]},
            {"cols": 2},
            {"rows": 32, "cols": 32},
            {"anchors": []},
            {"inferred": [[0] * 3] * 2},
            {"scores": [[float("nan")] * 3] * 2},
            {"review": 1},
            {"centers_px": [[[22, 22]] * 3] * 2},
            {"centers_px": [[[3, 15], [2, 50], [100, 32]], self.xy[1].tolist()]},
            *[
                {"centers_px": [[[x, 15], [47, 24], [125, 30]], self.xy[1].tolist()]}
                for x in [True, "3", float("inf"), -1, 150]
            ],
        ]:
            with self.subTest(bad=bad):
                layout.write_text(json.dumps({**original, **bad}), encoding="utf8")
                with self.assertRaises(ValueError):
                    crop_grid.crop(self.path, self.folder / "bad", layout=layout)
                self.assertFalse((self.folder / "bad").exists())

    def test_explicit_legacy(self):
        old = {
            "rows": 2,
            "cols": 2,
            "model": "spot-bandit-v1",
            "spots": [{"x": x, "y": y} for y in (0.25, 0.75) for x in (0.25, 0.75)],
        }
        with patch.object(
            crop_grid.spot_lab, "analyze_legacy", return_value=old, create=True
        ) as legacy:
            data = crop_grid.crop(self.path, self.folder / "old", legacy=True)
            legacy.assert_called_once()
        self.assertEqual(data["source"], "spot-bandit-v1")
        self.assertEqual(data["anchors"], [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75]])

    def test_archived_boxes_match_three_anchors(self):
        path = crop_grid.DATA / "photos" / "H36.png"
        reference = crop_grid.crop(path, self.folder / "record", record="H36")
        layout = crop_grid.HERE / "examples" / "H36-layout.json"
        manual = crop_grid.crop(path, self.folder / "layout", layout=layout)
        self.assertEqual(reference["tiles"], manual["tiles"])
        self.assertEqual(len(reference["tiles"]), 24)
        self.assertEqual(reference["tiles"][0]["box"], [3, 2, 187, 186])


if __name__ == "__main__":
    unittest.main()
