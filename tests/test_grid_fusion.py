"""Image-only regression and model-independent geometry checks."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import crop_grid
from grid_fusion import __main__ as cli
from grid_fusion import fusion


def make(shape=(5, 4)):
    v = np.indices(shape)[::-1].transpose(1, 2, 0) * 35.0 + 25
    return {
        "centers": v,
        "scores": np.full(shape, 0.8),
        "inferred": np.zeros(shape, bool),
        "review": False,
    }


class GeometryTests(unittest.TestCase):
    def test_full_extension_only(self):
        v = make()["centers"]
        for axis in (0, 1):
            for idx in (0, -1):
                self.assertTrue(fusion._outer_only(np.delete(v, idx, axis=axis), v))
            self.assertFalse(fusion._outer_only(np.delete(v, 2, axis=axis), v))
            self.assertFalse(fusion._outer_only(v, np.delete(v, 2, axis=axis)))
        self.assertFalse(fusion._outer_only(v, v))

    def test_disallow_interior_resplit(self):
        a, b = make(), make()
        proposal = make((5, 5))
        proposal["centers"][..., 0] *= 0.80
        prediction = fusion.protect(a, b, fusion._tag(proposal, "panel", review=True))
        self.assertEqual(prediction["decision"], "conflict")
        self.assertTrue(prediction["review"])
        np.testing.assert_array_equal(prediction["centers"], a["centers"])

    def test_inferred_not_moved(self):
        a, b = make(), make()
        a["inferred"][:, 1] = True
        b["inferred"][3, :] = True
        b["centers"] += 4
        v = a["centers"].copy()
        result = fusion._blend(Image.new("L", (200, 250)), a, b)
        self.assertEqual(result["decision"], "blend")
        delta = np.linalg.norm(v - result["centers"], axis=-1)
        self.assertTrue((delta[a["inferred"] | b["inferred"]] == 0).all())
        self.assertLessEqual(delta.max(), 1.75 + 1e-6)
        np.testing.assert_array_equal(a["centers"], v)

    def test_missing_line_protected(self):
        a = make()
        a["inferred"][:, 1] = True
        v = np.delete(a["centers"], 1, axis=1)
        result = fusion._replace(Image.new("L", (200, 250)), a, v, None, None, "trim")
        self.assertTrue(result["review"])
        np.testing.assert_array_equal(result["centers"], a["centers"])

    def test_geometry_validation(self):
        a = make()
        v = a["centers"].copy()
        v[0, 1] = v[0, 0]
        result = fusion._replace(Image.new("L", (200, 250)), a, v, None, None, "panel")
        self.assertEqual(result["decision"], "fallback")
        self.assertTrue(result["review"])

    def test_blank_and_tiny(self):
        for size in ((128, 128), (32, 400), (2400, 32)):
            self.assertIsNone(fusion.locate(Image.new("L", size, 55)))

    def test_repeated_vote(self):
        votes = fusion.Votes(
            (
                np.array([[10, 10]]),
                np.array([0.8]),
                np.array([[20, 20]]),
                None,
                None,
                np.zeros(2),
                np.ones(2),
            ),
            (1, 1),
        )
        self.assertEqual(votes.support_count([[5, 10], [15, 10]], 20, 0.63), 1)

    def test_f38_and_replay(self):
        file = ROOT / "点样识别数据与验证/photos/F38.png"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            info = cli.run(file, path, tiles=True)
            self.assertEqual((info["rows"], info["cols"]), (3, 5))
            self.assertTrue(info["review"])
            self.assertTrue(np.asarray(info["inferred"])[:, -1].all())
            self.assertEqual(len(list(path.glob("*.png"))), 15)
            p = cli.read_photo(file)
            _, layout = crop_grid.read_layout(p, file, None, path / "grid.json")
            self.assertEqual(layout["centers_px"], info["centers_px"])
            self.assertEqual(layout["inferred"], info["inferred"])
            with self.assertRaises(ValueError):
                cli.run(file, path)
            self.assertEqual(
                json.loads((path / "grid.json").read_text(encoding="utf8")), info
            )

    def test_f36_not_extended(self):
        file = ROOT / "点样识别数据与验证/photos/F36.png"
        p = cli.read_photo(file)
        result = fusion.locate(p)
        self.assertEqual(result["centers"].shape, (5, 5, 2))


if __name__ == "__main__":
    unittest.main()
