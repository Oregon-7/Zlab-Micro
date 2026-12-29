"""Known-count synthetic dilution plates, including blank and merged inoculation spots."""

import io
import unittest

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from tools import spot_lab


def plate(invert=False, rotate=0):
    rng = np.random.default_rng(72)
    yy, xx = np.mgrid[:310, :520]
    image = Image.fromarray(np.uint8(66 + xx * 0.026 + yy * 0.02 + rng.normal(0, 1, xx.shape)))
    draw = ImageDraw.Draw(image)
    pattern = [(-10, -9), (2, -12), (12, -5), (-13, 3), (-2, 1), (8, 8), (-4, 13)]
    expected = []
    for row in range(4):
        for col in range(6):
            x, y = 60 + 79 * col, 48 + 70 * row
            count = [None, 7, 4, 2, 1, 1 if row == 1 else 0][col]
            if count is None:
                draw.ellipse((x - 20, y - 20, x + 20, y + 20), fill=186)
            else:
                for dx, dy in pattern[:count]:
                    draw.ellipse((x + dx - 2, y + dy - 2, x + dx + 2, y + dy + 2), fill=200)
            expected.append(count)
    if invert:
        image = Image.fromarray(255 - np.asarray(image))
    return image.rotate(
        rotate, resample=Image.Resampling.BILINEAR, expand=True, fillcolor=180 if invert else 69
    ), expected


class SpotLabTest(unittest.TestCase):
    def test_touching_peaked_colonies_are_counted_at_their_centers(self):
        for scale, polarity in [(1, 1), (2, -1), (4, 1)]:
            with self.subTest(scale=scale, polarity=polarity):
                center = 25 * scale
                y, x = np.mgrid[-center : center + 1, -center : center + 1] / scale
                expected = [(a, b) for a in (-4, 0, 4) for b in (-4, 0, 4)]
                signal = sum(
                    110 * np.exp(-((x - a) ** 2 + (y - b) ** 2) / (2 * 1.35**2)) for a, b in expected
                )
                self.assertEqual(ndi.label(signal > 40)[1], 1)
                image = np.uint8(128 + polarity * signal)
                spot = spot_lab.inspect_spot(image, (center, center), 18 * scale, polarity, 4.2)
                self.assertEqual((spot["state"], spot["count"]), ("counted", 9))
                marks = (np.asarray(spot["marks"]) * len(x) - center) / scale
                distances = np.linalg.norm(marks[:, None] - expected, axis=2)
                self.assertLess(distances.min(axis=1).max(), 1.5)
                self.assertEqual(len(np.unique(distances.argmin(axis=1))), 9)

    def test_flat_necks_sheet_and_mixed_growth(self):
        y, x = np.mgrid[-25:26, -25:26]
        pair = ndi.gaussian_filter(
            130.0 * (((x - 3) ** 2 + y * y <= 3.5**2) | ((x + 3) ** 2 + y * y <= 3.5**2)), 0.6
        )
        sheet = 120.0 * ((x + 3) ** 2 + y * y <= 8**2)
        mixed = sheet + 110 * np.exp(-((x - 10) ** 2 + y * y) / 3)
        dome = 125 * np.exp(-(x * x + y * y) / (2 * 4.8**2))
        for signal, state, count in [
            (pair, "counted", 2),
            (sheet, "confluent", None),
            (mixed, "review", None),
            (dome, "counted", 1),
        ]:
            spot = spot_lab.inspect_spot(np.uint8(40 + signal), (25, 25), 18, 1, 4.2)
            self.assertEqual((spot["state"], spot["count"], len(spot["marks"])), (state, count, count or 0))

    def test_separate_colonies_above_old_total_area_limit(self):
        y, x = np.mgrid[-32:33, -32:33]
        centers = [(c * 11, r * 11) for c in (-1, 0, 1) for r in (-1, 0, 1)]
        mask = np.logical_or.reduce([(x - c) ** 2 + (y - r) ** 2 <= 5**2 for c, r in centers])
        self.assertGreater(mask.sum(), 0.40 * np.pi * 24**2)
        spot = spot_lab.inspect_spot(np.uint8(50 + mask * 125), (32, 32), 24, 1, 4.2)
        self.assertEqual((spot["state"], spot["count"]), ("counted", 9))

    def test_unresolved_center_in_a_cluster_requires_review(self):
        y, x = np.mgrid[-25:26, -25:26]
        signal = sum(
            110 * np.exp(-((x - a) ** 2 + (y - b) ** 2) / (2 * 1.8**2))
            for a in (-4, 0, 4)
            for b in (-4, 0, 4)
        )
        spot = spot_lab.inspect_spot(np.uint8(40 + signal), (25, 25), 18, 1, 4.2)
        self.assertEqual((spot["state"], spot["count"], spot["marks"]), ("review", None, []))

    def test_automatic_grid_and_counts(self):
        for invert, rotation in [(False, 0), (True, 0), (False, 7)]:
            with self.subTest(invert=invert, rotation=rotation):
                image, expected = plate(invert, rotation)
                result = spot_lab.analyze(image)
                self.assertEqual((result["rows"], result["cols"]), (4, 6))
                for wanted, spot in zip(expected, result["spots"]):
                    state = "confluent" if wanted is None else "counted" if wanted else "empty"
                    self.assertEqual((spot["state"], spot["count"]), (state, wanted or None))
                    self.assertEqual(len(spot["marks"]), wanted or 0)

    def test_policy_keeps_marks_and_manual_layout(self):
        # The manual route must never replace the supplied centers with a different grid.
        from unittest.mock import patch

        image, _ = plate()
        spec = {"rows": 1, "cols": 2, "anchors": [[139/520, 48/310], [218/520, 48/310], [139/520, 48/310]]}
        with patch.object(spot_lab.spot_policy, "proposals", side_effect=AssertionError):
            result = spot_lab.analyze(image, spec)
        self.assertEqual(result["counting_version"], 3)
        self.assertEqual([s["count"] for s in result["spots"]], [7, 4])
        for spot in result["spots"]:
            self.assertEqual(len(spot["marks"]), spot["count"])
            self.assertTrue(np.all((np.array(spot["marks"]) >= 0) & (np.array(spot["marks"]) < 1)))

    def test_policy_ignores_rules_and_marks_separated_disks(self):
        image = Image.new("L", (360, 180), 94)
        draw = ImageDraw.Draw(image)
        draw.line((0, 125, 359, 129), width=5, fill=157)
        for x, y in [(70, 65), (125, 96)]:
            draw.ellipse((x-7, y-7, x+7, y+7), fill=200)
        spec = {"rows": 1, "cols": 2, "anchors": [[.25, .5], [.75, .5], [.25, .5]]}
        a, b = spot_lab.analyze(image, spec)["spots"]
        self.assertEqual((a["count"], len(a["marks"])), (2, 2))
        self.assertIn(b["state"], ("empty", "review"))
        self.assertEqual((b["count"], b["marks"]), (None, []))

    def test_policy_splits_touching_peaks(self):
        y, x = np.mgrid[-25:26, -25:26]
        signal = sum(110 * np.exp(-((x-a)**2 + (y-b)**2) / (2 * 1.35**2))
                     for a in (-4, 0, 4) for b in (-4, 0, 4))
        args = np.uint8(128 + signal), (25, 25), 18, 1, 4.2
        result = spot_lab.spot_policy.classify(*args, spot_lab.inspect_spot(*args))
        self.assertEqual((result["count"], len(result["marks"])), (9, 9))

    def test_policy_consolidates_rim_peaks_on_flat_disks(self):
        from training.train_spot_policy import generated_cell

        for seed in (10028, 10049, 10085):
            with self.subTest(seed=seed):
                args, expected = generated_cell(seed)
                result = spot_lab.spot_policy.classify(*args, spot_lab.inspect_spot(*args))
                self.assertEqual((result["count"], len(result["marks"])), (expected, expected))

    def test_recover_two_partial_lines_but_ignore_a_rule(self):
        ys, xs = np.mgrid[:5, :5]
        grid = 32.0 + 64.0 * np.dstack([xs, ys])
        signal = np.zeros((384, 320), dtype=float)
        for x, y in grid[3:, :3].reshape(-1, 2).astype(int):
            for offset in (-12, 0, 12):
                signal[y-2:y+3, x+offset-2:x+offset+3] = 100
        signal[350:354] = 110
        actual = spot_lab.spot_policy.complete_grid(grid[:3], 64., signal, 5.)
        np.testing.assert_allclose(actual, grid)

    def test_policy_learns_reward_with_variable_actions(self):
        from training.train_spot_policy import reinforce

        examples = [(np.array([[1.], [0.]]), np.array([1., -1.])),
                    (np.array([[0.], [-1.], [1.]]), np.array([0., -1., 1.]))]
        learned = reinforce(examples, 42, 60)
        self.assertGreater(learned[0], 0.)
        self.assertEqual(learned, reinforce(examples, 42, 60))

    def test_blank_and_manual_grid(self):
        blank = Image.new("L", (400, 200), 90)
        self.assertEqual(spot_lab.analyze(blank)["spots"], [])
        layout = {"rows": 2, "cols": 4, "anchors": [[0.15, 0.25], [0.75, 0.25], [0.15, 0.65]]}
        self.assertTrue(
            all(
                s["state"] == "empty" and s["count"] is None for s in spot_lab.analyze(blank, layout)["spots"]
            )
        )
        with self.assertRaises(ValueError):
            spot_lab.analyze(blank, {**layout, "cols": 999})

    def test_full_plate_rim_and_sparse_edge(self):
        image, _ = plate()
        board = Image.new("L", (750, 730), 23)
        ImageDraw.Draw(board).ellipse((28, 18, 721, 711), fill=74, outline=178, width=4)
        board.paste(image, (110, 210))
        result = spot_lab.analyze(board)
        self.assertEqual((result["rows"], result["cols"]), (4, 6))
        self.assertEqual([s["count"] for s in result["spots"][:6]], [None, 7, 4, 2, 1, None])

    def test_high_bit_depth_and_exif_orientation(self):
        image, _ = plate()
        image16 = Image.fromarray(np.asarray(image, dtype=np.uint16) * 98 + 1000)
        stream = io.BytesIO()
        image16.save(stream, "TIFF")
        result = spot_lab.analyze(spot_lab.read_photo(stream))
        self.assertEqual((result["rows"], result["cols"], result["spots"][1]["count"]), (4, 6, 7))
        encoded = io.BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        image.transpose(Image.Transpose.ROTATE_90).save(encoded, "JPEG", exif=exif)
        oriented = spot_lab.read_photo(encoded)
        self.assertEqual(oriented.size, image.size)
        self.assertEqual(spot_lab.analyze(oriented)["cols"], 6)


if __name__ == "__main__":
    unittest.main()


class ReportTest(unittest.TestCase):
    """The report of a read plate: the figure in the site's style, the workbook and the table of every spot."""

    def spec(self, result):
        cells = [{"state": s["state"], "count": s["count"], "auto_state": s["state"], "auto_count": s["count"], "note": ""} for s in result["spots"]]
        cells[0] = {**cells[0], "state": "review", "count": None, "reviewed": True, "note": "edge"}
        return {"result": result, "cells": cells, "rows": ["WT", "Δabc", "Δabc + p^{abc}", "H_{2}O"],
                "cols": ["1e8 CFU/mL", "1e7 CFU/mL", "1e6 CFU/mL", "1e5 CFU/mL", "1e4 CFU/mL", "1e3 CFU/mL"],
                "col_notes": ["", "", "", "", "", ""], "figure": {"counts": True, "boxes": True, "title": "Spot assay"},
                "settings": {"File": "plate.png"}}

    def test_figure_workbook_csv(self):
        from openpyxl import load_workbook
        from tools import spot_report as SR

        image, _ = plate(False, 0)
        result = spot_lab.analyze(image)
        spec = self.spec(result)
        files, info = SR.plate(image, spec, ["png", "svg_edit"])
        self.assertTrue(files["png"].startswith(b"\x89PNG"))
        self.assertIn(b"<svg", files["svg_edit"][:400])
        self.assertEqual((info["rows"], info["cols"]), (4, 6))
        wb = load_workbook(io.BytesIO(SR.workbook(spec, "en")))
        self.assertEqual(wb.sheetnames, ["Counts", "Spots", "Summary", "Settings"])
        self.assertEqual(wb["Counts"]["A2"].value, "WT")
        self.assertEqual(wb["Counts"]["B2"].value, "To review")           # the reviewed state wins
        self.assertEqual(wb["Spots"].max_row, 25)
        self.assertEqual(wb["Spots"]["J2"].value, "yes")
        s = SR.summary(spec)
        self.assertEqual(len(s), 4)
        csv = SR.csv_text(spec).decode("utf-8-sig").splitlines()
        self.assertEqual(len(csv), 25)

    def test_no_grid(self):
        from tools import spot_report as SR

        with self.assertRaises(ValueError):
            SR.plate(Image.new("L", (100, 100)), {"result": {"rows": 0, "cols": 0, "spots": []}}, ["png"])
