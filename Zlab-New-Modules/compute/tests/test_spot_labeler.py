"""Exercise the local annotation store without using real photographs."""

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image
from training.spot_labeler.server import Desk, png


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.desk = Desk(self.root)
        self.addCleanup(self.desk.db.close)
        self.image = png(Image.new("RGB", (100, 100)))
        self.pid = self.desk.add(
            self.image,
            "sample",
            {"rows": 2, "cols": 2, "anchors": [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75]]},
        )
        self.sample = {"tile": self.pid + "/1-1", "state": "draft", "marks": [[12, 16, 5]], "rev": 0}

    def test_reopen_conflict_and_drafts(self):
        proposal = dict(self.sample, state="done", hint=["检查", "Check"])
        self.assertEqual(self.desk.import_drafts([proposal]), 1)
        self.assertEqual(self.desk.import_drafts([proposal]), 0)
        self.assertIsNone(self.desk.save(self.sample))
        with zipfile.ZipFile(io.BytesIO(self.desk.export())) as z:
            self.assertEqual(json.loads(z.read("circles.json")), [])
        reopened = Desk(self.root)
        self.addCleanup(reopened.db.close)
        note = reopened.index()["saved"][proposal["tile"]]
        self.assertEqual(
            note, {"state": "draft", "marks": proposal["marks"], "rev": 1, "hint": proposal["hint"]}
        )
        self.assertEqual(reopened.save(dict(self.sample, rev=1, state="done")), 2)
        self.assertEqual(reopened.import_drafts([proposal]), 0)

    def test_export_keeps_only_reviewed_tiles(self):
        for k, state in zip(("1-1", "1-2", "2-1", "2-2"), ("done", "empty", "skip", "draft")):
            self.desk.save(
                dict(
                    self.sample,
                    tile=self.pid + "/" + k,
                    state=state,
                    marks=[] if state == "empty" else self.sample["marks"],
                )
            )
        with zipfile.ZipFile(io.BytesIO(self.desk.export())) as z:
            positive, empty = json.loads(z.read("circles.json"))
            self.assertEqual(positive["source_circles_px"], [[13, 17, 5]])
            self.assertEqual(
                z.read("labels/" + positive["name"] + ".txt"),
                b"0 0.25000000 0.33333333 0.20833333 0.20833333\n",
            )
            self.assertEqual(z.read("labels/" + empty["name"] + ".txt"), b"")
            self.assertEqual(empty["status"], "empty")
        self.desk.paths[self.pid].write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.desk.export()

    def test_invalid_circles_and_review_states(self):
        for patch in (
            {"marks": [[50, 30, 5]]},
            {"marks": [[10, 10, float("nan")]]},
            {"marks": [[1, 2, -1]]},
            {"state": "done", "marks": []},
            {"state": "empty"},
            {"state": "unsupported"},
        ):
            with self.assertRaises(ValueError):
                self.desk.save(dict(self.sample, **patch))
        self.assertEqual(self.desk.index()["saved"], {})

    def test_no_validation_photos_and_no_duplicate_import(self):
        (self.root / "labels.json").write_text(json.dumps([{"split": "validation", "id": "private"}]))
        reopened = Desk(self.root)
        self.addCleanup(reopened.db.close)
        self.assertEqual(reopened.add(self.image, "same"), self.pid)
        self.assertEqual([p["id"] for p in reopened.index()["photos"]], [self.pid])


if __name__ == "__main__":
    unittest.main()
