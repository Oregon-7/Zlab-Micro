"""Read a single consistent SQLite snapshot and freeze reviewed crops by photo."""

import csv
import hashlib
import io
import json
import sqlite3
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent / "Zlab-New-Modules/compute/training/spot_labeler"))
from server import checked, png, tiles

VAL = {"H03", "H04", "H15", "H16", "H28", "H37"}
TEST = {"H07", "H08", "H13", "H14", "H30", "H32", "H36"}
OLD_SHA = "c38af281a30826807cbc0cc078ba7f9f5522fd3d2995087879be14532a2ad9ec"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def write_table(name, rows):
    with open(HERE / name, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    raw = (ROOT / "F25-v2/dataset.zip").read_bytes()
    assert digest(raw) == OLD_SHA
    db = sqlite3.connect((ROOT / "manual/annotations.sqlite3").as_uri() + "?mode=ro", uri=True)
    db.execute("BEGIN")
    edits = {
        k: (r, json.loads(d))
        for k, r, d in db.execute(
            "SELECT tile,rev,data FROM edits WHERE (tile,rev) IN (SELECT tile,max(rev) FROM edits GROUP BY tile)"
        )
    }
    db.close()
    catalog = {row["id"]: row for row in json.loads((ROOT / "labels.json").read_text(encoding="utf8"))}
    photos = sorted(k for k in catalog if "H02" <= k <= "H38" and catalog[k]["split"] == "train")
    assert len(photos) == 36 and "H21" not in photos
    records = []
    status = []
    overview = []
    images = {}
    src_hash = set()
    vectors = []

    def push(a, b):
        assert digest(b) == a["sha256"]
        assert a["name"] not in images
        with Image.open(io.BytesIO(b)) as im:
            assert im.size == (a["width"], a["width"])
            small = np.asarray(im.convert("L").resize((40, 40)), dtype=np.float32).flatten()
            vectors.append((small - small.mean()) / max(0.001, np.linalg.norm(small - small.mean())))
        records.append(a)
        images[a["name"]] = b

    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for a in json.loads(z.read("index.json")):
            if a["name"] in {"F00_2-3", "F00_3-4"}:
                continue
            rev, cur = edits[a["name"].replace("_", "/").replace("example", "Uba7cb5a62d16d268")]
            assert cur["state"] in ("done", "empty") and a["rev"] == rev and a["marks"] == cur["marks"]
            push(a, z.read(a["name"] + ".png"))
    assert len(records) == 149
    for g in photos + ["F26"]:
        m = catalog[g]
        assert m["split"] == "train"
        raw = (ROOT / "photos" / (g + ".png")).read_bytes()
        sha = digest(raw)
        assert sha == m["sha256"] and sha not in src_hash
        src_hash.add(sha)
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        a = np.asarray(im)
        color = int(np.count_nonzero(np.ptp(a, axis=2)))
        split = "extra" if g == "F26" else "val" if g in VAL else "test" if g in TEST else "train"
        counts = Counter()
        for t in tiles(m, im.size):
            tile = g + "/" + t["key"]
            rev, doc = edits.get(tile, (0, None))
            state = checked(doc, t["box"])["state"] if doc else "unrecorded"
            use = state in ("done", "empty")
            counts[state] += 1
            status.append(
                {
                    "photo": g,
                    "tile": t["key"],
                    "state": state,
                    "revision": rev,
                    "box": json.dumps(t["box"]),
                    "circles": len(doc["marks"]) if use else None,
                    "partition": split if use else "excluded",
                }
            )
            if not use:
                continue
            crop = im.crop(t["box"])
            b = png(crop)
            counts["marks"] += len(doc["marks"])
            push(
                {
                    "name": g + "_" + t["key"],
                    "group": g,
                    "split": split,
                    "width": crop.width,
                    "marks": doc["marks"],
                    "rev": rev,
                    "sha256": digest(b),
                    "box": t["box"],
                },
                b,
            )
        overview.append(
            dict(
                photo=g,
                partition=split if counts["done"] + counts["empty"] else "excluded",
                **{k: counts[k] for k in ["done", "empty", "marks", "skip", "draft", "unrecorded"]},
                color_pixels=color,
                source=m["source"],
                member=m["member"],
                sha256=sha,
            )
        )
    assert len({r["sha256"] for r in records}) == len(records)
    assert len({(r["group"], r["split"]) for r in records}) == len({r["group"] for r in records})
    h = [r for r in records if r["group"].startswith("H")]
    assert (len(h), sum(len(r["marks"]) for r in h)) == (233, 2550)
    corr = np.triu(np.stack(vectors) @ np.stack(vectors).T, 1)
    pairs = [
        (records[i]["name"], records[j]["name"], float(corr[i, j]))
        for i, j in zip(*np.where(corr > 0.97))
        if records[i]["split"] != records[j]["split"]
    ]
    print("cross-split similar", len(pairs), pairs[:5])
    assert not pairs
    write_table("photos.csv", overview)
    write_table("audit.csv", status)
    print("H chromatic pixels", sum(x["color_pixels"] for x in overview[:-1]))
    summary = {}
    for s in ["train", "val", "test", "extra"]:
        summary[s] = {}
        for label in ["H", "F", "all"]:
            rows = [
                a
                for a in records
                if a["split"] == s and (label == "all" or a["group"].startswith("H") == (label == "H"))
            ]
            if not rows:
                continue
            obj = {
                "groups": sorted({r["group"] for r in rows}),
                "tiles": len(rows),
                "empty": sum(not r["marks"] for r in rows),
                "marks": sum(len(r["marks"]) for r in rows),
            }
            summary[s][label] = obj
            print(s, label, len(obj["groups"]), obj["tiles"], obj["empty"], obj["marks"])
    with zipfile.ZipFile(HERE / "dataset.zip", "w") as z:
        for k, b in images.items():
            z.writestr(zipfile.ZipInfo(k + ".png"), b)
        z.writestr(zipfile.ZipInfo("index.json"), json.dumps(records, separators=(",", ":")))
    summary["sha256"] = digest((HERE / "dataset.zip").read_bytes())
    (HERE / "split.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary["sha256"], (HERE / "dataset.zip").stat().st_size)


if __name__ == "__main__":
    main()
