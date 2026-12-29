"""Read-only integrity checks for the archived weights, photos, splits and labels."""

import csv
import hashlib
import io
import json
import sqlite3
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
DATA = HERE / "点样识别数据与验证"
EXPERIMENT = DATA / "H38-v3-扩展对照"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_files():
    entries = (HERE / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for line in entries:
        sha, name = line.split("  ", 1)
        path = (HERE / name).resolve()
        require(path.is_relative_to(HERE) and digest(path) == sha, name)
    print(f"{len(entries)} files OK")


def verify_data():
    from PIL import Image

    from crop_grid import tiles

    meta = {
        r["id"]: r
        for r in json.loads((DATA / "labels.json").read_text(encoding="utf8"))
    }
    with sqlite3.connect(
        (DATA / "manual/annotations.sqlite3").as_uri() + "?mode=ro", uri=True
    ) as db:
        require(db.execute("pragma integrity_check").fetchone() == ("ok",), "SQLite")
        edits = db.execute("select count(*) from edits").fetchone()[0]
        require(edits == 7370, "annotation revisions")
        meta["example"] = json.loads(
            db.execute(
                "select meta from photos where id=?", ("Uba7cb5a62d16d268",)
            ).fetchone()[0]
        )
    with ZipFile(DATA / "H38-v3/dataset.zip") as z:
        rows = json.loads(z.read("index.json"))
        by_name = {r["name"]: r for r in rows}
        require(
            len(rows) == len(by_name) == 389
            and sum(len(r["marks"]) for r in rows) == 4027,
            "dataset",
        )
        for group in sorted({r["group"] for r in rows}):
            rec = meta[group]
            folder = DATA / ("manual" if group == "example" else "photos")
            path = folder / (rec["id"] + ".png")
            require(digest(path) == rec["sha256"], group)
            with Image.open(path) as image:
                boxes = {t["key"]: t["box"] for t in tiles(rec, image.size)}
                for r in rows:
                    if r["group"] != group:
                        continue
                    name = r["name"]
                    raw = z.read(name + ".png")
                    require(hashlib.sha256(raw).hexdigest() == r["sha256"], name)
                    expected = image.crop(boxes[name.split("_")[-1]]).convert("RGB")
                    with Image.open(io.BytesIO(raw)) as im:
                        require(
                            expected.size == im.size
                            and expected.tobytes() == im.convert("RGB").tobytes(),
                            name,
                        )
    assignment = json.loads((EXPERIMENT / "lock78.json").read_text(encoding="utf8"))[
        "assignments"
    ]
    seen = set()
    for role, n in [("train", 233), ("val", 78), ("test", 78)]:
        with (EXPERIMENT / (role + ".csv")).open(encoding="utf-8-sig") as f:
            part = list(csv.DictReader(f))
        require(len(part) == n, role)
        for r in part:
            name = r["id"]
            require(
                name not in seen
                and assignment[name] == role
                and by_name[name]["sha256"] == r["sha256"],
                name,
            )
            seen.add(name)
    require(seen == set(by_name), "splits")
    print(
        "389 crops pixel-matched, 4,027 circles, splits 233/78/78 and 7,370 revisions OK"
    )


if __name__ == "__main__":
    verify_files()
    verify_data()
