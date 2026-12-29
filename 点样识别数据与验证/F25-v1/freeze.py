import argparse
import hashlib
import io
import json
import sqlite3
import sys
import zipfile
from pathlib import Path

arg = argparse.ArgumentParser()
arg.add_argument("workspace", type=Path)
workspace = arg.parse_args().workspace.resolve()
sys.path.insert(0, str(workspace / "Zlab-New-Modules/compute/training/spot_labeler"))
from PIL import Image
from server import checked, png, tiles

r = workspace / "点样识别数据与验证"
db = sqlite3.connect((r / "manual/annotations.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
db.execute("begin")
saved = {
    k: (rev, json.loads(d))
    for k, rev, d in db.execute(
        "select tile,rev,data from edits where (tile,rev) in (select tile,max(rev) from edits group by tile)"
    )
}
catalog = [
    (p, r / "photos" / (p["id"] + ".png"))
    for p in json.loads((r / "labels.json").read_text(encoding="utf8"))
    if p["split"] == "train" and p["id"] in {f"F{n:02d}" for n in range(26)}
]
catalog.extend(
    (json.loads(meta), r / "manual" / (key + ".png"))
    for key, meta in db.execute("SELECT id,meta FROM photos")
    if key == "Uba7cb5a62d16d268"
)
db.close()

# Frozen before fitting. Different crops of one original always have the same partition.
VALID = {"F01", "F11", "F18", "F22"}
TEST = {"F02", "F08", "F10", "F16", "F24"}
seen = {}
hashes = set()
records = []
with zipfile.ZipFile("dataset.zip", "w", compression=zipfile.ZIP_STORED) as z:
    for p, path in catalog:
        src = path.read_bytes()
        assert p["sha256"] == hashlib.sha256(src).hexdigest()
        assert p["sha256"] not in hashes
        hashes.add(p["sha256"])
        im = Image.open(io.BytesIO(src)).convert("RGB")
        group = p["id"] if p["id"].startswith("F") else "example"
        split = "test" if group in TEST else "val" if group in VALID else "train"
        for t in tiles(p, im.size):
            rev, d = saved.get(p["id"] + "/" + t["key"], (None, None))
            if not d or d["state"] not in ("done", "empty"):
                continue
            marks = checked(d, t["box"])["marks"]
            crop = im.crop(t["box"])
            assert crop.width == crop.height
            name = group + "_" + t["key"]
            img = png(crop)
            fingerprint = hashlib.sha256(img).hexdigest()
            assert fingerprint not in seen, (name, seen.get(fingerprint))
            seen[fingerprint] = name
            z.writestr(name + ".png", img)
            records.append(
                {
                    "name": name,
                    "group": group,
                    "split": split,
                    "width": crop.width,
                    "marks": marks,
                    "rev": rev,
                    "sha256": fingerprint,
                }
            )
    z.writestr("index.json", json.dumps(records, separators=(",", ":")))
for split in ["train", "val", "test", "all"]:
    rows = [a for a in records if a["split"] == split or split == "all"]
    print(
        split,
        sorted({a["group"] for a in rows}),
        len(rows),
        sum(not a["marks"] for a in rows),
        sum(len(a["marks"]) for a in rows),
    )
print("SHA256", hashlib.sha256(Path("dataset.zip").read_bytes()).hexdigest())
print("bytes", Path("dataset.zip").stat().st_size)
