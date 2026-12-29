"""Keep the old split, remove the two requested source photographs and all their tiles."""

import csv
import hashlib
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "H38-v1"
EXCLUDE = {"H30", "H36"}
ORIG = "b050cc8676d965cd78279d904aa8be73b35bf3bc41abd34c4cd9ca89a7dcd6b9"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze():
    old = SOURCE / "dataset.zip"
    assert sha(old) == ORIG
    out = HERE / "dataset.zip"
    with zipfile.ZipFile(old) as z:
        src = json.loads(z.read("index.json"))
        removed = [r for r in src if r["group"] in EXCLUDE]
        assert len(removed) == 11 and {r["split"] for r in removed} == {"test"}
        assert sum(len(r["marks"]) for r in removed) == 185
        rows = [r for r in src if r["group"] not in EXCLUDE]
        assert len(rows) == 378 and len({r["sha256"] for r in rows}) == 378
        assert len({(r["group"], r["split"]) for r in rows}) == len({r["group"] for r in rows})
        with zipfile.ZipFile(out, "x") as target:
            for r in rows:
                name = r["name"] + ".png"
                payload = z.read(name)
                assert hashlib.sha256(payload).hexdigest() == r["sha256"]
                target.writestr(zipfile.ZipInfo(name), payload)
            target.writestr(zipfile.ZipInfo("index.json"), json.dumps(rows, separators=(",", ":")))
    with zipfile.ZipFile(out) as check:
        assert len(check.namelist()) == 379
        assert not any(k.startswith(("H30_", "H36_")) for k in check.namelist())
        assert json.loads(check.read("index.json")) == rows
    for filename in ("photos.csv", "audit.csv"):
        with (SOURCE / filename).open(encoding="utf-8-sig", newline="") as f:
            filtered = [r for r in csv.DictReader(f) if r["photo"] not in EXCLUDE]
        with (HERE / filename).open("x", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(filtered[0]))
            w.writeheader()
            w.writerows(filtered)
    summary = {"sha256": sha(out), "source_sha256": ORIG, "removed": sorted(EXCLUDE)}
    for part, expected in [("train", 222), ("val", 69), ("test", 80), ("extra", 7)]:
        summary[part] = {}
        for group in ("H", "F", "all"):
            selected = [
                r
                for r in rows
                if r["split"] == part and (group == "all" or (r["group"].startswith("H") == (group == "H")))
            ]
            if not selected:
                continue
            summary[part][group] = {
                "groups": sorted({r["group"] for r in selected}),
                "tiles": len(selected),
                "marks": sum(len(r["marks"]) for r in selected),
                "empty": sum(not r["marks"] for r in selected),
            }
        assert summary[part]["all"]["tiles"] == expected
        print(part, summary[part]["all"])
    (HERE / "split.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(sha(out))


if __name__ == "__main__":
    freeze()
