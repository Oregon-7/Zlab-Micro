"""Check separation on actual source pixels and model assignments. This script only reads the snapshot and original images."""

import hashlib
import io
import itertools
import json
import sqlite3
import sys
import zipfile

import numpy as np
from PIL import Image

from make_folds import DATA, ROOT, role

sys.path.insert(0, str(ROOT.parent.parent / "Zlab-New-Modules/compute/training/spot_labeler"))
from server import tiles


def main():
    src = ROOT.parent
    catalog = {r["id"]: r for r in json.loads((src / "labels.json").read_text(encoding="utf8"))}
    with sqlite3.connect((src / "manual/annotations.sqlite3").resolve().as_uri() + "?mode=ro", uri=True) as db:
        key = "Uba7cb5a62d16d268"
        catalog["example"] = json.loads(db.execute("select meta from photos where id=?", (key,)).fetchone()[0])
    stages = json.loads((ROOT / "folds.json").read_text())["folds"]
    with zipfile.ZipFile(DATA) as z:
        rows = json.loads(z.read("index.json"))
        groups = sorted({r["group"] for r in rows})
        fingerprints = []
        boxes = {}
        vecs = []
        names = []
        for g in groups:
            meta = catalog[g]
            p = src / ("manual" if g == "example" else "photos") / (meta["id"] + ".png")
            fp = hashlib.sha256(p.read_bytes()).hexdigest()
            assert fp == meta["sha256"] and fp not in fingerprints
            fingerprints.append(fp)
            im = Image.open(p).convert("RGB")
            t = {r["key"]: r["box"] for r in tiles(meta, im.size)}
            boxes[g] = []
            for a in rows:
                if a["group"] != g:
                    continue
                name = a["name"]
                box = t[name.split("_")[-1]]
                crop = Image.open(io.BytesIO(z.read(name + ".png"))).convert("RGB")
                assert np.array_equal(np.asarray(crop), np.asarray(im.crop(box)))
                boxes[g].append(box)
                vec = np.asarray(crop.convert("L").resize((40, 40)), dtype=np.float64).ravel()
                vecs.append((vec - vec.mean()) / max(np.linalg.norm(vec - vec.mean()), 0.001))
                names.append(name)
    rects = []
    for bb in boxes.values():
        for x, y in itertools.combinations(bb, 2):
            dw = min(x[2], y[2]) - max(x[0], y[0])
            dh = min(x[3], y[3]) - max(x[1], y[1])
            rects.append(max(dw, 0) * max(dh, 0))
    assert max(rects) == 0
    sim = np.triu(np.stack(vecs) @ np.stack(vecs).T, 1)
    i, j = np.unravel_index(sim.argmax(), sim.shape)
    out = {
        "photos": len(fingerprints),
        "tiles": len(names),
        "unique_tiles": len({r["sha256"] for r in rows}),
        "same_photo_pairs": len(rects),
        "max_shared_pixels": max(rects),
        "max_thumbnail_correlation": float(sim[i, j]),
        "closest": [names[i], names[j]],
    }
    for scheme, plan in stages.items():
        assert set(plan) == set(names)
        same = []
        for k in range(1, 6):
            split = {
                part: {r["name"] for r in rows if role(plan[r["name"]], k) == part}
                for part in ("train", "val", "test")
            }
            assert sum(map(len, split.values())) == len(set.union(*split.values())) == 389
            train = {r["group"] for r in rows if r["name"] in split["train"]}
            same.extend(sorted(t for t in split["test"] if t.split("_")[0] in train))
            if scheme == "photo":
                assert len({(r["group"], role(plan[r["name"]], k)) for r in rows}) == len(groups)
        out[scheme] = {"test_tiles_with_training_sibling": len(same), "total": 389}
    assert out["photo"]["test_tiles_with_training_sibling"] == 0
    print(out)
    (ROOT / "audit.json").write_text(json.dumps(out, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
