import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter

ARCHIVE = "c38af281a30826807cbc0cc078ba7f9f5522fd3d2995087879be14532a2ad9ec"
EXCLUDED = {"F00_2-3", "F00_3-4"}


def enhance(image):
    """Suppress isolated pixels and slow illumination changes, keeping weak local features."""
    x = np.asarray(image.convert("L"), dtype=np.float32)
    y = 0.55 * median_filter(x, size=3, mode="reflect") + 0.45 * gaussian_filter(x, 0.55)
    background = gaussian_filter(y, max(8.0, 0.15 * image.width), mode="reflect")
    corrected = y - 0.85 * background - 0.15 * np.median(y)
    high = max(58.0, np.percentile(corrected, 99.55))
    out = np.clip(32 + 197 * corrected / high, 0, 255)
    return Image.fromarray(out.round().astype("uint8")).convert("RGB")


def read(split):
    buf = Path("dataset.zip").read_bytes()
    assert hashlib.sha256(buf).hexdigest() == ARCHIVE
    with zipfile.ZipFile(io.BytesIO(buf)) as z:
        for r in json.loads(z.read("index.json")):
            if r["name"] in EXCLUDED or (split != "all" and r["split"] != split):
                continue
            yield r, Image.open(io.BytesIO(z.read(r["name"] + ".png"))).convert("RGB")


def prepare():
    # Keep test images and labels out of YOLO training directories entirely.
    for v in ("raw", "clean"):
        root = Path("inputs") / v
        for split in ("train", "val"):
            for kind in ("images", "labels"):
                (root / kind / split).mkdir(parents=True, exist_ok=True)
            n = 0
            for r, im in read(split):
                name = r["name"]
                (im if v == "raw" else enhance(im)).save(root / "images" / split / (name + ".png"))
                labels = []
                for x, y, rad in r["marks"]:
                    s = im.width
                    x1, y1 = max(0, x - rad), max(0, y - rad)
                    x2, y2 = min(s, x + rad), min(s, y + rad)
                    labels.append(
                        "0 "
                        + " ".join(
                            f"{a:.9f}"
                            for a in ((x1 + x2) / 2 / s, (y1 + y2) / 2 / s, (x2 - x1) / s, (y2 - y1) / s)
                        )
                        + "\n"
                    )
                (root / "labels" / split / (name + ".txt")).write_text("".join(labels))
                n += 1
            assert n == {"train": 83, "val": 28}[split]
        (root / "data.yaml").write_text(
            f"path: {root.resolve()}\ntrain: images/train\nval: images/val\nnames: [colony]\n"
        )


if __name__ == "__main__":
    prepare()
