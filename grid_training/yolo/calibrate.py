"""Pick confidence cuts on train sources only, never looking at evaluation cases."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .train_yolo import DEFAULT_RUN, ROOT, SIZE


def calibration(config):
    from grid_training import benchmark
    from grid_training.augment import Samples

    records = json.loads(
        (ROOT / "点样识别数据与验证/labels.json").read_text(encoding="utf-8-sig")
    )
    allowed = set(json.loads(config.read_text(encoding="utf8"))["training_ids"])
    if len(allowed) != 79 or allowed != {
        r["id"] for r in records if r["split"] == "train"
    }:
        raise ValueError("Calibration sources must match the 79 training images")
    for r in records:
        if r["id"] not in allowed:
            continue
        path = ROOT / "点样识别数据与验证/photos" / (r["id"] + ".png")
        if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"Changed calibration source {path.name}")
        ph = benchmark.lab.read_photo(path)
        yield ph, benchmark.lab.manual_grid(r, np.array(ph.size))[0]
    data = Samples(ROOT, size=SIZE, extended=True)
    for seed in range(3049871, 3049871 + 96):
        im, grid, source = data.sample(seed)
        if source not in allowed and source != "synthetic":
            raise ValueError("Unexpected augmentation source")
        yield Image.fromarray(im), grid


def calibrate(weights, config, out):
    if out.exists():
        raise FileExistsError("Use a new destination for calibration results")
    from grid_fusion import yolo_grid as y
    from grid_training import benchmark

    runs = {(views, cut): [] for views in (1, 3) for cut in (0.15, 0.25, 0.35, 0.45)}
    for ph, gt in calibration(config):
        raw = y._predict(ph, 3, weights=weights)
        for (v, t), items in runs.items():
            outputs = None if raw is None else (raw[0][:v], *raw[1:])
            pred = y.baseline._decode(ph, y._filter(ph, outputs, t))
            result = benchmark.measure(lambda _, p=pred: p, ph, gt)
            items.append(
                (
                    int(result["matched"]),
                    result["hits"],
                    int(not result["matched"] and not result["review"]),
                )
            )
    totals = []
    for (v, t), items in runs.items():
        if len(items) != 175:
            raise ValueError("Expected 79 photos plus 96 augmentations")
        m, h, s = map(int, np.sum(items, axis=0))
        totals.append(
            {"views": v, "threshold": t, "matched": m, "hits": h, "silent": s}
        )
    print(totals, flush=True)
    chosen = {
        str(v): max(
            (x for x in totals if x["views"] == v),
            key=lambda r: (r["matched"], r["hits"], -r["silent"]),
        )
        for v in (1, 3)
    }
    print("Selected", chosen)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(
        json.dumps(
            {
                "train": 79,
                "augmentations": 96,
                "candidates": totals,
                "selected": chosen,
                "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            },
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_RUN / "sites.onnx")
    parser.add_argument("--config", type=Path, default=DEFAULT_RUN / "config.json")
    parser.add_argument("--out", type=Path, default=DEFAULT_RUN / "calibration.json")
    args = parser.parse_args()
    calibrate(args.weights, args.config, args.out)
