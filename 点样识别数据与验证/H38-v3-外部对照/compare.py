"""Offline evaluation of the fixed H38-v3 image snapshot, no training or calibration."""

import csv
import hashlib
import io
import json
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path("../H38-v3")
sys.path.insert(0, str(ROOT.resolve()))
from circles import predict
from scoring import metrics

# colonycount v0.1.0 model registry. Weights: CC BY 4.0, see README.md.
MODELS = {
    "yolox-tiny": (
        0.50,
        "cbc98f010e242726c781b0a4c6d6ea5a6d6c2b81ed7f28b2b30603ccacf8900e",
    ),
    "rfdetr-nano": (
        0.40,
        "42e7602cbcbb4b18d1851464b660a42d744d0b86edf11c02eb62046141081586",
    ),
    "yolox-m": (
        0.35,
        "392a148324c462b36777d353ded9be3db17a67f9adbecab376099183ff4500f6",
    ),
}
cv2.setNumThreads(1)


def checked(path, digest):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest, path
    return raw


def session(raw):
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 4
    cfg.inter_op_num_threads = 1
    return ort.InferenceSession(raw, cfg, providers=["CPUExecutionProvider"])


def external(engine, image, threshold):
    # Comparison uses pre-cropped patches without a circular plate rim.
    # Single-tile mode as documented in colonycount: RGB, native scale, right/bottom zero padding.
    _, c, h, w = engine.get_inputs()[0].shape
    assert c == 3 and h == w and image.width <= w and image.height <= h
    data = np.zeros((1, 3, h, w), np.float32)
    data[0, :, : image.height, : image.width] = (
        np.asarray(image).transpose(2, 0, 1) / 255.0
    )
    box, score = engine.run(["boxes", "scores"], {"images": data})
    box = box.reshape(-1, 4).astype(float)
    score = score.reshape(-1)
    assert (
        np.isfinite(box).all() and np.isfinite(score).all() and len(box) == len(score)
    )
    use = score >= threshold
    if not np.any(use):
        return []
    box, score = box[use], score[use]
    wh = box[:, 2:] - box[:, :2]
    xy = (box[:, :2] + box[:, 2:]) / 2
    rects = np.hstack((box[:, :2], wh))
    ids = np.asarray(
        cv2.dnn.NMSBoxes(rects.tolist(), score.tolist(), 0.0, 0.4), int
    ).ravel()
    return np.column_stack((xy, wh.mean(axis=1) / 2, score))[np.sort(ids)].tolist()


def run(model, rows, images, folds, cached):
    times, output = {}, {}
    for k in range(1, 6) if model == "H38-v3" else [0]:
        if k:
            folder = ROOT / "models" / f"photo_{k}"
            path = folder / "model.onnx"
            hashes = {
                s.split()[1]: s.split()[0]
                for s in (ROOT / "models.sha256").read_text().splitlines()
            }
            engine = session(checked(path, hashes[path.relative_to(ROOT).as_posix()]))
            threshold = json.loads((folder / "model.json").read_text())["threshold"]
            which = [n for n in images if folds[n] == k]
            fn = predict
        else:
            threshold, digest = MODELS[model]
            engine = session(checked(Path(model + ".onnx"), digest))
            which = list(images)
            fn = external
        print(model, k, engine.get_inputs()[0].shape, len(which), flush=True)
        for _ in range(2):
            fn(engine, images[which[0]], threshold)
        for n in which:
            tic = time.perf_counter()
            out = fn(engine, images[n], threshold)
            times[n] = (time.perf_counter() - tic) * 1000
            assert n not in output
            output[n] = out
        del engine
    assert len(output) == 389
    summary, details = metrics(rows, [output[r["name"]] for r in rows], 0.0)
    for r in details:
        n = r["name"]
        r["ms"] = times[n]
        im = images[n]
        r["outside"] = sum(
            not (0 <= x < im.width and 0 <= y < im.height)
            for x, y, _, _ in r["circles"]
        )
        if model == "H38-v3":
            assert all(cached[n][f] == r[f] for f in ("gt", "tp", "pred"))
    print(
        model,
        {
            k: summary[k]
            for k in ("gt", "pred", "tp", "f1", "mae", "exact", "within_one")
        },
        "ms",
        np.median(list(times.values())),
        "outside",
        sum(r["outside"] for r in details),
        flush=True,
    )
    Path(model + ".json").write_text(
        json.dumps(details, allow_nan=False), encoding="utf8"
    )


def main():
    plan = json.loads(
        checked(
            ROOT / "folds.json",
            "9bd62a881c7bd04283bc9fae9d25011ab522862db097653357097f29ec3327df",
        )
    )
    cached = json.loads((ROOT / "results/predictions.json").read_text(encoding="utf8"))[
        "photo"
    ]
    with ZipFile(io.BytesIO(checked(ROOT / "dataset.zip", plan["sha256"]))) as z:
        rows = json.loads(z.read("index.json"))
        images = {
            r["name"]: Image.open(io.BytesIO(z.read(r["name"] + ".png"))).convert("RGB")
            for r in rows
        }
    folds = plan["folds"]["photo"]
    assert len(rows) == len(images) == 389 and set(images) == set(folds) == set(cached)
    assert len({(r["group"], folds[r["name"]]) for r in rows}) == 54
    with (ROOT / "folds.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            assert r["photo" + str(folds[r["tile_name"]])] == "test"
    for model in sys.argv[1:] or ["H38-v3", *MODELS]:
        run(model, rows, images, folds, cached)


if __name__ == "__main__":
    main()
