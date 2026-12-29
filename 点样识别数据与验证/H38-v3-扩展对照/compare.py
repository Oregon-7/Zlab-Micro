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


EXTERNAL = Path("../H38-v3-外部对照")
PLAN = "923b05ab360fb69abfefb258fcc9cd4913ceb4c6e0ad0251937c19d7568d3abc"


def manifest():
    plan = json.loads(checked(Path("split78.json"), PLAN))
    ids = [n for n, k in plan["folds"]["random"].items() if k == 1]
    assert len(ids) == len(set(ids)) == 78
    parts = {}
    for k, part in enumerate(("test", "val", "train"), start=1):
        with Path(part + ".csv").open(encoding="utf-8-sig") as f:
            parts[part] = list(csv.DictReader(f))
        assert [r["id"] for r in parts[part]] == [
            n for n, v in plan["folds"]["random"].items() if v == k
        ]
    assert len({r["sha256"] for p in parts.values() for r in p}) == 389
    return plan, ids


def run(model, rows, images):
    times, output = {}, {}
    if model == "H38-v3":
        folder = Path("models/random_1")
        lock = json.loads(Path("lock78.json").read_text())
        assert {n for n, v in lock["assignments"].items() if v == "test"} == set(images)
        assert lock["model"]["plan_sha256"] == PLAN
        spec = json.loads((folder / "model.json").read_text())
        assert lock["model"] == spec
        assert (spec["n_train"], spec["n_val"], spec["n_test"]) == (233, 78, 78)
        engine = session(checked(folder / "model.onnx", lock["export"]["sha256"]))
        threshold = spec["threshold"]
        fn = predict
    else:
        threshold, digest = MODELS[model]
        engine = session(checked(EXTERNAL / (model + ".onnx"), digest))
        fn = external
    which = list(images)
    print(model, engine.get_inputs()[0].shape, len(which), flush=True)
    for _ in range(2):
        fn(engine, images[which[0]], threshold)
    for n in which:
        tic = time.perf_counter()
        output[n] = fn(engine, images[n], threshold)
        times[n] = (time.perf_counter() - tic) * 1000
    assert len(output) == 78
    summary, details = metrics(rows, [output[r["name"]] for r in rows], 0.0)
    for r in details:
        n = r["name"]
        r["ms"] = times[n]
        im = images[n]
        r["outside"] = sum(
            not (0 <= x < im.width and 0 <= y < im.height)
            for x, y, _, _ in r["circles"]
        )
    print(
        model,
        {
            k: summary[k]
            for k in ("gt", "pred", "tp", "f1", "mae", "exact", "within_one")
        },
        "ms",
        np.median(list(times.values())),
        flush=True,
    )
    Path(model + ".json").write_text(
        json.dumps(details, allow_nan=False), encoding="utf8"
    )


def main():
    plan, ids = manifest()
    with ZipFile(io.BytesIO(checked(ROOT / "dataset.zip", plan["sha256"]))) as z:
        index = {r["name"]: r for r in json.loads(z.read("index.json"))}
        rows = [index[n] for n in ids]
        images = {}
        for n in ids:
            buf = z.read(n + ".png")
            assert hashlib.sha256(buf).hexdigest() == index[n]["sha256"]
            images[n] = Image.open(io.BytesIO(buf)).convert("RGB")
    for model in sys.argv[1:] or ["H38-v3", *MODELS]:
        run(model, rows, images)


if __name__ == "__main__":
    main()
