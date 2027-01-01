"""YOLOv8n grid detector. Shares only the geometry code with the baseline."""

import json
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from tools import grid_locator as baseline

from .yolo_decode import decode

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SIZE = 224
WEIGHTS = HERE / "sites.onnx"
MODEL = "yolov8n-grid"
VIEWS = 1  # The released fusion model uses one normalized YOLO view.


@lru_cache(maxsize=1)
def cutoff():
    config = json.loads((HERE / "calibration.json").read_text(encoding="utf8"))
    return config["selected"][str(VIEWS)]["threshold"]


@lru_cache(maxsize=2)
def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def _predict(photo, views, weights=WEIGHTS):
    dims = np.maximum(
        1, np.rint(np.array(photo.size) * SIZE / max(photo.size)).astype(int)
    )
    offset = (SIZE - dims) // 2
    gray = np.asarray(
        photo.convert("L").resize(tuple(dims), Image.Resampling.BOX), dtype=np.float32
    )
    if gray.std() < 1.5:
        return None
    base = np.full((SIZE, SIZE), np.median(gray), np.float32)
    x, y = offset
    w, h = dims
    base[y : y + h, x : x + w] = gray
    base = np.clip(0.5 + 0.20 * (base - base.mean()) / np.sqrt(base.var() + 64), 0, 1)
    inp = np.stack([base, base[:, ::-1], 1 - base][:views])[:, None].repeat(3, axis=1)
    pred = session(weights).run(None, {"image": inp})[0].transpose(0, 2, 1)
    if views > 1:
        pred[1, :, 0] = SIZE - pred[1, :, 0]
    return pred, dims, offset


def _filter(photo, raw, threshold):
    if raw is None:
        return None
    pred, dims, offset = raw
    v, i = np.nonzero(pred[..., 4] >= threshold)
    data = pred[v, i]
    boxes = data[:, :4].astype(np.float64)
    scores = data[:, 4].astype(np.float64)
    boxes[:, :2] -= offset
    ok = ((boxes[:, :2] >= 0) & (boxes[:, :2] < dims)).all(1) & (boxes[:, 2:] >= 3).all(
        1
    )
    boxes, scores, v = boxes[ok], scores[ok], v[ok]
    if not len(boxes):
        return None
    lo = boxes[:, :2] - boxes[:, 2:] * 0.5
    hi = boxes[:, :2] + boxes[:, 2:] * 0.5
    area = boxes[:, 2:].prod(1)
    order = np.argsort(-scores)
    merged = []
    confidences = []
    # Cluster overlapping heads, preserving one vote per view and never
    # merging distinct sites based on row or column position.
    while order.size:
        j = order[0]
        inter = np.maximum(
            0, np.minimum(hi[j], hi[order]) - np.maximum(lo[j], lo[order])
        ).prod(1)
        hit = inter > 0.42 * (area[j] + area[order] - inter)
        group = order[hit]
        order = order[~hit]
        if len(pred) == 1:
            merged.append(boxes[j])
            confidences.append(scores[j])
        else:
            ids = group[np.unique(v[group], return_index=True)[1]]
            merged.append(np.average(boxes[ids], weights=scores[ids], axis=0))
            confidence = scores[ids].mean() * (0.7 + 0.3 * len(ids) / len(pred))
            confidences.append(confidence)
    merged = np.asarray(merged) * np.tile(photo.size / dims, 2)
    conf = np.asarray(confidences)
    return decode(photo, merged[conf >= threshold], conf[conf >= threshold])


def detect(photo):
    return _filter(photo, _predict(photo, VIEWS), cutoff())


def _disabled_session():
    raise RuntimeError("GridNet inference is forbidden in the YOLO pipeline")


# Bind a separate instance of the common geometry module so using this
# adapter cannot change baseline._detect, including in the same process.
spec = spec_from_file_location("tools.yolo_geometry", baseline.__file__)
geometry = module_from_spec(spec)
spec.loader.exec_module(geometry)
geometry._detect = detect
geometry._session = _disabled_session
geometry.MODEL = MODEL


def locate(photo):
    return geometry.locate(photo)
