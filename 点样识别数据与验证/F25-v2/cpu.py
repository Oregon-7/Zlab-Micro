"""Local one-tile CPU inference for the non-SAM experiments. Input: square spot crop."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from circles import extract, preprocess
from fusion import combine
from prep import enhance, read

BASE = Path(__file__).resolve().parent
METHODS = {
    "u0": ["u0"],
    "u1": ["u1"],
    "u2": ["u0", "u1"],
    "raw": ["raw"],
    "clean": ["clean"],
    "fusion": ["u0", "u1", "clean"],
}


def detect(y):
    cx, cy, w, h, s = y[0]
    active = np.flatnonzero(s > 0.04)
    boxes = np.column_stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    area = w * h
    order = active[np.argsort(-s[active], kind="stable")]
    indices = []
    while len(order) and len(indices) < 120:
        i = order[0]
        indices.append(i)
        rest = order[1:]
        hi = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        lo = np.maximum(boxes[i, :2], boxes[rest, :2])
        ins = np.maximum(hi - lo, 0).prod(axis=1)
        order = rest[ins / (area[i] + area[rest] - ins + 1e-8) <= 0.45]
    return np.clip(boxes[indices], 0, 384), s[indices]


class Runtime:
    def __init__(self, method, threads=4):
        cfg = json.loads((BASE / "results/locks.json").read_text())
        self.key = method
        self.t = cfg["thresholds"][method]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.engines = {
            k: ort.InferenceSession(
                str(BASE / "weights" / (k + ".onnx")), opts, providers=["CPUExecutionProvider"]
            )
            for k in METHODS[method]
        }

    def predict(self, im):
        im = ImageOps.exif_transpose(im).convert("RGB")
        if im.height != im.width:
            raise ValueError("Input must be one square spot crop")
        clean = enhance(im) if "u1" in self.engines or "clean" in self.engines else None
        u = []
        y = []
        for k, session in self.engines.items():
            x = clean if k in ("u1", "clean") else im
            if k in ("u0", "u1"):
                v = preprocess(x)
                batch = np.stack([v, np.fliplr(v), np.flipud(v), np.flip(v)])[:, None].copy()
                p = session.run(None, {"image": batch})[0]
                u.append((p[0] + p[1, :, :, ::-1] + p[2, :, ::-1, :] + p[3, :, ::-1, ::-1]) * 0.25)
            else:
                batch = (
                    np.asarray(x.resize((384, 384), Image.Resampling.BILINEAR), dtype=np.float32)
                    .transpose(2, 0, 1)[None]
                    .copy()
                    / 255.0
                )
                boxes, scores = detect(session.run(None, {"image": batch})[0])
                for (l, t, r, b), score in zip(boxes * im.width / 384, scores):
                    y.append([float((l + r) / 2), float((t + b) / 2), float((r - l + b - t) / 4), float(score)])
        centers = extract(np.mean(u, axis=0), im.width, 0.12) if u else []
        pred = combine(centers, y) if self.key == "fusion" else (centers if u else y)
        return [p for p in pred if p[3] >= self.t]


def check(path):
    rows = list(read("test"))
    refs = json.loads((BASE / "results/test_predictions.json").read_text())
    summary = {}
    for tag in METHODS:
        model = Runtime(tag)
        for _ in range(2):
            model.predict(rows[0][1])
        dt = []
        mismatch = []
        err = []
        dev = []
        for (a, im), b in zip(rows, refs[tag], strict=True):
            assert a["name"] == b["name"]
            start = time.perf_counter()
            pred = model.predict(im)
            dt.append((time.perf_counter() - start) * 1000)
            err.append(abs(len(pred) - len(a["marks"])))
            if len(pred) != b["pred"]:
                mismatch.append(b["name"])
            elif pred:
                d = np.array(pred)[:, None, :2] - np.array(b["circles"])[None, :, :2]
                dev.extend(np.linalg.norm(d, axis=-1).min(axis=1).tolist())
        summary[tag] = {
            "n": len(dt),
            "median_ms": float(np.median(dt)),
            "p95_ms": float(np.percentile(dt, 95)),
            "different_counts": mismatch,
            "center_delta_px": max(dev, default=None),
            "exact": err.count(0),
            "mae": float(np.mean(err)),
        }
        print(tag, summary[tag], flush=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?", type=Path)
    ap.add_argument("--method", choices=list(METHODS), default="u1")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--output", type=Path, default=BASE / "results/cpu_check.json", help="Check summary path")
    args = ap.parse_args()
    if args.check:
        check(args.output)
    elif args.image:
        with Image.open(args.image) as im:
            result = Runtime(args.method).predict(im)
        print(json.dumps({"method": args.method, "count": len(result), "xy_radius_score": result}, indent=2))
    else:
        ap.error("Supply a single spot crop or --check")
