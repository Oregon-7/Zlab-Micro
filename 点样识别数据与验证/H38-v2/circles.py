"""Single-crop inference for the H38 checkpoints. Inputs use upper-left pixel edges as (0,0)."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SIZE = 192


def preprocess(image):
    image = ImageOps.exif_transpose(image).convert("L")
    if image.width != image.height:
        raise ValueError("Expected a square crop of one spot.")
    return np.asarray(image.resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.float32) / 255


def extract(maps, width, threshold):
    """Decode local peaks and eliminate near-duplicate detections, allowing touching circles."""
    scores, radii = maps[0], maps[1]
    h, w = scores.shape
    padded = np.pad(scores, 1, constant_values=-1)
    mask = scores >= threshold
    for a in range(3):
        for b in range(3):
            if (a, b) != (1, 1):
                mask &= scores >= padded[a : a + h, b : b + w]
    ys, xs = np.nonzero(mask)
    circles = []
    for i in np.argsort(-scores[ys, xs], kind="stable")[:512]:
        x, y = int(xs[i]), int(ys[i])
        rad = float(np.clip(radii[y, x], 1.0, 36.0))

        # Subpixel refinement using the local maximum's immediate neighbors.
        def offset(left, mid, right):
            return float(np.clip((right - left) / max(1e-6, 2 * (2 * mid - left - right)), -0.5, 0.5))

        dx = offset(*scores[y, x - 1 : x + 2]) if 0 < x < w - 1 else 0.0
        dy = offset(*scores[y - 1 : y + 2, x]) if 0 < y < h - 1 else 0.0
        cx, cy = x + 0.5 + dx, y + 0.5 + dy
        if any((cx - a) ** 2 + (cy - b) ** 2 < max(2.0, 0.50 * (rad + r)) ** 2 for a, b, r, _ in circles):
            continue
        circles.append((cx, cy, rad, float(scores[y, x])))
    return [[float(x * width / w), float(y * width / h), float(r * width / w), s] for x, y, r, s in circles]


def predict(session, image, threshold):
    gray = preprocess(image)
    augmented = np.ascontiguousarray(np.stack([gray, np.fliplr(gray), np.flipud(gray), np.flip(gray)])[:, None])
    p = session.run(None, {"gray": augmented})[0]
    maps = (p[0] + p[1, :, :, ::-1] + p[2, :, ::-1, :] + p[3, :, ::-1, ::-1]) * 0.25
    return extract(maps, image.width, threshold)


def main():
    import onnxruntime as ort

    parser = argparse.ArgumentParser(description="Infer on individual square image crops, not full plates.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.model is None:
        folder = Path(__file__).resolve().parent
        mode = json.loads((folder / "lock.json").read_text(encoding="utf8"))["chosen"]
        path = folder if mode == "v2" else folder.parent / "H38-v1"
        args.model = path / mode / "model.onnx"
    spec = json.loads(args.model.with_suffix(".json").read_text(encoding="utf-8"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(str(args.model), options, providers=["CPUExecutionProvider"])
    with Image.open(args.image) as im:
        circles = predict(session, im, spec["threshold"])
    print(json.dumps({"candidates": len(circles), "xy_radius_score": circles}, indent=2))


if __name__ == "__main__":
    main()
