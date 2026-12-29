"""One square crop or a CPU check of both MobileSAM pipelines. Run from the bundle directory."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from detector import get_detector, get_sam, single
from prep import read


def infer(im, kind, detector, sam, limit, device="cpu"):
    im = ImageOps.exif_transpose(im).convert("RGB")
    if im.width != im.height:
        raise ValueError("Expected one square crop")
    _, results, masks = single(im, kind, detector, sam, device)
    idx = [i for i, c in enumerate(results) if c[3] >= limit]
    return [results[i] for i in idx], masks[idx]


def check(sam, limits, path):
    rows = list(read("test"))
    ref = json.loads(Path("results/test_predictions.json").read_text())
    output = {}
    for kind in ["raw", "clean"]:
        key = kind + "_sam"
        model = get_detector(kind, "cpu")

        def run(image, variant=kind, det=model, threshold=limits[key]):
            return infer(image, variant, det, sam, threshold)

        for _ in range(2):
            run(rows[0][1])
        times, delta, mismatch, err = [], [], [], []
        for (r, im), expected in zip(rows, ref[key], strict=True):
            assert expected["name"] == r["name"]
            start = time.perf_counter()
            crops, masks = run(im)
            times.append((time.perf_counter() - start) * 1000)
            assert masks.shape == (len(crops), 256, 256)
            err.append(abs(len(crops) - len(r["marks"])))
            if len(crops) != expected["pred"]:
                mismatch.append(r["name"])
            elif crops:
                diff = np.asarray(crops)[:, None, :2] - np.asarray(expected["circles"])[None, :, :2]
                delta.extend(np.linalg.norm(diff, axis=-1).min(axis=1).tolist())
        output[key] = {
            "n": len(times),
            "median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "different_counts": mismatch,
            "center_delta_px": max(delta, default=None),
            "mae": float(np.mean(err)),
            "exact": err.count(0),
        }
        print(key, output[key], flush=True)
    path.write_text(json.dumps(output, indent=2), encoding="utf8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("image", nargs="?", type=Path)
    source.add_argument("--check", action="store_true")
    ap.add_argument("--method", choices=["raw_sam", "clean_sam"], default="raw_sam")
    ap.add_argument(
        "--masks", type=Path, help="Optional compressed NPZ with one binary mask per accepted detection"
    )
    ap.add_argument(
        "--output", type=Path, default=Path("results/cpu_sam_check.json"), help="Check summary path"
    )
    args = ap.parse_args()
    torch.set_num_threads(4)
    limits = json.loads(Path("results/locks.json").read_text())["thresholds"]
    sam = get_sam("cpu")
    if args.check:
        check(sam, limits, args.output)
        return
    kind = args.method.split("_")[0]
    with Image.open(args.image) as im:
        circles, masks = infer(im, kind, get_detector(kind, "cpu"), sam, limits[args.method])
    if args.masks:
        np.savez_compressed(args.masks, masks=masks)
    print(json.dumps({"method": args.method, "count": len(circles), "xy_radius_score": circles}, indent=2))


if __name__ == "__main__":
    main()
