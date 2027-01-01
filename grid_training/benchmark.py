"""Paired localization benchmark on held-out photographs and deterministic stress tests.

Run from the repository root: python grid_training/benchmark.py --out outputs/benchmark
Use --baseline-only to cache the old grid scores without loading a new model.
Use --baseline-cache PATH to reuse them in another output directory. A mismatch
in the case, pixel hash, image size or reference coordinates invalidates the cache.

Each source yields six paired cases, not six independent photographs. A match
requires correct dimensions and mean center error below 0.25 local pitches.
Each hit is one point below that same threshold. A shape mismatch gets zero
hits and no center error. Flagged predictions are still scored; no prediction
counts as a failure requiring review. Times exclude preprocessing variants and
the legacy per-site analysis, and include any initialization inside locate().
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "点样识别数据与验证"
sys.path.insert(0, str(ROOT / "Zlab-New-Modules" / "compute"))
from tools import spot_lab as lab
from tools import spot_policy as policy

CASES = ("original", "perspective", "uneven", "missing_column", "glare", "rim")
LIMIT = 0.25


def evaluation_records():
    """Check the locked split and make accidental source reuse fail loudly."""
    seen = set()
    for directory, split, expected in [
        (DATA, "test", 21),
        (DATA / "audit", "audit", 11),
    ]:
        rows = json.loads((directory / "labels.json").read_text(encoding="utf-8-sig"))
        selected = [r for r in rows if r["split"] == split]
        if len(selected) != expected:
            raise ValueError(f"Unexpected size of {split} set")
        seen.update(r["sha256"] for r in rows if r["split"] == "train")
        for row in selected:
            path = directory / "photos" / (row["id"] + ".png")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != row["sha256"] or digest in seen:
                raise ValueError(f"Changed or duplicate image: {path.name}")
            seen.add(digest)
            photo = lab.read_photo(path)
            grid, _ = lab.manual_grid(row, np.array(photo.size))
            yield split, row["id"], photo, grid


def project(photo, grid, side):
    """Map four corners through a homography. PIL takes the inverse transform."""
    size = np.array(photo.size, dtype=float)
    src = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * size
    dst = np.array([[0.19, 0.06], [0.81, 0.02], [0.985, 0.95], [0.015, 0.99]])
    if side < 0:
        dst = 1 - dst[[2, 3, 0, 1]]
    dst *= size
    system = []
    for (x, y), (u, v) in zip(src, dst, strict=True):
        system.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        system.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    matrix = np.append(np.linalg.solve(system, dst.ravel()), 1).reshape(3, 3)
    inverse = np.linalg.inv(matrix)
    coeffs = (inverse / inverse[2, 2]).ravel()[:8]
    background = tuple(np.median(np.asarray(photo)[::8, ::8], axis=(0, 1)).astype(int))
    warped = photo.transform(
        photo.size,
        Image.Transform.PERSPECTIVE,
        coeffs,
        resample=Image.Resampling.BICUBIC,
        fillcolor=background,
    )
    mapped = grid @ matrix[:, :2].T + matrix[:, 2]
    return warped, mapped[..., :2] / mapped[..., 2:]


def uneven(photo, grid, side):
    """Vary local spacings by up to 47%, preserving the order and all image edges."""
    mapped = grid.copy()
    coords = []
    for axis, (length, amplitude) in enumerate(
        zip(photo.size, (0.47, -0.41), strict=True)
    ):
        scale = length / (2 * np.pi)

        def warp(u, scale=scale, amplitude=amplitude):
            return u + side * amplitude * scale * np.sin(u / scale)

        mapped[..., axis] = warp(grid[..., axis])
        sample = np.arange(length + 1)
        coords.append(np.interp(sample[:-1] + 0.5, warp(sample), sample) - 0.5)
    xx, yy = np.meshgrid(*coords)
    channels = [
        map_coordinates(c, [yy, xx], order=1, mode="nearest") for c in photo.split()
    ]
    return Image.fromarray(np.stack(channels, axis=2)), mapped


def occlude(photo, grid, side, case):
    """Leave centers unchanged. Only the column mask needs the reference grid."""
    w, h = photo.size
    y, x = np.ogrid[:h, :w]
    x, y = x.astype("f") + 0.5, y.astype("f") + 0.5
    rgb = np.asarray(photo, dtype=np.float32)
    if case == "missing_column":
        n = grid.shape[1]
        if n < 3:
            raise ValueError("No internal column to obscure")
        col = n // 2 if side > 0 else (n - 1) // 2
        origin = grid[0, 0]
        ux, uy = grid[0, 1] - origin
        vx, vy = grid[1, 0] - origin
        u = ((x - origin[0]) * vy - (y - origin[1]) * vx) / (ux * vy - uy * vx)
        v = (y - origin[1] - u * uy) / vy
        # Feather the mask outside the middle 90% of a column.
        d = np.maximum(np.abs(u - col), np.maximum(-v, v - grid.shape[0] + 1))
        opacity = np.clip((0.50 - d) * 20, 0, 1)
        neutral = np.median(rgb[::8, ::8], axis=(0, 1))
        rgb += opacity[..., None] * (neutral - rgb)
    elif case == "glare":
        u = x / w - 0.5
        v = y / h - 0.45
        distance = ((u + side * 0.43 * v) / 0.05) ** 2 + (v / 0.36) ** 2
        rgb += (270 * np.exp(-distance) + 45 * np.exp(-distance / 6))[..., None]
    elif case == "rim":
        # A glass edge, its inner shadow and a second narrow specular arc.
        distance = np.hypot(x - w * (0.5 + 0.08 * side), y - 0.51 * h)
        d = (distance - 0.475 * max(w, h)) / min(w, h)
        shade = 0.58 * np.exp(-(((d + 0.014) / 0.012) ** 2))
        light = 200 * np.exp(-((d / 0.006) ** 2)) + 95 * np.exp(
            -(((d - 0.024) / 0.008) ** 2)
        )
        rgb *= 1 - shade[..., None]
        rgb += light[..., None]
    else:
        raise ValueError(case)
    return Image.fromarray(np.clip(rgb, 0, 255).astype("uint8")), grid


def variants(name, photo, grid):
    side = 1 if hashlib.sha256(name.encode()).digest()[0] % 2 else -1
    yield "original", photo, grid
    yield "perspective", *project(photo, grid, side)
    yield "uneven", *uneven(photo, grid, side)
    for case in CASES[3:]:
        yield case, *occlude(photo, grid, side, case)


def legacy(photo):
    """Grid-only portion of spot_lab.analyze at 444c770, including output rounding."""
    guide = photo.convert("L")
    guide.thumbnail((640, 640))
    residual, noise = lab.foreground(np.asarray(guide))
    weights = policy.weights()["grid"]
    options = policy.proposals(residual, noise, lab.lattice, lab.islands)
    best = max(options, key=lambda item: item[0] @ weights, default=None)
    if best is None:
        return None
    _, centers, spacing, sign = best
    centers = policy.complete_grid(centers, spacing, sign * residual, noise)
    centers *= np.asarray(photo.size) / guide.size
    if not np.all((centers >= 0) & (centers < photo.size)):
        return None
    return {"centers": np.round(centers / photo.size, 6) * photo.size, "review": False}


def measure(infer, photo, target):
    start = perf_counter()
    prediction = infer(photo)
    elapsed = perf_counter() - start
    centers = (
        None if prediction is None else np.asarray(prediction["centers"], dtype=float)
    )
    if centers is not None and (
        centers.ndim != 3 or centers.shape[2] != 2 or not np.isfinite(centers).all()
    ):
        raise ValueError("Invalid predicted centers")
    shape = (0, 0) if centers is None else centers.shape[:2]
    same = shape == target.shape[:2]
    avg, hits, p95 = None, 0, None
    if same:
        # Use the smaller local pitch of the two axes. Central differences in
        # the interior, one-sided at the edges. Constant on the original grid.
        dr, dc = np.gradient(target, axis=(0, 1))
        pitch = np.minimum(np.linalg.norm(dr, axis=2), np.linalg.norm(dc, axis=2))
        errors = np.linalg.norm(centers - target, axis=2) / pitch
        avg = float(errors.mean())
        hits = int((errors < LIMIT).sum())
        p95 = float(np.percentile(errors, 95))
    return {
        "rows": shape[0],
        "cols": shape[1],
        "same_shape": same,
        "matched": same and avg < LIMIT,
        "mean_error": avg,
        "p95": p95,
        "hits": hits,
        "review": prediction is None or bool(prediction.get("review", False)),
        "ms": round(elapsed * 1000, 3),
    }


def summary(rows, methods, cases=CASES):
    summary = {}
    for split in ("test", "audit", "combined"):
        for case in cases:
            group = [
                r
                for r in rows
                if (r["split"] == split or split == "combined") and r["case"] == case
            ]
            record = {"n": len(group), "sites": sum(r["sites"] for r in group)}
            for key in methods:
                scores = [r[key] for r in group]
                errors = [s["mean_error"] for s in scores if s["same_shape"]]
                record[key] = {
                    "same_shape": len(errors),
                    "matched": sum(s["matched"] for s in scores),
                    "mean_error_same_shape": round(mean(errors), 5) if errors else None,
                    "hits": sum(s["hits"] for s in scores),
                    "review": sum(s["review"] for s in scores),
                    "wrong_without_review": sum(
                        not s["review"] and not s["matched"] for s in scores
                    ),
                    "median_ms": round(median(s["ms"] for s in scores), 2),
                }
            if len(methods) == 2:
                record["gained"] = sum(
                    r["new"]["matched"] and not r["old"]["matched"] for r in group
                )
                record["lost"] = sum(
                    r["old"]["matched"] and not r["new"]["matched"] for r in group
                )
            summary[f"{split}/{case}"] = record
    return summary


def run(out, baseline_only, cache, *, generate=variants, cases=CASES):
    out.mkdir(parents=True, exist_ok=True)
    methods = {"old": legacy}
    if not baseline_only:
        from tools.grid_locator import locate

        methods["new"] = locate
    previous = {}
    if cache:
        previous = json.loads(cache.read_text(encoding="utf-8"))
    rows, cached = [], {}
    for split, name, photo, grid in evaluation_records():
        for case, test, target in generate(name, photo, grid):
            key = f"{split}/{name}/{case}"
            fingerprint = hashlib.sha256(test.tobytes())
            fingerprint.update(str(test.size).encode())
            fingerprint.update(np.round(target, 7).astype("<f8").tobytes())
            row = {
                "split": split,
                "id": name,
                "case": case,
                "sha256": fingerprint.hexdigest(),
                "rows": target.shape[0],
                "cols": target.shape[1],
                "sites": target.size // 2,
            }
            for method, infer in methods.items():
                if method == "old" and cache:
                    if previous[key]["sha256"] != row["sha256"]:
                        raise ValueError(
                            f"Cache mismatch for {key}. Rerun without --baseline-cache."
                        )
                    row[method] = previous[key]["old"]
                else:
                    row[method] = measure(infer, test.copy(), target)
            rows.append(row)
            cached[key] = {"sha256": row["sha256"], "old": row["old"]}
    if not cache:
        (out / "baseline.json").write_text(
            json.dumps(cached, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
    flat = []
    for row in rows:
        item = {key: value for key, value in row.items() if key not in methods}
        for method in methods:
            item.update({f"{method}_{k}": v for k, v in row[method].items()})
        flat.append(item)
    with (out / "cases.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(flat)
    results = summary(rows, methods, cases)
    (out / "summary.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print("group", "n", *methods)
    for key, entry in results.items():
        if key.startswith("combined/") or key.endswith("/original"):
            print(key, entry["n"], *(entry[method]["matched"] for method in methods))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "benchmark")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--baseline-cache", type=Path)
    args = parser.parse_args()
    run(args.out, args.baseline_only, args.baseline_cache)
