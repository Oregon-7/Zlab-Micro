"""Replay 72 synthetic unruled grids with python grid_training/spacing_check.py.

The CSV stores per-case measurements of bcde3f7 (base) and the frozen spacing
detector (new). Only the current detector runs. A failed case without an overall
review flag is a silent error. A missing result always requires review.

The lock uses raw RGB pixels rendered with Pillow 13.0.0 (FreeType 2.14.3),
NumPy 2.5.5 and Python 3.12. Letter rasterization can differ across builds.
"""

import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

if __package__:
    from . import benchmark
else:
    import benchmark

from tools import grid_locator
from tools.grid_boxes import square_tiles

SEED = 1362395147
TABLE = Path(__file__).with_name("results") / "spacing.csv"
SCENES = ("frame", "text", "frametext")


def rotate(image, ink, target, angle, background):
    """Apply the frozen four-corner transform to pixels, text and centers together."""
    w, h = image.size
    a = np.deg2rad(angle)
    rotation = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    dst = (src - src.mean(0)) @ rotation + src.mean(0)
    system = []
    for (x, y), (u, v) in zip(src, dst, strict=True):
        system.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        system.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    matrix = np.append(np.linalg.solve(system, dst.ravel()), 1).reshape(3, 3)
    mapped = target @ matrix[:, :2].T + matrix[:, 2]
    inverse = np.linalg.inv(matrix)
    coeffs = (inverse / inverse[2, 2]).ravel()[:8]
    args = (image.size, Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BILINEAR)
    return (
        image.transform(*args, fillcolor=background),
        ink.transform(*args),
        mapped[..., :2] / mapped[..., 2:],
    )


def generate(index):
    """The two disjoint cohorts have 12 frames, 12 labeled and 12 combined cases each."""
    rng = np.random.default_rng([SEED, index])
    rows, cols = map(int, rng.integers(3, 11, size=2))
    step = rng.uniform(46, 85)
    sx, sy = step * rng.uniform(0.90, 1.10, size=2)
    mx, my = step * rng.uniform(0.56, 1.25, size=2)
    w, h = round(2 * mx + cols * sx), round(2 * my + rows * sy)
    radius = step * rng.uniform(0.08, 0.30)
    angle = rng.uniform(-7, 7)
    fraction = rng.uniform(0.04, 0.32)
    invert = rng.integers(2)
    base = int(rng.integers(28, 102))
    image = Image.new("L", (w, h), base)
    ink = Image.new("L", image.size)
    draw = ImageDraw.Draw(image)
    y, x = np.indices((rows, cols))
    target = np.stack([mx + (x + 0.5) * sx, my + (y + 0.5) * sy], -1)
    inside = (y > 0) & (y < rows - 1) & (x > 0) & (x < cols - 1)
    gaps = inside & (rng.random(inside.shape) < fraction)
    irregular = index >= 36
    if irregular:
        target += rng.uniform(-0.042, 0.042, target.shape) * [sx, sy]
    for u, v in target[~gaps]:
        r = radius * rng.uniform(0.78, 1.22)
        delta = rng.uniform(-0.105, 0.105) if irregular else 0
        rx, ry = r * (1 + delta), r * (1 - delta)
        box = [round(u - rx), round(v - ry), round(u + rx) - 1, round(v + ry) - 1]
        draw.ellipse(box, fill=int(rng.integers(154, 226)))
    if irregular:
        pixels = np.array(image, dtype=np.float32)
        mask = pixels != base
        pixels[mask] += rng.normal(0, 12, mask.sum())
        image = Image.fromarray(np.uint8(np.clip(pixels, 0, 255)))
        draw = ImageDraw.Draw(image)
    scene = SCENES[index % 3]
    if "frame" in scene:
        fg = int(rng.integers(134, 241))
        draw.rounded_rectangle(
            [7, 7, w - 8, h - 8],
            radius=round(0.66 * step),
            outline=fg,
            width=int(rng.integers(2, 6)),
        )
        draw.rounded_rectangle(
            [15, 15, w - 16, h - 16],
            radius=round(0.42 * step),
            outline=(fg + base) // 2,
            width=2,
        )
    if "text" in scene:
        font = ImageFont.load_default(round(0.27 * step))
        labels = ImageDraw.Draw(ink)
        for j in range(cols):
            labels.text(
                (target[0, j, 0], 0.6 * my),
                str(j + 1),
                255,
                font=font,
                anchor="mm",
                stroke_width=1,
            )
        for i in range(rows):
            labels.text(
                (0.57 * mx, target[i, 0, 1]),
                chr(65 + i),
                255,
                font=font,
                anchor="mm",
                stroke_width=1,
            )
        labels.text((w - mx, h - 0.56 * my), "ID 841", 255, font=font, anchor="rm")
        image.paste(int(rng.integers(176, 251)), mask=ink)
    image, ink, target = rotate(image, ink, target, angle, base)
    image = image.filter(ImageFilter.GaussianBlur(0.64))
    if invert:
        image = ImageOps.invert(image)
    noisy = np.asarray(image) + rng.normal(0, 2, (h, w))
    photo = Image.fromarray(np.uint8(np.clip(noisy, 0, 255))).convert("RGB")
    return photo, target, gaps, np.asarray(ink) > 0


def geometry_hash(target, gaps, ink):
    # Ignore floating point differences in the least significant coordinate bits.
    digest = sha256(np.round(target, 7).astype("<f8").tobytes())
    digest.update(gaps.tobytes())
    digest.update(ink.tobytes())
    return digest.hexdigest()


def evaluate(photo, target, gaps, ink):
    prediction = grid_locator.locate(photo)
    result = benchmark.measure(lambda _: prediction, photo, target)
    actual = f"{result['rows']}x{result['cols']}" if prediction is not None else "none"
    covered = empty = inferred = letters = 0
    if prediction is not None:
        tiles = square_tiles(
            prediction["centers"], photo.size, prediction.get("grid_nodes")
        )
        for k, entry in enumerate(tiles):
            left, top, right, bottom = entry["box"]
            letters += int(ink[top:bottom, left:right].any())
            if result["same_shape"]:
                ij = divmod(k, target.shape[1])
                x, y = target[ij]
                hit = left <= x < right and top <= y < bottom
                covered += int(hit)
                empty += int(gaps[ij] and hit)
                inferred += int(gaps[ij] and prediction["inferred"][ij])
    return {
        "layout": actual,
        "matched": int(result["matched"]),
        "review": int(result["review"]),
        "hits": result["hits"],
        "covered": covered,
        "gaps_covered": empty,
        "gaps_inferred": inferred,
        "ink_boxes": letters,
    }


def report(label, records):
    base = sum(int(row["base_matched"]) for row, _ in records)
    current = sum(r["matched"] for _, r in records)
    gains = sum(int(row["base_matched"]) == 0 and r["matched"] for row, r in records)
    silent = sum(row["base_matched"] == row["base_review"] == "0" for row, _ in records)
    failures = sum(not r["matched"] and not r["review"] for _, r in records)
    print(
        f"{label:12} matched {base} -> {current} / {len(records)}, gains {gains}, losses {base + gains - current}, silent errors {silent} -> {failures}"
    )


def main():
    with TABLE.open(encoding="utf-8-sig", newline="") as stream:
        cases = list(csv.DictReader(stream))
    if [row["id"] for row in cases] != [str(i) for i in range(72)]:
        raise ValueError("Expected frozen cases 0 through 71 in order.")
    records, changed = [], []
    for i, row in enumerate(cases):
        photo, target, gaps, ink = generate(i)
        if sha256(photo.tobytes()).hexdigest() != row["rgb_sha256"]:
            raise ValueError(
                f"Case {i}: RGB pixels differ. Check Pillow 13.0.0, FreeType and NumPy 2.5.5."
            )
        rows, cols = gaps.shape
        if (
            row["cohort"] != ("circles" if i < 36 else "ellipses")
            or row["scene"] != SCENES[i % 3]
            or row["expected"] != f"{rows}x{cols}"
            or int(row["sites"]) != rows * cols
            or int(row["gaps"]) != gaps.sum()
            or geometry_hash(target, gaps, ink) != row["geometry_sha256"]
        ):
            raise ValueError(f"Case {i}: reference geometry or text mask differs.")
        result = evaluate(photo, target, gaps, ink)
        records.append((row, result))
        for field, value in result.items():
            expected = row["new_" + field]
            if str(value) != expected:
                changed.append(f"case {i} {field}: {expected} -> {value}")
    print("bcde3f7 (stored) -> current detector")
    report("all", records)
    report("circles", records[:36])
    report("ellipses", records[36:])
    for j, scene in enumerate(SCENES):
        report(scene, records[j::3])
    print(
        f"Reference centers {sum(int(row['sites']) for row in cases)}, interior gaps {sum(int(row['gaps']) for row in cases)}"
    )
    for field in ("hits", "covered", "gaps_covered", "gaps_inferred", "ink_boxes"):
        print(
            f"{field} {sum(int(row['base_' + field]) for row, _ in records)} -> {sum(r[field] for _, r in records)}"
        )
    if changed:
        raise SystemExit(
            "Differences from recorded new results:\n" + "\n".join(changed)
        )
    print("All 72 input checks and recorded geometry results match.")


if __name__ == "__main__":
    main()
