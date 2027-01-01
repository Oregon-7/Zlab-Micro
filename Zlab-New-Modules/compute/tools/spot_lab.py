"""Dilution spot arrays. Coordinates refer to the EXIF-oriented photograph, in fractions of its size."""

import base64
import io
import math
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from scipy.signal import find_peaks

from tools import spot_policy


def background(image, scale):
    """Estimate uneven lighting at low resolution, without allocating a large convolution kernel."""
    small = Image.fromarray(image).resize(
        (max(4, image.shape[1] // 8), max(4, image.shape[0] // 8)), Image.Resampling.BOX
    )
    smooth = ndi.gaussian_filter(np.asarray(small, dtype=np.float32), max(1, scale / 8))
    return np.asarray(
        Image.fromarray(smooth).resize((image.shape[1], image.shape[0]), Image.Resampling.BILINEAR)
    )


def foreground(image):
    short = min(image.shape)
    residual = image - background(image, short / 18)
    noise = np.median(np.abs(np.diff(image.astype(float), axis=1))) * 1.05
    return residual, max(4.0, 4 * noise)


def islands(residual, floor):
    """Give a cluster of small colonies and a confluent spot one vote each when fitting the lattice."""
    short = min(residual.shape)
    threshold = max(floor, np.percentile(residual, 98.5) * 0.19)
    mask = residual > threshold
    radius = max(2, round(short / 95))
    density = ndi.gaussian_filter(mask.astype(np.float32), radius)
    grouped = ndi.maximum_filter(density, size=max(3, round(short / 33))) > max(
        0.055, min(0.16, np.percentile(density, 98) * 0.24)
    )
    labels, _ = ndi.label(grouped)
    points = []
    for n, box in enumerate(ndi.find_objects(labels), 1):
        if box is None:
            continue
        ys, xs = box
        h, w = ys.stop - ys.start, xs.stop - xs.start
        if max(w, h) > short * 0.38 or max(w, h) > 3.3 * min(w, h):
            continue
        patch = (labels[box] == n) & mask[box]
        yy, xx = np.nonzero(patch)
        if len(xx) < max(4, short * 0.009) or np.mean(residual[box][patch]) < floor * 1.25:
            continue
        points.append((xs.start + xx.mean(), ys.start + yy.mean(), len(xx), max(w, h)))
    return np.array(points, dtype=float).reshape(-1, 4)


def axis_levels(values, diameter, short):
    """Find occupied levels, fill internal gaps and reject isolated off-lattice features."""
    lo = math.floor(values.min()) - 3
    coords = np.rint(values - lo).astype(int)
    width = max(2.0, diameter * 0.24, short / 150)
    profile = ndi.gaussian_filter1d(
        np.bincount(coords, minlength=coords.max() + round(5 * width) + 5).astype(float), width
    )
    padded = np.pad(profile, (1, 1))
    peaks = find_peaks(padded, distance=max(3, round(diameter * 0.72)), height=profile.max() * 0.12)[0] - 1
    levels = [np.median(values[np.abs(values - (p + lo)) < 2.6 * width]) for p in peaks]
    levels = np.array([v for v in levels if np.isfinite(v)])
    if not len(levels):
        return np.array([np.median(values)]), 0.0
    if len(levels) == 1:
        return levels, 0.0
    best = None
    # Adjacent observed levels may be separated by a missing row or column.
    for gap in np.diff(levels):
        for divisor in (1, 2, 3):
            step = gap / divisor
            if step < max(7, diameter * 0.88):
                continue
            for origin in levels:
                idx = np.rint((values - origin) / step).astype(int)
                err = np.abs(values - origin - idx * step)
                keep = err < min(step * 0.28, max(3 * width, step * 0.13))
                used = np.unique(idx[keep])
                if len(used) < 2 or used[-1] - used[0] >= 32:
                    continue
                gaps = used[-1] - used[0] + 1 - len(used)
                score = np.sum(np.maximum(0, 1 - (err[keep] / (step * 0.35)) ** 2)) - gaps * 1.2
                if best is None or score > best[0]:
                    best = score, idx[keep], values[keep]
    if best is None:
        return np.array([np.median(values)]), 0.0
    _, idx, pos = best
    pitch, start = np.polyfit(idx, pos, 1)
    return start + pitch * np.arange(idx.min(), idx.max() + 1), pitch


def lattice(points, shape):
    if len(points) < 3 or len(points) > 450:
        return None
    xy = points[:, :2]
    diameter = max(5.0, np.median(points[:, 3]))
    # Adjacent rows and columns provide independent estimates of the same small rotation.
    angles = []
    for i, center in enumerate(xy):
        delta = xy[i + 1 :] - center
        distance = np.linalg.norm(delta, axis=1)
        nearby = delta[(distance > diameter * 0.94) & (distance < max(diameter * 4.4, min(shape) * 0.27))]
        angle = (np.degrees(np.arctan2(nearby[:, 1], nearby[:, 0])) + 45) % 90 - 45
        angles.extend(angle[np.abs(angle) <= 20])
    tilt = 0.0
    if angles:
        bins = np.arange(-21.0, 22.0)
        votes = ndi.gaussian_filter1d(np.histogram(angles, bins)[0].astype(float), 1.3)
        peak = bins[votes.argmax()] + 0.5
        tilt = np.median([a for a in angles if abs(a - peak) < 3.5])
    a = np.radians(tilt)
    u = np.array([np.cos(a), np.sin(a)])
    v = np.array([-np.sin(a), np.cos(a)])
    xs, dx = axis_levels(xy @ u, diameter, min(shape))
    ys, dy = axis_levels(xy @ v, diameter, min(shape))
    if len(xs) < 2 or len(xs) * len(ys) > 384:
        return None
    span = min(dx, dy or dx)
    errors = np.hypot(abs((xy @ u)[:, None] - xs).min(axis=1), abs((xy @ v)[:, None] - ys).min(axis=1))
    close = errors < span * 0.32
    slots = set(
        zip(abs((xy @ u)[close, None] - xs).argmin(axis=1), abs((xy @ v)[close, None] - ys).argmin(axis=1))
    )
    if len(slots) < 3 or np.count_nonzero(close) < 0.55 * len(points):
        return None
    score = (len(slots) - 0.35 * (~close).sum()) * math.sqrt(len(slots) / (len(xs) * len(ys)))
    # Strong, compact foreground generally aligns better than inverse-contrast halos.
    score *= np.sqrt(np.median(points[close, 2] / points[close, 3] ** 2))
    centers = xs[None, :, None] * u + ys[:, None, None] * v
    return score, centers, span


def colony_coverage(component, centers, radii, core_pixels=None):
    """Measure how much foreground the proposed colonies explain, including their bright summits."""
    seeds = np.zeros_like(component)
    seeds[tuple(centers.T)] = True
    reach = np.zeros(component.shape, dtype=np.float32)
    reach[tuple(centers.T)] = radii
    distance, nearest = ndi.distance_transform_edt(~seeds, return_indices=True)
    relative = distance / reach[tuple(nearest)]
    fraction = np.mean(relative[component] <= 1)
    matches = fraction >= 0.90 and np.max(relative[component]) <= 1.8
    if core_pixels is not None and np.any(relative[core_pixels] > 0.8):
        matches = False
    return fraction, matches


def rounded_peaks(signal, depth, sigma, threshold):
    # Scale the Gaussian derivatives to the observed thickness. A rounded intensity maximum
    # bends down along both axes; a rim or a ridge usually bends down along only one.
    xx = ndi.gaussian_filter(signal, sigma, order=(0, 2))
    yy = ndi.gaussian_filter(signal, sigma, order=(2, 0))
    xy = ndi.gaussian_filter(signal, sigma, order=(1, 1))
    mean = -(xx + yy) / 2
    spread = np.hypot((xx - yy) / 2, xy)
    response = 2 * mean * sigma**2
    window = 2 * max(1, round(1.35 * sigma)) + 1
    peaks = (
        (response == ndi.maximum_filter(response, size=window))
        & (response > threshold)
        & (mean - spread > 0.13 * (mean + spread))
        & (depth >= max(1.35, 0.30 * depth.max()))
    )
    labels, n = ndi.label(peaks, structure=np.ones((3, 3)))
    return np.asarray(ndi.maximum_position(response, labels, np.arange(1, n + 1)), dtype=int).reshape(-1, 2)


def resolve_colonies(signal, component, radius, noise):
    """Return centers in (y, x) order, or an unresolved component's state."""
    pixels = np.argwhere(component)
    area = len(pixels)
    depth = ndi.distance_transform_edt(np.pad(component, 1))[1:-1, 1:-1]
    deepest = depth.max()
    broad = area > 0.135 * np.pi * radius**2
    height, width = np.ptp(pixels, axis=0) + 1
    lobed = area > 1.45 * np.pi * (deepest + 0.35) ** 2
    stretched = max(height, width) > 1.5 * min(height, width)
    values = signal[component]
    peak = np.percentile(values, 98)
    flat = np.median(values) >= 0.90 * peak
    sigma = max(0.70, 0.23 * np.percentile(depth[component], 85))
    smooth = ndi.gaussian_filter(signal, sigma)
    summits = component & (smooth == ndi.maximum_filter(smooth, 3)) & (smooth >= 0.55 * peak)
    several = ndi.label(summits, structure=np.ones((3, 3)))[1] > 1
    if not (broad or lobed or stretched or several):
        return "counted", [pixels.mean(axis=0)]

    partial_cluster = False
    if not flat:
        centers = rounded_peaks(signal, depth, sigma, max(1.3 * noise, 0.10 * peak))
        if len(centers):
            depths = depth[tuple(centers.T)]
            reach = np.minimum(1.45 * depths + 0.45, 3.5 * sigma + 0.8)
            fraction, matches = colony_coverage(component, centers, reach, summits)
            if matches:
                return "counted", centers
            partial_cluster = len(centers) > 1 and fraction >= 0.40
            # A single graded dome can be wider than the usual colony. Check that its
            # intensity rises from the whole boundary to the core, not just at one speck.
            if len(centers) == 1 and not (several or lobed or stretched) and depths[0] >= 0.75 * deepest:
                core = signal[depth >= 0.65 * deepest]
                shell = signal[component & (depth <= 0.40 * deepest)]
                if len(shell) and np.median(core) - np.median(shell) > max(2 * noise, 0.23 * peak):
                    return "counted", centers

    # Flat-topped colonies can touch without an intensity valley. Count separate thick
    # interiors only when they have a narrow neck and together cover the component.
    interiors, n = ndi.label(depth > 0.85 * deepest, structure=np.ones((3, 3)))
    if n > 1:
        centers = np.rint(ndi.center_of_mass(depth, interiors, np.arange(1, n + 1))).astype(int)
        depths = depth[tuple(centers.T)]
        inside = np.array_equal(interiors[tuple(centers.T)], np.arange(1, n + 1))
        if inside and colony_coverage(component, centers, 1.20 * depths + 0.5)[1]:
            return "counted", centers

    if broad and deepest >= 0.33 * radius and not (stretched or lobed or partial_cluster or n > 1):
        return "confluent", []
    if not (broad or stretched or lobed) and (flat or not several):
        return "counted", [pixels.mean(axis=0)]
    return "review", []


def inspect_spot(image, center, radius, sign, noise):
    x, y = center
    h, w = image.shape
    r = max(4, int(radius))
    left, right = max(0, int(x) - r), min(w, int(x) + r + 1)
    top, bottom = max(0, int(y) - r), min(h, int(y) + r + 1)
    patch = image[top:bottom, left:right].astype(np.float32) * sign
    yy, xx = np.ogrid[top:bottom, left:right]
    dist = np.hypot(xx - x, yy - y) / r
    rim = patch[(dist > 0.87) & (dist <= 1)]
    item = {
        "x": round(x / w, 6),
        "y": round(y / h, 6),
        "rx": round(r / w, 6),
        "ry": round(r / h, 6),
        "state": "review",
        "count": None,
        "marks": [],
    }
    if len(rim) < r or min(x, w - 1 - x, y, h - 1 - y) < 0.76 * r:
        return item
    bg = np.median(rim)
    delta = patch - bg
    cutoff = max(noise, 4.2 * np.median(np.abs(rim - bg)), np.percentile(delta[dist < 0.87], 97) * 0.35)
    mask = (delta > cutoff) & (dist <= 0.90)
    labels, _ = ndi.label(mask, structure=np.ones((3, 3)))
    objects = ndi.find_objects(labels)
    min_area = max(3, np.pi * r * r * 0.00055)
    marks, states = [], []
    for i, box in enumerate(objects, 1):
        if box is None:
            continue
        py, px = np.nonzero(labels[box] == i)
        area = len(px)
        if area < min_area:
            continue
        height, width = np.ptp(py) + 1, np.ptp(px) + 1
        local_y, local_x = py + box[0].start, px + box[1].start
        if np.min(dist[local_y, local_x]) > 0.81:
            continue
        halo = max(3, math.ceil(min(width, height) * 0.4))
        region = tuple(
            slice(max(0, s.start - halo), min(limit, s.stop + halo)) for s, limit in zip(box, delta.shape)
        )
        state, centers = resolve_colonies(delta[region], labels[region] == i, r, noise)
        if state == "counted" and np.max(dist[local_y, local_x]) > 0.89:
            state = "review"  # A clipped contour could also belong to the adjacent spot.
        states.append(state)
        for cy, cx in centers:
            marks.append(
                [round((left + region[1].start + cx) / w, 6), round((top + region[0].start + cy) / h, 6)]
            )
    if not states:
        item["state"] = "review" if np.median(delta[dist < 0.58]) > max(4, noise * 0.8) else "empty"
    elif states == ["confluent"]:
        item["state"] = "confluent"
    elif all(state == "counted" for state in states):
        item.update(state="counted", count=len(marks), marks=marks)
    return item


def manual_grid(layout, size):
    rows, cols = layout["rows"], layout["cols"]
    if (
        type(rows) is not int
        or type(cols) is not int
        or not (1 <= rows <= 32 and 2 <= cols <= 32 and rows * cols <= 384)
    ):
        raise ValueError("请检查阵列行列数")
    anchors = np.asarray(layout["anchors"], dtype=float)
    if anchors.shape != (3, 2) or not np.all((anchors >= 0) & (anchors <= 1)):
        raise ValueError("请在照片内标出阵列端点")
    first, last_col, last_row = anchors * size
    dx = (last_col - first) / (cols - 1)
    dy = (last_row - first) / max(1, rows - 1)
    if dx[0] <= 0 or (
        rows > 1
        and (
            dy[1] <= 0 or abs(dx[0] * dy[1] - dx[1] * dy[0]) < 0.45 * np.linalg.norm(dx) * np.linalg.norm(dy)
        )
    ):
        raise ValueError("请按左上、右上、左下的顺序标出点中心")
    spacing = min(np.linalg.norm(dx), np.linalg.norm(dy) if rows > 1 else np.linalg.norm(dx))
    centers = first + np.arange(rows)[:, None, None] * dy + np.arange(cols)[None, :, None] * dx
    if spacing < 10 or not np.all((centers >= 0) & (centers < size)):
        raise ValueError("阵列间距过小或框选超出照片")
    return centers, spacing


def analyze_legacy(photo, layout=None):
    """Reproduce the pre-GridNet path for comparisons and old experiments."""
    return _analyze(photo, layout, legacy=True)


def analyze(photo, layout=None):
    return _analyze(photo, layout, legacy=False)


def _analyze(photo, layout, *, legacy):
    gray = np.asarray(photo.convert("L"))
    guide = photo.convert("L")
    guide.thumbnail((640, 640))
    residual, noise = foreground(np.asarray(guide))
    result = {
        "counting_version": 3,
        "model": "spot-bandit-v1",
        "rows": 0,
        "cols": 0,
        "spots": [],
        "width": photo.width,
        "height": photo.height,
    }
    detection = None
    ink = None
    if layout or not legacy:
        if layout:
            centers, spacing = manual_grid(layout, np.array(photo.size))
            spacing = np.full(centers.shape[:2], spacing)
        else:
            from tools.grid_boxes import ink_candidates, local_spacing, square_tiles
            from tools.grid_locator import MODEL, locate

            result.update(model=MODEL, grid_review=True)
            detection = locate(photo)
            if detection is None:
                return result
            centers = detection["centers"]
            spacing = local_spacing(centers)
            result["grid_review"] = detection["review"]
            if detection.get("grid_method") == "spacing":
                result.update(grid_method="spacing", pitch_px=detection["pitch_px"].tolist())
            if "grid_nodes" in detection:
                nodes = detection["grid_nodes"]
                tiles = square_tiles(centers, photo.size, nodes)
                ink = ink_candidates(gray, tiles).reshape(spacing.shape)
                result["grid_nodes"] = nodes.tolist()
                # Both the polarity probe and the inclusive inspection circle must fit.
                boxes = np.array([t["box"] for t in tiles]).reshape(*spacing.shape, 4)
                pixels = np.floor(centers)
                radius = np.minimum(pixels - boxes[..., :2], boxes[..., 2:] - 1 - pixels).min(axis=2)
                spacing = np.minimum(spacing, radius / 0.46)
        # Determine colony polarity inside selected cells, independently of plate edges and lettering.
        values = []
        for (x, y), pitch in zip(centers.reshape(-1, 2), spacing.ravel()):
            r = max(3, round(pitch * 0.4))
            yy, xx = np.ogrid[
                max(0, int(y) - r) : min(gray.shape[0], int(y) + r + 1),
                max(0, int(x) - r) : min(gray.shape[1], int(x) + r + 1),
            ]
            patch = gray[yy, xx].astype(float)
            d = np.hypot(xx - x, yy - y) / r
            inside, rim = patch[d < 0.75], patch[d > 0.9]
            if inside.size and rim.size:
                values.extend(np.percentile(inside - np.median(rim), [2, 98]))
        sign = 1 if sum(values) >= 0 else -1
    else:
        policy = spot_policy.weights()["grid"]
        candidates = spot_policy.proposals(residual, noise, lattice, islands)
        best = max(candidates, key=lambda item: item[0] @ policy, default=None)
        if best is None:
            return result
        _, centers, spacing, sign = best
        centers = spot_policy.complete_grid(centers, spacing, sign * residual, noise)
        scale = np.array(photo.size) / guide.size
        centers = centers * scale
        spacing = np.full(centers.shape[:2], spacing * min(scale))
    if not np.all((centers >= 0) & (centers < photo.size)):
        return result
    result.update(rows=centers.shape[0], cols=centers.shape[1])
    for i, row in enumerate(centers):
        for j, center in enumerate(row):
            args = gray, center, spacing[i, j] * 0.46, sign, noise
            spot = spot_policy.classify(*args, inspect_spot(*args))
            if detection is not None:
                score = float(detection["scores"][i, j])
                inferred = bool(detection["inferred"][i, j])
                spot.update(grid_score=round(score, 4), grid_inferred=inferred,
                            grid_review=inferred or score < 0.5)
                if ink is not None:
                    spot["grid_ink"] = bool(ink[i, j])
                    spot["grid_review"] |= spot["grid_ink"]
            result["spots"].append(spot)
    return result


def read_photo(data):
    with Image.open(data) as original:
        if original.width * original.height > 50_000_000 or min(original.size) < 32:
            raise ValueError("照片尺寸不适合分析")
        if getattr(original, "n_frames", 1) != 1:
            raise ValueError("请选择单张平板照片")
        oriented = ImageOps.exif_transpose(original)
        if oriented.mode.startswith("I") or oriented.mode == "F":
            values = np.asarray(oriented, dtype=np.float32)
            lo, hi = np.nanpercentile(values[::3, ::3], [0.1, 99.9])
            if not np.isfinite(lo + hi):
                raise ValueError("照片中没有可读取的灰度值")
            if hi == lo:
                lo, hi = np.nanmin(values), np.nanmax(values)
            values = (np.nan_to_num(values, nan=lo) - lo) * (255 / max(float(hi - lo), 1e-9))
            oriented = Image.fromarray(np.clip(values, 0, 255).astype(np.uint8))
        photo = oriented.convert("RGB")
        photo.thumbnail((2400, 2400), Image.Resampling.LANCZOS)
        return photo


def run(spec):
    src = spec["src"]
    sha = src["sha"]
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise ValueError("图像引用无效")
    path = Path(os.environ.get("ZLAB_STORAGE", str(Path.home() / "storage"))) / ".blobs" / sha[:2] / sha
    if path.is_file():
        data = path
    elif src.get("b64"):
        data = io.BytesIO(base64.b64decode(src["b64"], validate=True))
    else:
        return {"result": {"need_source": True}, "files": {}}
    op = spec.get("op") or "analyze"
    if op in ("figure", "bundle"):
        # the report (tools/spot_report.py): the figure on the photograph, the workbook, the table of every spot
        from tools import spot_report as SR

        try:
            photo = read_photo(data)
            files, info = {}, {}
            want = spec.get("outputs") or ["png_preview"]
            figs = [x for x in want if x in ("png", "pdf", "svg_edit", "tiff", "png_preview")]
            if figs:
                files, info = SR.plate(photo, spec, figs)
            if "xlsx" in want:
                files["xlsx"] = SR.workbook(spec, spec.get("lang") or "en")
            if "csv" in want:
                files["csv"] = SR.csv_text(spec, spec.get("lang") or "en")
            return {"result": {**info, "summary": SR.summary(spec)}, "files": files}
        except (ValueError, OSError, TypeError, KeyError, Image.DecompressionBombError) as exc:
            return {"result": {"error": str(exc) if isinstance(exc, (ValueError, KeyError)) else "无法读取照片或阵列信息"}, "files": {}}
    try:
        photo = read_photo(data)
        result = analyze(photo, spec.get("layout"))
    except (ValueError, OSError, TypeError, Image.DecompressionBombError) as exc:
        message = str(exc) if isinstance(exc, ValueError) else "无法读取照片或阵列信息"
        return {"result": {"error": message}, "files": {}}
    files = {}
    if not spec.get("layout"):
        photo.thumbnail((1440, 1440), Image.Resampling.LANCZOS)
        stream = io.BytesIO()
        photo.save(stream, "JPEG", quality=86)
        files["preview"] = stream.getvalue()
    return {"result": result, "files": files}
