"""CPU bandit policies for selecting a grid and a supported reading at each site."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


@lru_cache(maxsize=1)
def weights():
    with Path(__file__).with_name("spot_policy.json").open(encoding="utf-8") as f:
        return {name: np.asarray(values, dtype=float) for name, values in json.load(f).items()}


def clusters(signal, noise, scale, threshold):
    """Suppress thin rules and plate rims, then group nearby grains at a fraction of the plate size."""
    short = min(signal.shape)
    cutoff = max(noise, threshold * np.percentile(signal, 99.5))
    mask = signal > cutoff
    sigma = max(1, scale * short)
    density = ndi.gaussian_filter(mask.astype(np.float32), sigma)
    labels, _ = ndi.label(density > 0.16)
    records = []
    for i, box in enumerate(ndi.find_objects(labels), 1):
        y, x = box
        a, b = sorted((y.stop - y.start, x.stop - x.start))
        if b > short * 0.42 or a < sigma or b > 2.6 * a:
            continue
        region = (labels[box] == i) & mask[box]
        yy, xx = np.nonzero(region)
        if len(xx) < max(4, a * b * 0.08):
            continue
        records.append((x.start + xx.mean(), y.start + yy.mean(), len(xx), np.sqrt(a * b)))
    points = np.array(records).reshape(-1, 4)
    if not 3 <= len(points) <= 450:
        return np.empty((0, 4))
    # Discard isolated flecks without suppressing a sparse dilution next to a solid disk.
    typical = np.percentile(points[:, 3], 72)
    return points[(points[:, 3] >= typical * 0.27) & (points[:, 3] <= typical * 1.95)]


def refine(centers, points, spacing):
    """Estimate independent row and column vectors using the assigned foreground clusters."""
    rows, cols = centers.shape[:2]
    if rows < 2 or len(points) < 5:
        return centers
    flat = centers.reshape(-1, 2)
    distance = np.linalg.norm(flat[:, None] - points[None, :, :2], axis=2)
    match = distance.argmin(axis=1)
    use = distance.min(axis=1) < 0.31 * spacing
    row, col = np.indices((rows, cols)).reshape(2, -1)
    design = np.column_stack((np.ones(len(flat)), row, col))
    if use.sum() < 5 or np.linalg.matrix_rank(design[use]) < 3:
        return centers
    fit = np.linalg.lstsq(design[use], points[match[use], :2], rcond=None)[0]
    fitted = design @ fit
    if np.max(np.linalg.norm(fitted - flat, axis=1)) > 0.32 * spacing:
        return centers
    return fitted.reshape(centers.shape)


def grid_features(centers, spacing, points, sign, shape):
    """Dimensionless alignment, support, foreground coverage and border evidence."""
    rows, cols = centers.shape[:2]
    flat = centers.reshape(-1, 2)
    d = np.linalg.norm(flat[:, None] - points[None, :, :2], axis=2) / spacing
    nearest = d.min(axis=1)
    hits = (nearest < 0.32).reshape(rows, cols)
    support = np.maximum(0, 1 - (nearest / 0.34) ** 2)
    matched = d.min(axis=0) < 0.32
    mass = np.sum(points[matched, 2]) / max(1, points[:, 2].sum())
    diameter = np.median(points[:, 3]) / spacing
    margin = np.minimum(flat, shape[::-1] - flat).min(axis=0) / spacing
    edge = np.r_[hits.mean(axis=0)[[0, -1]], hits.mean(axis=1)[[0, -1]]]
    span = np.ptp(flat, axis=0) / shape[::-1]
    return [
        1,
        sign,
        np.log1p(hits.sum()),
        hits.mean(),
        support.mean(),
        matched.mean(),
        mass,
        np.mean(nearest < 0.16),
        np.mean(edge),
        np.min(edge),
        min(1, diameter),
        abs(diameter - 0.62),
        np.mean(margin < 0.25),
        np.mean(span),
        np.min(span),
        np.mean(np.abs(margin - 0.5) < 0.16),
        float(rows == 1),
        np.mean(hits.any(axis=0)),
        np.mean(hits.any(axis=1)),
    ]


def trim_edges(centers, spacing, points):
    distance = cKDTree(points[:, :2]).query(centers)[0]
    mask = distance < spacing * 0.3
    # Dust and rim reflections can add a single outlier beyond the main block.
    keep_rows = np.flatnonzero(mask.sum(axis=1) >= max(2, mask.sum(axis=1).max() * 0.3))
    keep_cols = np.flatnonzero(mask.sum(axis=0) >= max(2, mask.sum(axis=0).max() * 0.3))
    if len(keep_rows) < 2 or len(keep_cols) < 2:
        return None
    trimmed = centers[keep_rows[0] : keep_rows[-1] + 1, keep_cols[0] : keep_cols[-1] + 1]
    return trimmed if trimmed.shape != centers.shape else None


def small_grains(signal, noise):
    """Locate small isolated highlights, including drops too sparse to form an island."""
    smooth = ndi.gaussian_filter(signal, max(1, min(signal.shape) / 160))
    high = signal - smooth
    cutoff = max(noise * 1.3, np.percentile(high, 99.8) * 0.19)
    labels, count = ndi.label(high > cutoff)
    if not count:
        return np.empty((0, 2))
    area = np.bincount(labels.ravel())
    area[0] = 0
    ids = np.flatnonzero((area >= 2) & (area < max(8, min(signal.shape) ** 2 * 0.0008)))
    if not len(ids) or len(ids) > 6000:
        return np.empty((0, 2))
    return np.asarray(ndi.center_of_mass(high, labels, ids))[:, ::-1]


def edge_options(centers, grains, spacing, shape):
    """Search beyond the last dense column for evidence from individual colonies."""
    if not len(grains):
        return
    for side in (-1, 0):
        edge = centers[:, side]
        step = edge - centers[:, -2 if side == -1 else 1]
        new = centers
        for distance in (1, 2):
            line = edge + distance * step
            if np.any(line < spacing * 0.24) or np.any(line >= shape[::-1] - spacing * 0.24):
                break
            d = np.linalg.norm(line[:, None] - grains, axis=2).min(axis=0) / spacing
            n = np.count_nonzero(d < 0.36)
            if not n or n < np.count_nonzero((d >= 0.36) & (d < 0.53)):
                break
            if side == -1:
                new = np.column_stack((new, line[:, None]))
            else:
                new = np.column_stack((line[:, None], new))
            if new.shape[1] <= 32 and new.shape[0] * new.shape[1] <= 384:
                yield new, n, distance


def support_features(grid, spacing, signal, threshold):
    """Sample both the proposed sites and the immediately adjacent, unclaimed lines."""
    rows, cols = grid.shape[:2]
    dx = grid[0, 1] - grid[0, 0]
    dy = grid[1, 0] - grid[0, 0] if rows > 1 else np.array([-dx[1], dx[0]])
    border = np.concatenate([grid[0] - dy, grid[-1] + dy, grid[:, 0] - dx, grid[:, -1] + dx])
    border = border[
        np.all((border > 0.3 * spacing) & (border < np.array(signal.shape[::-1]) - 0.3 * spacing), axis=1)
    ]
    sample = np.concatenate([grid.reshape(-1, 2), border])
    yy, xx = np.mgrid[-8:9, -8:9]
    steps = np.column_stack((xx.ravel(), yy.ravel())) / 17
    radius = np.linalg.norm(steps, axis=1)
    coords = np.rint(sample[:, None] + spacing * steps).astype(int)
    x, y = np.clip(coords, 0, np.array(signal.shape[::-1]) - 1).T
    intensity = signal[y, x].T
    baseline = np.median(intensity[:, radius > 0.42], axis=1)
    inside = intensity[:, radius <= 0.35] - baseline[:, None]
    mass = np.mean(inside > threshold, axis=1)
    occupied = mass[: rows * cols].reshape(rows, cols)
    missed = mass[rows * cols :]
    lines = np.r_[occupied.mean(axis=0)[[0, -1]], occupied.mean(axis=1)[[0, -1]]]
    return [
        np.log1p(occupied.sum()),
        (occupied > 0.05).mean(),
        (occupied > 0.005).mean(),
        np.log1p(missed.sum()),
        np.sum(missed > 0.08),
        np.sum(missed > 0.015),
        np.mean(lines),
        np.min(lines),
        np.std(lines),
        np.min((occupied > 0.01).mean(axis=0)),
        np.min((occupied > 0.01).mean(axis=1)),
        np.log1p(np.maximum(0, missed - 0.16).sum()),
        np.sum(missed > 0.25),
        np.sum(occupied > 0.15) ** 0.5,
        np.sum(occupied > 0.3) ** 0.5,
    ]


def proposals(residual, noise, lattice, islands, *, augment=False):
    shape = np.array(residual.shape)
    for sign in (1, -1):
        signal = sign * residual
        grains = small_grains(signal, noise)
        threshold = max(noise, np.percentile(signal, 99.5) * 0.28)
        for method in range(4):
            if method == 0:
                points = islands(signal, noise)
            elif method == 3:
                band = signal - ndi.gaussian_filter(signal, min(shape) * 0.028)
                points = clusters(band, noise, 0.0065, 0.19)
                if len(points):
                    points = points[points[:, 3] >= 0.46 * np.percentile(points[:, 3], 75)]
            else:
                scale, cutoff = ((0.012, 0.36), (0.006, 0.23))[method - 1]
                points = clusters(signal, noise, scale, cutoff)
            if len(points) < 3 or len(points) > 450:
                continue
            fit = lattice(points, shape)
            if fit is None:
                continue
            _, centers, spacing = fit
            if method:
                centers = refine(centers, points, spacing)
            rows, cols = centers.shape[:2]
            options = [(centers, 0, 0)]
            options.extend(edge_options(centers, grains, spacing, shape))
            if rows > 1:
                for extended, count, depth in edge_options(centers.swapaxes(0, 1), grains, spacing, shape):
                    options.append((extended.swapaxes(0, 1), count, depth))
            trimmed = trim_edges(centers, spacing, points)
            if trimmed is not None:
                options.append((trimmed, 0, -2))
            # A cropped rectangular panel may include faint or blank edge slots.
            if rows > 1:
                pitch = np.linalg.norm([centers[1, 0] - centers[0, 0], centers[0, 1] - centers[0, 0]], axis=1)
                counts = np.rint(shape / pitch).astype(int)
                if (
                    np.all(counts >= [max(2, rows - 1), max(2, cols - 1)])
                    and np.all(counts <= [rows + 1, cols + 2])
                    and counts.max() <= 32
                    and counts.prod() <= 384
                ):
                    y, x = np.indices(counts)
                    crop = (np.stack((x, y), axis=-1) + 0.5) * (shape / counts)[::-1]
                    options.append((crop, 0, -1))
            if augment:
                # Hard negatives for training: a compact subarray may omit real outer rows.
                if rows > 2:
                    options.extend([(centers[:-1], 0, 0), (centers[1:], 0, 0)])
                if cols > 2:
                    options.extend([(centers[:, :-1], 0, 0), (centers[:, 1:], 0, 0)])
            for grid, n, extension in options:
                if not np.all((grid >= 0) & (grid < shape[::-1])):
                    continue
                features = grid_features(grid, spacing, points, sign, shape)
                if features[2] < np.log(4) or features[5] < 0.35:
                    continue
                coverage = 0
                if len(grains):
                    dist = cKDTree(grid.reshape(-1, 2)).query(grains)[0]
                    coverage = np.mean(dist < spacing * 0.40)
                features += [
                    float(method == 0),
                    float(method == 1),
                    float(extension == -1),
                    float(extension > 0),
                    np.log1p(n),
                    coverage,
                    min(1, n / rows),
                    float(method == 3),
                    float(extension == -2),
                ]
                features += support_features(grid, spacing, signal, threshold)
                yield np.array(features), grid, spacing, sign


def complete_grid(grid, spacing, signal, noise):
    """Recover lines which were too large or too sparse to enter the candidate generators."""
    contrast = max(2 * noise, np.percentile(signal, 99.8) * 0.55)
    r = max(4, round(0.45 * spacing))

    def strong(line, *, clusters_only=False):
        if np.any(line < r) or np.any(line >= np.array(signal.shape[::-1]) - r):
            return False
        # Require several broad centered patches, or a compact high-contrast island
        # on an otherwise clean extension. A plate rim crosses the outer annulus.
        full, dots, crossed, clusters = 0, 0, 0, 0
        for x, y in line:
            yy, xx = np.ogrid[int(y) - r : int(y) + r + 1, int(x) - r : int(x) + r + 1]
            radius = np.hypot(xx - x, yy - y) / r
            patch = signal[yy, xx]
            mask = (patch - np.median(patch[radius > 0.85])) > contrast
            full += np.mean(mask[radius < 0.52]) > 0.52
            crossed += np.count_nonzero(mask & (radius > 0.82)) >= max(4, r // 2)
            # Separated disks in several cells can support two successive rows,
            # even when part of a row is blank. A rule has too few components.
            components, _ = ndi.label(mask & (radius < 0.74))
            areas = np.bincount(components.ravel())[1:]
            clusters += np.count_nonzero(areas >= 4) >= 3
            interior = mask & (radius <= 0.82)
            if 4 <= interior.sum() <= 0.12 * r * r and (interior & (radius < 0.47)).any():
                py, px = np.nonzero(interior)
                dots += max(np.ptp(py), np.ptp(px)) < 0.36 * r
        if clusters >= max(3, len(line) * 0.35):
            return True
        return not clusters_only and (full >= max(2, len(line) * 0.45) or (dots > 0 and not crossed))

    for axis in (0, 1):
        lines = grid.swapaxes(0, axis)
        if len(lines) < 2:
            continue
        step = lines[1] - lines[0]
        for side in (0, -1):
            for offset in (1, 2):
                if len(lines) >= 32 or (len(lines) + 1) * lines.shape[1] > 384:
                    break
                line = lines[side] + (step if side else -step)
                if not strong(line, clusters_only=offset > 1):
                    break
                lines = np.concatenate((lines, [line]) if side else ([line], lines))
        grid = lines.swapaxes(0, axis)
    return grid


def cell_actions(image, center, radius, sign, noise, original):
    """Candidate readings with their visual evidence. Each count must have visible centers."""
    x, y = center
    h, w = image.shape
    r = max(4, int(radius))
    left, right = max(0, int(x) - r), min(w, int(x) + r + 1)
    top, bottom = max(0, int(y) - r), min(h, int(y) + r + 1)
    yy, xx = np.ogrid[top:bottom, left:right]
    distance = np.hypot(xx - x, yy - y) / r
    patch = image[top:bottom, left:right].astype(np.float32) * sign
    rim = patch[(distance > 0.87) & (distance <= 1)]
    if len(rim) < r or min(x, w - 1 - x, y, h - 1 - y) < 0.76 * r:
        return None
    delta = patch - np.median(rim)
    mad = np.median(np.abs(rim - np.median(rim)))
    floor = max(noise, mad * 4.2)
    inner = delta[distance < 0.85]
    peak = max(0.0, np.percentile(inner, 99.6))
    cutoff = max(floor, 0.42 * peak)
    mask = (delta > cutoff) & (distance < 0.94)
    # Depth suppresses single-pixel rules. Rounded local maxima can survive narrow bridges.
    depth = ndi.distance_transform_edt(mask)
    smooth = ndi.gaussian_filter(depth, max(0.55, 0.013 * r))
    window = max(1, round(0.048 * r)) * 2 + 1
    minima = max(1.35, 0.034 * r)
    peaks = (
        (smooth == ndi.maximum_filter(smooth, window))
        & (depth >= minima)
        & (delta > max(cutoff, peak * 0.52))
        & (distance < 0.88)
    )
    labels, n = ndi.label(peaks, structure=np.ones((3, 3)))
    centers = np.asarray(ndi.maximum_position(smooth, labels, np.arange(1, n + 1)), dtype=int).reshape(-1, 2)
    if n:
        depths = depth[tuple(centers.T)]
        # A highlight on a long rim stays bright on both sides of the peak.
        # Test antipodal samples at the measured radius, including curved borders.
        theta = np.arange(24) * np.pi / 12
        offset = np.column_stack((np.sin(theta), np.cos(theta)))

        def sample(scale):
            coords = centers[:, None, :] + scale * depths[:, None, None] * offset
            return ndi.map_coordinates(delta, coords.transpose(2, 0, 1), order=1)

        ring = sample(1.6)
        shoulder = np.minimum(ring[:, :12], ring[:, 12:]).max(axis=1)
        strength = delta[tuple(centers.T)]
        drop = np.mean(sample(0.66) - sample(1.37), axis=1) / strength
        on_ridge = (shoulder > 0.75 * strength) & (drop < 0.63)
        narrow = depths < max(minima, 0.55 * np.median(depths))
        centers = centers[~(narrow | on_ridge)]
    marks = [[round(float((left + px) / w), 6), round(float((top + py) / h), 6)] for py, px in centers]
    area = np.pi * r**2
    fraction = mask.sum() / area
    components, _ = ndi.label(mask)
    areas = np.bincount(components.ravel())[1:]
    largest = areas.max(initial=0) / area
    total = (areas >= max(3, area * 0.00055)).sum()
    n = len(marks)
    primary = original["count"] or 0
    # Width of the dominant object and agreement between independent peak detectors.
    evidence = np.array(
        [
            1.0,
            original["state"] == "empty",
            original["state"] == "review",
            original["state"] == "confluent",
            primary > 0,
            n > 0,
            n == primary,
            np.log1p(primary),
            np.log1p(n),
            np.log1p(total),
            abs(n - primary) / max(1, n, primary),
            min(2, peak / floor / 5),
            min(2, mad / noise),
            fraction,
            np.sqrt(fraction),
            largest,
            largest / max(fraction, 1e-6),
            depth.max() / r,
            (depth > 0.14 * r).sum() / area,
            min(1.0, np.median(inner) / max(peak, 1)),
            min(1.0, (mask & (distance > 0.8)).sum() / max(mask.sum(), 1)),
            min(1.0, (delta[mask].mean() if mask.any() else 0.0) / max(1, peak)),
            min(1.0, fraction / max(n, 1) * 25),
            n > 35,
            min(1.0, peak / 48),
            min(1.0, n / 25),
            min(1.0, total / 25),
        ]
    )
    readings = [
        ("review", []),
        ("empty", []),
        ("confluent", []),
        ("counted", original["marks"]),
        ("counted", marks),
    ]
    # Never turn a clipped or unresolved mass into an arbitrary large count.
    solid = largest > 0.22 and np.median(inner) > 0.5 * peak
    resolved = 0 < n <= 100 and depth.max() < 0.31 * r and largest < 0.105
    # Require extra evidence for weak edge flecks after a failed contour fit.
    if (
        original["state"] == "review"
        and n
        and peak <= 2.5 * floor
        and np.all(np.linalg.norm(centers - [y - top, x - left], axis=1) > 0.55 * r)
    ):
        resolved = False
    # A flat disk can create several curvature maxima around its rim. Consolidate
    # only when the thick centers cover every contour mark and all separate
    # components are accounted for. True adjacent summits need their own marks.
    if resolved and 0 < n < primary and n >= total:
        pts = np.rint(np.asarray(original["marks"]) * [w, h] - [left, top]).astype(int)[:, ::-1]
        heights = depth[tuple(pts.T)]
        radii = depth[tuple(centers.T)]
        distances, nearest = cKDTree(centers).query(pts)
        covered = (distances <= 1.5 * radii[nearest]).all() and len(np.unique(nearest)) == n
        if covered and radii.min() >= 2 and np.mean(heights < 0.8 * radii[nearest]) >= 0.25:
            readings[3] = "counted", marks
    # Keep the original contour action when the thickness map has merged local maxima.
    resolved = resolved and n > primary
    weak = peak < 1.65 * floor and np.max(inner) < max(16, 2.5 * noise)
    valid = [
        True,
        not solid,
        solid or original["state"] == "confluent",
        primary > 0 and not weak,
        resolved and not weak,
    ]
    features = np.kron(np.eye(len(readings)), evidence)
    return features[valid], [reading for reading, ok in zip(readings, valid) if ok]


def classify(image, center, radius, sign, noise, original):
    actions = cell_actions(image, center, radius, sign, noise, original)
    if actions is None:
        return original
    features, readings = actions
    selected = np.argmax(features @ weights()["cell"])
    state, marks = readings[selected]
    return dict(original, state=state, count=len(marks) or None, marks=marks)
