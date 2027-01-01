"""Look for a printed frame independently of the GridNet point predictions."""

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def _lines(gray, polarity):
    """Vote for long, narrow ridges. Off-image votes never wrap around."""
    height, width = gray.shape
    rows = np.linspace(0, height - 1, min(height, 80)).round().astype(int)
    strip = gray[rows] * polarity
    d = max(2, round(min(gray.shape) * 0.008))
    ridge = strip[:, d:-d] - np.maximum(strip[:, : -2 * d], strip[:, 2 * d :])
    peaks = (ridge >= 10) & (ridge == ndi.maximum_filter1d(ridge, 5, axis=1))
    # Keep one vote per plateau even for saturated strokes.
    peaks[:, 1:] &= ridge[:, 1:] > ridge[:, :-1]
    if peaks.sum() < 2 * len(rows) or peaks.mean() > 0.12:
        return []
    i, j = np.nonzero(peaks)
    contrast = np.minimum(1, ridge[i, j] / 24)
    x, y = j + d + 0.5, rows[i] + 0.5 - height / 2
    # Each line is x = intercept + slope * (y - height/2).
    slopes = np.linspace(-0.20, 0.20, 2 * int(height / 12) + 1)
    votes = []
    for slope in slopes:
        index = np.floor(x - slope * y).astype(int)
        hist = np.bincount(index.clip(-1, width) + 1, contrast, minlength=width + 2)
        hist[0] = hist[-1] = 0
        votes.append(hist[:-2] + hist[1:-1] + hist[2:])
    votes = np.array(votes) / len(rows)
    score = votes.max(axis=0)
    best = np.flatnonzero((score > 0.40) & (score == ndi.maximum_filter1d(score, 13)))
    lines = []
    for k in best[np.argsort(-score[best])]:
        if any(abs(k + 0.5 - pos) < 7 for pos, _, _ in lines):
            continue
        slope = slopes[votes[:, k].argmax()]
        use = np.abs(x - slope * y - k - 0.5) <= 2
        if np.unique(i[use]).size < 0.43 * len(rows):
            continue
        design = np.column_stack((np.ones(use.sum()), y[use]))
        pos, slope = np.linalg.lstsq(design, x[use], rcond=None)[0]
        lines.append((pos, slope, score[k]))
    return sorted(lines)


def _chain(lines, length):
    """Require at least four lines with consecutive, nearly regular gaps."""
    if not 4 <= len(lines) <= 40:
        return None
    pos, slope, score = np.array(lines).T
    best, weight = None, 0
    for a in range(len(lines) - 3):
        for b in range(a + 1, len(lines) - 2):
            pitch = pos[b] - pos[a]
            if pitch < max(12, length / 42) or pitch > length * 0.36:
                continue
            ids = [a, b]
            while ids[-1] < len(lines) - 1:
                err = np.abs(pos - (pos[ids[-1]] + pitch))
                k = int(err.argmin())
                if err[k] > 0.18 * pitch:
                    break
                pitch = pos[k] - pos[ids[-1]]
                ids.append(k)
            if len(ids) < 4 or pos[ids[-1]] - pos[a] < 0.54 * length:
                continue
            gaps = np.diff(pos[ids])
            if gaps.max() > 1.4 * gaps.min() or np.ptp(slope[ids]) > 0.18:
                continue
            if score[ids].sum() > weight:
                best, weight = ids, score[ids].sum()
    if best is None or weight / len(best) < 0.53:
        return None
    return np.array(lines)[best]


def find_nodes(photo):
    """Detect both line families and intersect them in original image coordinates."""
    gray = photo.convert("L")
    gray.thumbnail((512, 512), Image.Resampling.BOX)
    if min(gray.size) < 80:
        return None
    pixels = np.asarray(gray, dtype=np.float32)
    w, h = gray.size
    for polarity in (1, -1):
        vertical = _chain(_lines(pixels, polarity), w)
        if vertical is None:
            continue
        horizontal = _chain(_lines(pixels.T, polarity), h)
        if horizontal is None:
            continue
        rows, cols = len(horizontal) - 1, len(vertical) - 1
        if max(rows, cols) > 32 or rows * cols > 384:
            continue
        a, b = vertical[None, :, 1], horizontal[:, None, 1]
        u = vertical[None, :, 0] - a * h / 2
        v = horizontal[:, None, 0] - b * w / 2
        x, y = (u + a * v) / (1 - a * b), (v + b * u) / (1 - a * b)
        nodes = np.stack((x, y), axis=-1) * (np.array(photo.size) / gray.size)
        pitch = np.r_[np.diff(x, axis=1).ravel(), np.diff(y, axis=0).ravel()]
        if pitch.min() < 12 or pitch.max() > pitch.min() * 1.7:
            continue
        if (nodes >= 0).all() and (nodes <= photo.size).all():
            return nodes
    return None


def back_project(nodes, xy, step):
    """Piecewise bilinear map from the flat panel to the input photograph."""
    coords = np.moveaxis(xy[..., ::-1] / step, -1, 0)
    return np.stack(
        [
            ndi.map_coordinates(axis, coords, order=1, mode="nearest")
            for axis in np.moveaxis(nodes, -1, 0)
        ],
        axis=-1,
    )


def rectify(photo, nodes):
    """Only inference uses this resampled view. Keep the original pixels for export."""
    rows, cols = np.array(nodes.shape[:2]) - 1
    step = min(96, 640 // max(rows, cols))
    y, x = np.indices((rows * step, cols * step), dtype=np.float32)
    points = back_project(nodes, np.stack((x, y), axis=-1) + 0.5, step)
    gray = np.asarray(photo.convert("L"))
    warped = ndi.map_coordinates(
        gray, np.moveaxis(points[..., ::-1] - 0.5, -1, 0), order=1, mode="nearest"
    )
    # Suppress the thin printed rules only in this temporary model input.
    r = max(1, round(0.04 * step))
    for view in (warped, warped.T):
        view[:, :r] = view[:, r : r + 1]
        view[:, -r:] = view[:, -r - 1 : -r]
        for k in range(step, view.shape[1], step):
            view[:, k - r : k + r] = np.linspace(
                view[:, k - r - 1], view[:, k + r], 2 * r + 2, axis=1
            )[:, 1:-1]
    return Image.fromarray(warped), step
