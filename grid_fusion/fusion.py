"""GridNet + YOLOv8n layout fusion, CPU only. locate() receives just a PIL image."""

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from tools import grid_locator as grid
from tools.grid_boxes import local_spacing, square_tiles

from . import yolo_grid as yolo

MODEL = "gridnet-v2+yolov8n-fusion-v1.1"


def _tag(pred, decision, count=0, review=False):
    if pred is None:
        return None
    return dict(
        pred,
        model=MODEL,
        decision=decision,
        changed_points=int(count),
        review=bool(review or pred["review"]),
    )


class Votes:
    """Convert letterboxed heatmap peaks and decoded YOLO boxes to the same pixels."""

    def __init__(self, det, size):
        points, self.conf, pitch, _, self.sides, offset, dims = det
        scale = np.array(size) / dims
        self.xy = (points - offset) * scale
        self.pitch = pitch * scale
        self.tree = cKDTree(self.xy)

    def at(self, xy, step, tol):
        dist, k = self.tree.query(xy)
        return np.where(dist < tol * step, self.conf[k], 0.0)

    def support_count(self, xy, step, tol, cutoff=0.0):
        dist, k = self.tree.query(xy)
        return len(np.unique(k[(dist < tol * step) & (self.conf[k] > cutoff)]))


def _regular(size, shape):
    return (np.indices(shape)[::-1].transpose(1, 2, 0) + 0.5) * (
        np.asarray(size) / shape[::-1]
    )


def _panel(size, base, g, y):
    """Recover one missing or spurious division of a tightly cropped panel per axis.

    Compare the fractional phase of *both* sets of raw peaks. Only near-square,
    close to axis-aligned panels may use the photograph as a frame.
    """
    v = base["centers"]
    shape = v.shape[:2]
    size = np.asarray(size)
    dx = np.diff(v, axis=1)
    dy = np.diff(v, axis=0)
    pitch = np.array([np.median(dx[..., 0]), np.median(dy[..., 1])])
    if (
        np.max(np.maximum(v.min((0, 1)), size - v.max((0, 1))) / pitch) > 2.1
        or np.median(np.abs(dx[..., 1])) > 0.14 * pitch[0]
        or np.median(np.abs(dy[..., 0])) > 0.14 * pitch[1]
    ):
        return None
    # Small shape differences should never override an already unambiguous frame.
    now = size / shape[::-1]
    if np.mean(np.linalg.norm((v - _regular(size, shape)) / now, axis=-1)) < 0.17:
        return None
    axes = []
    for axis, n in enumerate(shape[::-1]):
        choices = {}
        for k in range(max(2, n - 1), min(32, n + 1) + 1):
            errors = []
            for votes in (g, y):
                phase = (votes.xy[:, axis] * (k / size[axis])) % 1
                errors.append(np.average(np.abs(phase - 0.5), weights=votes.conf**2))
            choices[k] = np.asarray(errors)
        axes.append(choices)
    options = []
    for c, col in axes[0].items():
        for r, row in axes[1].items():
            if r * c > 384:
                continue
            step = size / [c, r]
            aspect = abs(np.log(step[0] / step[1]))
            cost = col.mean() + row.mean() + 0.34 * aspect
            if (r, c) == shape:
                weakest = min(
                    base["scores"].mean(0).min(), base["scores"].mean(1).min()
                )
                original = cost + 0.15 * max(0, 0.52 - weakest)
            if aspect <= 0.16 and max(col.max(), row.max()) <= 0.18:
                options.append((cost, (r, c)))
    if not options:
        return None
    cost, new = min(options)
    if new == shape or cost + 0.035 > original:
        return None
    rect = _regular(size, new)
    step = size / new[::-1]
    # Estimate row/column displacements independently; don't snap uneven grids
    # straight. Unsupported addresses stay on the frame and are marked inferred.
    for axis, n in enumerate(new[::-1]):
        pts = np.concatenate([s.xy[:, axis] for s in (g, y)]) / step[axis]
        weights = np.concatenate([s.conf for s in (g, y)])
        off = pts[None, :] - (np.arange(n)[:, None] + 0.5)
        good = (abs(off) < 0.34) & (weights > 0.35)
        shifts = np.array(
            [np.median(row[ok]) if ok.sum() >= 2 else 0 for row, ok in zip(off, good)]
        )
        rect[..., axis] += (0.80 * step[axis] * shifts).reshape(
            (-1, 1) if axis else (1, -1)
        )
    a, b = [s.at(rect, step.min(), 0.34) for s in (g, y)]
    supported = np.maximum(a, b) > 0.25
    if (
        np.mean((a > 0) & (b > 0)) < 0.42
        or supported.mean() < 0.61
        or not supported[[0, -1]].any(1).all()
        or not supported[:, [0, -1]].any(0).all()
    ):
        return None
    return rect


def _replace(photo, base, centers, g, y, decision):
    """Validate the crop geometry and transfer inferred flags for common slots."""
    # A wholly unobserved line is not evidence that the layout is smaller.
    for axis, length in enumerate(base["inferred"].shape):
        if centers.shape[axis] < length and base["inferred"].all(1 - axis).any():
            return _tag(base, "conflict", review=True)
    try:
        square_tiles(centers, photo.size)
    except ValueError:
        return _tag(base, "fallback", review=True)
    pitch = local_spacing(centers)
    a, b = [s.at(centers, pitch, 0.36) for s in (g, y)]
    mask = grid._evidence(photo, centers)[0] | (np.maximum(a, b) < 0.30)
    conf = np.maximum(a, b)
    old = base["centers"]
    dist, idx = cKDTree(old.reshape(-1, 2)).query(centers)
    common = dist < 0.38 * pitch
    mask |= common & base["inferred"].ravel()[idx]
    if decision == "extend":
        mask |= ~common
    conf[common] = base["scores"].ravel()[idx[common]]
    return _tag(
        dict(base, centers=centers, scores=conf, inferred=mask),
        decision,
        np.sum(dist > 1e-6) + max(0, old.size // 2 - dist.size),
        review=True,
    )


def _edge(v, axis, end):
    # Average the repeated row/column displacements to avoid following single
    # displaced boxes (often near printed lettering).
    lines = np.moveaxis(v, axis, 0)
    if not end:
        lines = lines[::-1]
    steps = np.diff(lines[-4:], axis=0)
    shift = 0.75 * np.median(steps.reshape(-1, 2), 0) + 0.25 * np.median(steps, axis=0)
    return lines[-1], lines[-1] + shift


def _add(v, more, axis, end):
    pair = (v, np.expand_dims(more, axis))
    return np.concatenate(pair if end else pair[::-1], axis=axis)


def _detail(photo, v, edge, step):
    """Subtract the local background on the original pixels, separately flag ink."""
    pixels = np.asarray(photo.convert("L"))
    _, hi, lo = grid._evidence(photo, v)
    polarity = 1 if hi.sum() > lo.sum() else -1
    detail, ink = [], []
    r = max(3, int(0.38 * step))
    for u, w in np.rint(edge).astype(int):
        patch = pixels[max(0, w - r) : w + r, max(0, u - r) : u + r].astype(np.float32)
        contrast = polarity * (
            patch - ndi.uniform_filter(patch, max(5, 2 * round(0.035 * step) + 1))
        )
        detail.append(
            contrast.max() > max(30, -2 * contrast.min())
            and np.mean(contrast > 20) >= 0.0008
        )
        ink.append(np.mean(polarity * (patch - np.median(patch)) < -18) > 0.015)
    return np.array(detail), np.array(ink)


def _outside(photo, base, g, y, other):
    """Verify a disputed terminal line using geometry, appearance and raw votes."""
    v = base["centers"]
    step = np.median(local_spacing(v))
    if min(v.shape[:2]) < 3 or max(v.shape[:2]) >= 32:
        return None
    extent = np.asarray(photo.size)
    shape = v.shape[:2]
    if v.size // 2 + max(shape) > 384:
        return None
    proposals = []
    for axis in (0, 1):
        for end in (0, 1):
            side = (1 - axis) * 2 + end
            edge, more = _edge(v, axis, end)
            if np.min(np.minimum(more, extent - more)) < 0.26 * step:
                continue
            # Look for independent evidence at multiple distinct addresses.
            enough = max(2, int(np.ceil(0.5 * len(edge))))
            if y.support_count(more, step, 0.63) < enough:
                continue
            x = 1 - axis
            if (
                other
                and other["scores"].shape[axis] == shape[axis] + 1
                and y.support_count(more, step, 0.30, 0.4) >= enough
            ):
                # One detector lost the edge in a tight crop. Validate the
                # overlap with the retained field and the opposite margin.
                opposite = np.take(v, 0 if end else -1, axis=axis)
                margins = (
                    (extent[x] - more[:, x], opposite[:, x])
                    if end
                    else (more[:, x], extent[x] - opposite[:, x])
                )
                if all(0.28 < np.median(m) / step < 1.16 for m in margins):
                    pts = other["centers"].reshape(-1, 2)
                    if np.mean(cKDTree(pts).query(v)[0] < 0.28 * step) > 0.70:
                        proposals.append(_add(v, more, axis, end))
                        continue
            # With broad margins, an extrapolation can land on handwriting.
            # Verify fine detail in the original resolution before restoring
            # a line rejected by the detectors' shared ink suppression.
            if (
                step < 36
                or g.support_count(more, step, 0.63) < enough
                or np.min(np.minimum(v, extent - v)) < 0.7 * step
            ):
                continue
            dist, k = g.tree.query(edge)
            open_edge = (dist < 0.36 * step) & (g.sides[k, side] < 0.50)
            if open_edge.sum() < enough:
                continue
            detail, ink = _detail(photo, v, more, step)
            if ink.mean() < 0.40 and detail.mean() >= 0.75:
                proposals.append(_add(v, more, axis, end))
    return proposals[0] if len(proposals) == 1 else None


def _compressed(photo, base, other):
    """Check for a duplicate exterior line compressed against a stronger line."""
    if not other:
        return None
    v = base["centers"]
    w = other["centers"]
    diff = np.array(v.shape[:2]) - w.shape[:2]
    if sorted(diff) != [0, 1]:
        return None
    axis = int(np.argmax(diff))
    if v.shape[axis] < 4:
        return None
    step = np.median(local_spacing(w))
    for end in (0, 1):
        lines = np.moveaxis(v, axis, 0)
        if not end:
            lines = lines[::-1]
        band = np.linalg.norm(np.diff(lines, axis=0), axis=-1)
        residual = np.delete(v, -1 if end else 0, axis=axis) - w
        edge = np.take(base["scores"], -1 if end else 0, axis=axis)
        if np.percentile(np.linalg.norm(residual, axis=-1), 80) > 0.25 * step:
            continue
        cramped = (
            np.median(band[-1]) < 0.69 * np.median(band[:-1]) and edge.mean() < 0.42
        )
        ink = False
        if (
            step >= 36
            and edge.mean() < 0.55
            and np.min(np.minimum(v, photo.size - v)) > 0.70 * step
        ):
            _, outer = _detail(photo, v, lines[-1], step)
            _, inner = _detail(photo, v, lines[-2], step)
            ink = outer.mean() >= 0.8 and inner.mean() <= 0.2
        if cramped or ink:
            return np.delete(v, -1 if end else 0, axis=axis)
    return None


def _round_field(photo, base, g, y, other):
    """Use a separate high-contrast shape check to distinguish disks from text.

    Only a repeated, densely supported field can replace a layout. A few
    isolated bright components on a textured photograph are not enough.
    """
    v = base["centers"]
    view = photo.convert("L")
    view.thumbnail((480, 480), Image.Resampling.BOX)
    scale = np.asarray(photo.size) / view.size
    pitch = np.median(np.vstack([g.pitch, y.pitch]) / scale, axis=0).min()
    if pitch < 9:
        return base
    pixels = np.asarray(view, dtype=np.float32)
    background = np.median(pixels)
    delta = pixels - background
    if np.mean(abs(delta) < 10) < 0.63:
        return base
    # Both bright and dark material are possible. Separate connected
    # components before any grid assignment, suppress strokes with holes.
    points = []
    for polarity in (1, -1):
        labels, n = ndi.label(delta * polarity > 35)
        if n > 900:
            continue
        centers = []
        for i, (yy, xx) in enumerate(ndi.find_objects(labels), 1):
            w, h = xx.stop - xx.start, yy.stop - yy.start
            if min(w, h) < max(4, 0.10 * pitch) or max(w, h) > min(
                1.45 * min(w, h), 0.87 * pitch
            ):
                continue
            patch = labels[yy, xx] == i
            if not 0.65 < patch.mean() < 0.92:
                continue
            cy, cx = np.ogrid[:h, :w]
            oval = (((cx + 0.5) / w - 0.5) ** 2 + ((cy + 0.5) / h - 0.5) ** 2) < 0.25
            if np.mean(patch != oval) < 0.11:
                centers.append(((xx.start + xx.stop) / 2, (yy.start + yy.stop) / 2))
        if len(centers) > len(points):
            points = centers
    if not 6 <= len(points) <= 450:
        return base
    xy = np.array(points) * scale
    step = pitch * scale.mean()
    fit = grid.grid_spacing._fit(xy, np.ones(len(xy)) * 35, step)
    if fit is None:
        # Abstain only on an almost uniform field with many scattered disks
        # and no corroborating layout, never merely for missing addresses.
        distance = cKDTree(xy).query(v)[0]
        if (
            other is None
            and np.mean(abs(delta) < 16) > 0.95
            and (distance < 0.26 * step).mean() < 0.65
        ):
            return None
        return base
    origin, basis, cells = fit
    # A glyph can have a circular counter. Reject isolated votes on a
    # proposed margin relative to the repeated support in the interior.
    valid = np.ones(len(cells), bool)
    for axis in (0, 1):
        _, inv, counts = np.unique(
            cells[:, axis], return_inverse=True, return_counts=True
        )
        valid &= counts[inv] >= max(2, np.median(counts) * 0.50)
    cells = cells[valid]
    rect = grid.grid_spacing._bounds(
        np.asarray(photo.size), None, origin, basis, cells, None
    )
    if rect is None or rect.shape == v.shape:
        return base
    idx = cKDTree(xy)
    dist, k = idx.query(rect)
    strong = dist < 0.16 * step
    if (
        strong.mean() < 0.68
        or strong.sum() < 0.78 * len(xy)
        or min(strong.sum(0).min(), strong.sum(1).min()) < 2
        or min(strong[[0, -1]].mean(1).min(), strong[:, [0, -1]].mean(0).min()) < 0.75
    ):
        return base
    confirmed = (g.at(rect, step, 0.32) > 0.3) & (y.at(rect, step, 0.32) > 0.3)
    if np.mean(confirmed[strong]) < 0.7:
        return base
    rect[strong] = xy[k[strong]]
    return _replace(photo, base, rect, g, y, "round")


def _blend(photo, base, other):
    """Bound sub-cell updates; never promote an extrapolated site to observed."""
    v = base["centers"]
    if other is None or other["centers"].shape != v.shape:
        return _tag(base, "conflict", review=True)
    step = local_spacing(v)
    alt = other["centers"]
    conf = other["scores"] * (~other["inferred"])
    shift = alt - v
    distance = np.linalg.norm(shift, axis=2) / step
    shared = (distance < 0.25) & (conf > 0.30) & ~base["inferred"]
    if np.mean(shared) < 0.45:
        return _tag(base, "conflict", review=True)
    weight = (
        0.50
        * shared
        * np.minimum(1, conf / 0.60)
        * np.minimum(1, 0.10 / np.maximum(distance, 0.001))
    )
    centers = v + shift * weight[..., None]
    try:
        square_tiles(centers, photo.size)
    except ValueError:
        return _tag(base, "fallback", review=True)
    return _tag(
        dict(base, centers=centers),
        "blend",
        np.count_nonzero(weight * distance > 1e-8),
        review=np.mean(distance > 0.3) > 0.12,
    )


def _fuse(photo, gd, yd, base, other):
    if base is None:
        return None
    if base.get("grid_nodes") is not None or base.get("grid_method") == "spacing":
        return _tag(base, "printed" if "grid_nodes" in base else "spacing")
    if gd is None or yd is None:
        return _tag(base, "gridnet", review=True)
    g, y = Votes(gd, photo.size), Votes(yd, photo.size)
    checked = _round_field(photo, base, g, y, other)
    if checked is not base:
        return checked
    rect = _panel(photo.size, base, g, y)
    if rect is not None:
        return _replace(photo, base, rect, g, y, "panel")
    extended = _outside(photo, base, g, y, other)
    if extended is not None:
        return _replace(photo, base, extended, g, y, "extend")
    trimmed = _compressed(photo, base, other)
    if trimmed is not None:
        return _replace(photo, base, trimmed, g, y, "trim")
    return _blend(photo, base, other)


def _outer_only(old, new):
    """Is the suggestion just an extension of the same physical panel?

    All proposed additional lines need clear space beyond the old points.
    Protect a shared interior grid even when its spacing is highly uneven.
    """
    sizes = np.asarray(new.shape[:2]) - old.shape[:2]
    if (sizes < 0).any() or (sizes > 1).any() or not sizes.any():
        return False
    pitch = local_spacing(new)
    distances = cKDTree(old.reshape(-1, 2)).query(new)[0] / pitch
    shared = distances < 0.40
    for axis in np.flatnonzero(sizes):
        edges = np.take(distances, [0, -1], axis=axis)
        outside = (edges > 0.60).mean(axis=1 - axis)
        if np.count_nonzero(outside >= 0.75) != 1:
            return False
    return shared.sum() >= 0.80 * np.prod(old.shape[:2])


def protect(base, other, proposed):
    if (
        proposed is not None
        and proposed["decision"] == "panel"
        and other is not None
        and base["centers"].shape == other["centers"].shape
        and not all(
            _outer_only(m["centers"], proposed["centers"]) for m in (base, other)
        )
    ):
        return _tag(base, "conflict", review=True)
    return proposed


def locate(photo):
    """Use a single YOLO view after checking for printed and spacing corrections."""
    if grid.printed_grid.find_nodes(photo) is not None:
        return _tag(grid.locate(photo), "printed")
    gd = grid._detect(photo)
    base = grid.grid_spacing.refine(
        photo,
        gd,
        grid._decode(photo, gd),
        detect=grid._detect,
        projective=grid._projective,
        model=grid.MODEL,
    )
    if base is None or base.get("grid_method") == "spacing":
        return _tag(base, "spacing")
    yd = yolo.detect(photo)
    other = grid._decode(photo, yd)
    return protect(base, other, _fuse(photo, gd, yd, base, other))
