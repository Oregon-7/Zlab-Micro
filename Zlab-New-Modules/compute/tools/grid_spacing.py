"""Recover regular image grids when the detector has included a rim or missed lines.

All coordinates are points (x,y). The two rows of `basis` are one column step and
one row step in thumbnail pixels. A lattice is only a hypothesis until rechecked
against the image and GridNet. No resampling is applied to exported pixels.
"""

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .grid_boxes import square_tiles


def _rim(gray, step):
    """Locate a narrow bright or dark frame, requiring two transitions on all sides."""
    bounds = []
    for image in (gray, gray.T):
        h, w = image.shape
        rows = np.linspace(0.19 * h, 0.81 * h, min(h, 64)).astype(int)
        depth = min(round(0.17 * w), round(1.1 * step))
        if depth < 4:
            return None
        for side in (image, image[:, ::-1]):
            gradient = np.median(np.diff(side[rows, :depth], axis=1), axis=0)
            if min(gradient.max(), -gradient.min()) < 18:
                return None
            edges = np.flatnonzero(np.abs(gradient) >= 18) + 1
            # Multiple reflections may belong to the same rim.
            gaps = np.diff(edges, append=depth + step)
            bounds.append(edges[np.argmax(gaps > 0.37 * step)])
    return np.array(bounds).reshape(2, 2)


def _disks(gray, step, margin):
    """Test compact maxima and minima against a ring, suppressing long strokes."""
    band = ndi.gaussian_filter(gray, 0.17 * step) - ndi.uniform_filter(
        gray, 2 * round(step * 0.52) + 1
    )
    size = 2 * round(step * 0.29) + 1
    peaks = (band == ndi.maximum_filter(band, size)) | (
        band == ndi.minimum_filter(band, size)
    )
    y, x = np.nonzero(peaks & (np.abs(band) > 4))
    inside = (np.minimum(x, gray.shape[1] - 1 - x) > margin[0]) & (
        np.minimum(y, gray.shape[0] - 1 - y) > margin[1]
    )
    x, y = x[inside], y[inside]
    xy = np.column_stack((x, y)) + 0.5
    angles = np.arange(16) * np.pi / 8
    offsets = 0.53 * step * np.column_stack((np.cos(angles), np.sin(angles)))
    smooth = ndi.gaussian_filter(gray, 0.06 * step)
    samples = (xy[:, None] + offsets - 0.5).transpose(2, 0, 1)[::-1]
    values = ndi.map_coordinates(smooth, samples, order=1, mode="nearest")
    sign = np.sign(band[y, x])
    delta = (smooth[y, x, None] - values) * sign[:, None]
    contrast = np.partition(delta, 3, axis=1)[:, 3]
    score = np.minimum(contrast, np.abs(band[y, x]) * 2)
    keep = score > 6
    return xy[keep], score[keep], sign[keep]


def _round_centers(gray, xy, step):
    """Measure how much of the contrast is explained by radius alone.

    A regular sequence of letters can agree with the pitch and the network.
    On a compact disk the angular variation within each ring is small.
    """
    angles = np.arange(24) * np.pi / 12
    radii = np.linspace(0.05, 0.43, 12) * step
    offsets = radii[:, None, None] * np.column_stack((np.cos(angles), np.sin(angles)))
    samples = (xy[:, None, None] + offsets - 0.5).transpose(3, 0, 1, 2)[::-1]
    values = ndi.map_coordinates(gray, samples, order=1, mode="nearest")
    total = np.var(values, axis=(1, 2))
    radial = np.var(values.mean(axis=2), axis=1)
    return radial > 0.94 * np.maximum(1, total)


def _fit(xy, strength, step):
    """Find recurring adjacent offsets, then score origins and refit on integer addresses."""
    if not 6 <= len(xy) <= 550:
        return None
    pairs = cKDTree(xy).query_pairs(1.75 * step, output_type="ndarray")
    delta = xy[pairs[:, 1]] - xy[pairs[:, 0]]
    weights = np.minimum(strength, 35) / 35
    basis = np.empty((2, 2))
    for axis in (0, 1):
        use = (np.abs(delta[:, axis]) > 0.63 * step) & (
            np.abs(delta[:, 1 - axis]) < 0.37 * step
        )
        vectors = delta[use] * np.sign(delta[use, axis, None])
        if len(vectors) < 3:
            return None
        density = cKDTree(vectors).query_ball_point(
            vectors, 0.13 * step, return_length=True
        )
        good = np.linalg.norm(vectors - vectors[density.argmax()], axis=1) < 0.17 * step
        if good.sum() < 3:
            return None
        votes = np.sqrt(np.prod(weights[pairs[use][good]], axis=1))
        basis[axis] = np.average(vectors[good], weights=votes, axis=0)

    seeds = xy[np.argsort(-strength)[:24]]
    for _ in range(4):
        if np.linalg.det(basis) < 0.35 * step**2:
            return None
        coords = (xy - seeds[:, None, :]) @ np.linalg.inv(basis)
        addresses = np.rint(coords)
        distance = np.linalg.norm(coords - addresses, axis=2)
        best = ((1 - (distance / 0.26) ** 2).clip(0) @ weights).argmax()
        keep = distance[best] < 0.22
        cells = addresses[best, keep].astype(int)
        if len(np.unique(cells, axis=0)) < 6:
            return None
        design = np.column_stack((cells, np.ones(len(cells))))
        if np.linalg.matrix_rank(design) < 3:
            return None
        w = weights[keep, None]
        fit = np.linalg.lstsq(design * w, xy[keep] * w, rcond=None)[0]
        basis, seeds = fit[:2], fit[2:]
    pitch = np.diag(basis)
    if (
        min(pitch) < 8
        or max(pitch) > min(pitch) * 1.5
        or np.max(np.abs(basis[[1, 0], [0, 1]] / pitch)) > 0.32
    ):
        return None
    residual = (xy[keep] - cells @ basis - seeds[0]) / pitch
    if np.sqrt(np.mean(np.sum(residual**2, axis=1))) > 0.15:
        return None
    return seeds[0], basis, cells


def _bounds(size, rim, origin, basis, cells, peaks):
    """Bound the projection by a frame or by repeated inner evidence on every edge."""
    pitch = np.diag(basis)
    inverse = np.linalg.inv(basis)
    center = (size / 2 - origin) @ inverse
    if rim is not None:
        clearance = np.maximum(0.72 * pitch[:, None], rim + 0.22 * pitch[:, None])
        reach = (size[:, None] / 2 - clearance) / pitch[:, None]
        limits = center[:, None] + reach * [-1, 1]
        lo, hi = np.ceil(limits[:, 0]).astype(int), np.floor(limits[:, 1]).astype(int)
    else:
        lo, hi = np.empty(2, int), np.empty(2, int)
        for axis in (0, 1):
            levels, counts = np.unique(cells[:, axis], return_counts=True)
            ok = levels[counts >= 2]
            if len(ok) < 2:
                return None
            lo[axis], hi[axis] = ok[0], ok[-1]
        # Check the margins relative to the array center, accounting for tilt.
        margin = (size / pitch - (hi - lo)) / 2
        if (
            min(margin) < 0.8
            or max(margin) > 1.9
            or np.max(np.abs(center - (lo + hi) / 2)) > 0.30
        ):
            return None
        if peaks is not None:
            # When disk shape alone was inconclusive, require evidence of
            # off-lattice marks. Aligned peaks can be genuine terminal rows.
            positions = (peaks - origin) @ inverse
            outside = positions[
                np.any((positions < lo - 0.45) | (positions > hi + 0.45), axis=1)
            ]
            if (
                len(outside) < 4
                or np.mean(np.linalg.norm(outside - np.rint(outside), axis=1) < 0.17)
                > 0.35
            ):
                return None
    cols, rows = map(int, hi - lo + 1)
    if min(rows, cols) < 3 or max(rows, cols) > 32 or rows * cols > 384:
        return None
    return (np.indices((rows, cols))[::-1].transpose(1, 2, 0) + lo) @ basis + origin


def _responses(positions, peaks, scores, pitch):
    """Search each projected window independently, never using guesses as observations."""
    if not len(peaks):
        return np.zeros(positions.shape[:2])
    distance, index = cKDTree(peaks / pitch).query(positions / pitch)
    return np.where(distance < 0.30, scores[index], 0.0)


def _recheck(view, estimate, basis, detect):
    """Re-run the network on all windows together, with the perimeter cropped out."""
    rows, cols = estimate.shape[:2]
    scale = max(8, round(320 / max(rows, cols)))
    transform = np.column_stack((basis.T / scale, estimate[0, 0] - basis.sum(0) / 2))
    panel = view.transform(
        (cols * scale, rows * scale),
        Image.Transform.AFFINE,
        transform.ravel(),
        Image.Resampling.BILINEAR,
    )
    detection = detect(panel)
    if detection is None:
        return None
    xy, scores, _, _, _, offset, dims = detection
    positions = np.indices((rows, cols))[::-1].transpose(1, 2, 0) + 0.5
    return _responses(positions, (xy - offset) * [cols, rows] / dims, scores, 1.0)


def _verify(view, estimate, basis, strong, detect):
    """Try smaller groups of windows if the whole panel misses many disk anchors."""

    def agrees(response):
        return response is not None and ((response > 0.30) & strong).sum() >= max(
            4, 0.35 * strong.sum()
        )

    response = _recheck(view, estimate, basis, detect)
    if agrees(response):
        return response
    rows, cols = strong.shape
    if max(rows, cols) < 7:
        return None

    # Magnify small features without resizing every cell in isolation. Keep
    # neighbours for context and bound the additional CPU cost to nine views.
    def groups(n):
        return np.array_split(np.arange(n), min(3, max(1, round(n / 4))))

    tiled = np.zeros((rows, cols))
    for rr in groups(rows):
        for cc in groups(cols):
            region = np.ix_(rr, cc)
            local = _recheck(view, estimate[region], basis, detect)
            if local is not None:
                tiled[region] = local
    return tiled if agrees(tiled) else None


def _adjust(estimate, basis, observed, strong, rim, size, projective):
    """Limit corner drift, using a symmetric frame or dense, independent disk centers."""
    rows, cols = strong.shape
    pitch = np.diag(basis)
    if rim is not None:
        # The frame supplies a second estimate only when both margins agree
        # and a centered, square array is already close to the fitted one.
        span = np.array([cols - 1, rows - 1])
        step = pitch.mean()
        margin = (size / step - span) / 2
        if np.ptp(margin) >= 0.20 or np.max(np.abs(np.diff(rim, axis=1))) > 0.12 * step:
            return estimate
        grid = np.indices((rows, cols))[::-1].transpose(1, 2, 0)
        centered = size / 2 + (grid - span / 2) * step
        if np.max(np.linalg.norm((centered - estimate) / pitch, axis=2)) < 0.30:
            return 0.15 * estimate + 0.85 * centered
    elif min(strong.sum(1)) >= 2 and min(strong.sum(0)) >= 2:
        # A slight camera tilt can leave the corner sites several pixels off
        # the affine lattice. Never fit the tilt from extrapolated centers.
        fitted = projective(
            np.argwhere(strong)[:, ::-1],
            observed[strong],
            np.ones(strong.sum()),
            np.full(strong.sum(), pitch.min()),
            (rows, cols),
        )
        if (
            fitted is not None
            and np.max(np.linalg.norm((fitted - estimate) / pitch, axis=2)) < 0.32
        ):
            return fitted
    return estimate


def _proposal(gray, step, rim, net, scores, original):
    size = np.array(gray.shape[::-1])
    margin = (
        np.full(2, 0.24 * step)
        if rim is None
        else np.maximum(0.77 * step, rim.max(1) + 0.22 * step)
    )
    xy, strength, sign = _disks(gray, step, margin)
    if not 6 <= len(xy) <= 1100:
        return None
    distance, index = cKDTree(net).query(xy)
    confidence = scores[index] * np.exp(-0.5 * (distance / (0.23 * step)) ** 2)
    votes = np.minimum(strength, 50) * (0.2 + confidence)
    use = sign == (1 if votes @ sign >= 0 else -1)
    check_edges = net
    if rim is None:
        radial = _round_centers(gray, xy, step)
        if (use & radial).sum() >= max(6, 0.45 * use.sum()):
            # All four sides were searched, including sites near the image edge.
            use &= radial
            check_edges = None
        else:
            # Estimate spacing from the interior and explicitly test the periphery.
            use &= (np.minimum(xy, size - xy) > 0.88 * step + 0.5).all(axis=1)
    xy = xy[use]
    fit = _fit(xy, strength[use], step)
    if fit is None:
        return None
    origin, basis, cells = fit
    estimate = _bounds(size, rim, origin, basis, cells, check_edges)
    if estimate is None:
        return None
    rows, cols = estimate.shape[:2]
    if original is not None and original["scores"].shape == (rows, cols):
        return None
    pitch = np.diag(basis)
    if np.min(np.minimum(estimate, size - estimate) / pitch) < 0.50:
        return None
    distance, index = cKDTree(xy / pitch).query(estimate / pitch)
    strong = distance < 0.23
    response = _responses(estimate, net, scores, pitch)
    aligned = response > 0.30
    # A wide margin is not evidence for adding empty lines on both sides.
    if (
        strong.sum() < max(6, 0.18 * rows * cols)
        or not strong[[0, -1], :].any()
        or not strong[:, [0, -1]].any()
        or (aligned & strong).sum() < max(4, 0.38 * strong.sum())
        or strong.any(1).sum() < max(3, 0.56 * rows)
        or strong.any(0).sum() < max(3, 0.56 * cols)
        or (rim is None and (strong.mean() < 0.56 or aligned.mean() < 0.65))
    ):
        return None
    return estimate, basis, strong, xy[index], response


def refine(photo, detection, original, *, detect, projective, model):
    """Check for a conflicting regular layout. Preserve the direct result on ambiguity."""
    if detection is None or len(detection[0]) < 4:
        return original
    view = photo.convert("L")
    view.thumbnail((384, 384), Image.Resampling.BOX)
    gray = np.asarray(view, dtype=np.float32)
    size = np.array(view.size)
    peaks, scores, steps, _, _, offset, dims = detection
    nominal = np.median((steps * size / dims).min(1))
    if not 8 <= nominal < 0.48 * min(size):
        return original
    if original is not None and original["review"]:
        # A template made of peripheral labels alone can fire the center detector.
        residual = np.abs(gray - ndi.gaussian_filter(gray, 2))
        x, y = np.rint(0.16 * size).astype(int)
        if residual[y:-y, x:-x].max() < 8 and np.mean(residual > 25) > 0.005:
            return None
    net = (peaks - offset) * size / dims
    rim = _rim(gray, nominal)
    candidate = _proposal(gray, nominal, rim, net, scores, original)
    if candidate is None and rim is not None and original is None:
        # Edge labels can make the apparent pitch too small.
        candidate = _proposal(gray, 1.3 * nominal, rim, net, scores, original)
    if candidate is None:
        return original
    estimate, basis, strong, observed, response = candidate
    local = _verify(view, estimate, basis, strong, detect)
    if local is None:
        return original
    response = np.maximum(response, local)
    supported = strong & (response > 0.30)
    estimate = _adjust(estimate, basis, observed, strong, rim, size, projective)
    centers = estimate + 0.32 * (observed - estimate) * supported[..., None]
    centers *= photo.size / size
    try:
        square_tiles(centers, photo.size)
    except ValueError:
        return original
    return {
        "centers": centers,
        "scores": response,
        "inferred": ~supported,
        "review": True,
        "model": model,
        "grid_method": "spacing",
        "pitch_px": np.linalg.norm(basis * (photo.size / size), axis=1),
    }
