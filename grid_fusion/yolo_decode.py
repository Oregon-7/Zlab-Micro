"""Translate single-class YOLO xywh boxes to the existing grid geometry interface.

No network is run here. Box dimensions supervise 85% of the horizontal and
vertical site spacings. Orientation and sides are estimates from neighboring
boxes, not additional learned outputs.
"""

import numpy as np

BOX_FRACTION = 0.85


def _axis(delta, pitch, scores, axis):
    """Estimate a common direction, then allow local skew from perspective."""
    along = delta[..., axis]
    across = delta[..., 1 - axis]
    step = (pitch[:, None, axis] + pitch[None, :, axis]) * 0.5
    other = (pitch[:, None, 1 - axis] + pitch[None, :, 1 - axis]) * 0.5
    advance = along / step
    distance = np.abs(advance)
    slope = np.divide(across, along, out=np.zeros_like(across), where=along != 0)

    # Select one positive-direction candidate per site. A median of these
    # votes tolerates both missing detections and occasional diagonal matches.
    adjacent = (advance > 0.55) & (advance < 1.48) & (np.abs(slope) < 0.72)
    cost = (advance - 1) ** 2 + (across / other) ** 2 + 0.12 * (1 - scores)
    rows = np.flatnonzero(adjacent.any(axis=1))
    if len(rows):
        cols = np.where(adjacent, cost, np.inf).argmin(axis=1)[rows]
        common = np.median(slope[rows, cols])
    else:
        common = 0.0

    # Favor the predicted width if the closest center might be two sites
    # away. A missing row must not teach us twice the true spacing.
    residual = (across - common * along) / other
    error = ((distance - 1) / 0.46) ** 2 + (residual / 0.42) ** 2
    weights = np.maximum(1 - error, 0) * scores
    mass = weights.sum(axis=1)
    tilt = ((weights * slope).sum(axis=1) + 0.6 * common) / (mass + 0.6)
    lengths = (weights * np.abs(along)).sum(axis=1)
    spacing = (lengths + 1.5 * pitch[:, axis]) / (mass + 1.5)

    # A nearby box one or two steps away contradicts an outer boundary.
    # A two-step match carries less weight because the nearer site is absent.
    drift = (across - along * (tilt[:, None] + tilt[None, :]) / 2) / other
    one = ((distance - 1) / 0.46) ** 2 + (drift / 0.38) ** 2
    two = ((distance - 2) / 0.48) ** 2 + (drift / 0.55) ** 2
    support = np.maximum(np.clip(1 - one, 0, 1), 0.7 * np.clip(1 - two, 0, 1))
    support *= np.minimum(1, scores / 0.55)
    left = 1 - np.where(along < 0, support, 0).max(axis=1)
    right = 1 - np.where(along > 0, support, 0).max(axis=1)
    return spacing, np.clip(tilt, -0.8, 0.8), left, right


def decode(photo, boxes, scores):
    """Return the seven-array input to grid_locator._decode or None.

    Input boxes are center x, center y, width, height in the oriented photo's
    pixels after NMS. No letterbox transform remains. Confidence is unchanged.

    >>> from PIL import Image
    >>> photo = Image.new("L", (220, 160))
    >>> y, x = np.indices((4, 6))
    >>> xy = np.stack((20 + x*30 + y*4, 30 + y*32 - x*3), axis=-1)
    >>> boxes = np.column_stack((xy[x != 2], np.tile([30, 32], (20, 1)) * 0.85))
    >>> points, conf, pitch, skew, sides, offset, dims = decode(photo, boxes, np.full(20, .9))
    >>> np.allclose(pitch, [30, 32]) and np.allclose(skew, [-.1, .125])
    True
    >>> np.array_equal(sides[:, 1] > .5, x[x != 2] == 5)
    True
    >>> decode(photo, boxes[:3], conf[:3]) is None
    True
    """
    boxes = np.asarray(boxes, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if boxes.size == 0 and scores.size == 0:
        return None
    if boxes.ndim != 2 or boxes.shape[1] != 4 or scores.shape != (len(boxes),):
        raise ValueError("Expected (N,4) xywh boxes and (N,) confidence scores.")
    dims = np.asarray(photo.size, dtype=float)
    keep = (
        np.isfinite(boxes).all(axis=1)
        & (boxes[:, :2] >= 0).all(axis=1)
        & (boxes[:, :2] < dims).all(axis=1)
        & (boxes[:, 2:] > 0).all(axis=1)
        & (scores > 0)
        & (scores <= 1)
    )
    if not 4 <= keep.sum() <= 600:
        return None
    boxes, scores = boxes[keep], scores[keep]
    points = boxes[:, :2]
    pitch = np.clip(boxes[:, 2:] / BOX_FRACTION, 1.0, dims)
    delta = points[None, :, :] - points[:, None, :]
    x, u, left, right = _axis(delta, pitch, scores, 0)
    y, v, top, bottom = _axis(delta, pitch, scores, 1)
    return (
        points,
        scores,
        np.column_stack((x, y)),
        np.column_stack((u, v)),
        np.column_stack((left, right, top, bottom)),
        np.zeros(2),
        dims,
    )
