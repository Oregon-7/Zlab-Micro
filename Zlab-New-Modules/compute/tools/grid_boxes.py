"""Geometry for individually located grid points, in oriented image pixels."""

import numpy as np
from scipy.spatial import cKDTree


def local_spacing(centers):
    """Return the distance to the nearest other center at every (row, column)."""
    xy = np.asarray(centers, dtype=float)
    if xy.ndim != 3 or xy.shape[2] != 2 or xy.size < 4 or not np.isfinite(xy).all():
        raise ValueError("需要至少两个有效的点位中心。")
    points = xy.reshape(-1, 2)
    distance = cKDTree(points).query(points, k=2)[0][:, 1]
    return distance.reshape(xy.shape[:2])


def square_tiles(centers, size):
    """Take disjoint, axis-aligned squares without projecting points onto a lattice."""
    xy = np.asarray(centers, dtype=float)
    spacing = local_spacing(xy)
    if (spacing < 10).any() or (xy < 0).any() or (xy >= size).any():
        raise ValueError("点位间距不足 10 像素或中心超出照片。")
    if (np.diff(xy[:, :, 0], axis=1) <= 0).any() or (
        np.diff(xy[:, :, 1], axis=0) <= 0
    ).any():
        raise ValueError("点位中心应逐行从左到右，逐列从上到下。")

    # A Euclidean spacing alone allows the corners of rotated squares to overlap.
    # Bound both half-widths by half the largest coordinate difference of each pair.
    points = np.minimum(np.rint(xy).astype(int), np.array(size) - 1).reshape(-1, 2)
    separation = cKDTree(points).query(points, k=2, p=np.inf)[0][:, 1]
    radii = np.minimum(np.rint(0.485 * spacing.ravel()), separation // 2).astype(int)
    w, h = size
    result = []
    for i, ((x, y), radius) in enumerate(zip(points.tolist(), radii.tolist())):
        # Stay within the clipped rectangle. Moving a full-size crop away from a
        # boundary instead would pull in pixels from an adjacent square.
        side = min(
            min(w, x + radius) - max(0, x - radius),
            min(h, y + radius) - max(0, y - radius),
        )
        left = max(0, min(w - side, x - side // 2))
        top = max(0, min(h - side, y - side // 2))
        row, col = divmod(i, xy.shape[1])
        result.append(
            {"key": f"{row + 1}-{col + 1}", "box": [left, top, left + side, top + side]}
        )
    return result
