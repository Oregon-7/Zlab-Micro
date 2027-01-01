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


def _bounded_tiles(xy, size, nodes):
    """Inscribe axis-aligned squares in the measured quadrilaterals."""
    mesh = np.asarray(nodes, dtype=float)
    rows, cols = xy.shape[:2]
    if (
        mesh.shape != (rows + 1, cols + 1, 2)
        or not np.isfinite(mesh).all()
        or (mesh < 0).any()
        or (mesh > size).any()
    ):
        raise ValueError("格线交点矩阵形状错误或超出照片。")
    for axis in (0, 1):
        delta = np.diff(mesh, axis=1 - axis)
        if (delta[..., axis] <= np.abs(delta[..., 1 - axis])).any():
            raise ValueError("格线交点必须按行、列顺序排列，不得折叠。")
    a, b = mesh[:-1, :-1], mesh[:-1, 1:]
    d, c = mesh[1:, :-1], mesh[1:, 1:]
    # Bound each sloping edge by its most restrictive endpoint.
    lo = np.maximum(a, np.stack((d[..., 0], b[..., 1]), axis=-1))
    hi = np.minimum(c, np.stack((b[..., 0], d[..., 1]), axis=-1))
    gap = np.maximum(2, np.rint((hi - lo).min(axis=2, keepdims=True) * 0.025))
    lo, hi = np.ceil(lo + gap).astype(int), np.floor(hi - gap).astype(int)
    side = (hi - lo).min(axis=2, keepdims=True)
    start = np.clip(np.rint(xy - side / 2).astype(int), lo, hi - side)
    end = start + side
    # Downstream sampling uses an inclusive radius of at least four pixels.
    if (np.minimum(np.floor(xy) - start, end - 1 - np.floor(xy)) < 4).any():
        raise ValueError("中心过于靠近或越过格线，请复核交点和中心位置。")
    return [
        {"key": f"{i + 1}-{j + 1}", "box": start[i, j].tolist() + end[i, j].tolist()}
        for i, j in np.ndindex(rows, cols)
    ]


def ink_candidates(gray, tiles):
    """Flag unusually strong opposite-polarity patches for inspection, without erasing them."""
    fractions = []
    for tile in tiles:
        left, top, right, bottom = tile["box"]
        patch = gray[top:bottom, left:right]
        bg = np.median(patch)
        fractions.append(
            ((patch < min(75, bg - 55)).mean(), (patch > max(180, bg + 55)).mean())
        )
    fractions = np.asarray(fractions)
    rare = fractions[:, np.argmin(fractions.sum(axis=0))]
    return rare > 0.012


def square_tiles(centers, size, grid_nodes=None):
    """Take disjoint, axis-aligned squares without projecting points onto a lattice."""
    xy = np.asarray(centers, dtype=float)
    spacing = local_spacing(xy)
    if (spacing < 10).any() or (xy < 0).any() or (xy >= size).any():
        raise ValueError("点位间距不足 10 像素或中心超出照片。")
    if (np.diff(xy[:, :, 0], axis=1) <= 0).any() or (
        np.diff(xy[:, :, 1], axis=0) <= 0
    ).any():
        raise ValueError("点位中心应逐行从左到右，逐列从上到下。")

    if grid_nodes is not None:
        return _bounded_tiles(xy, size, grid_nodes)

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
