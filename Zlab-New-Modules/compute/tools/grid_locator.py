"""GridNet: detect individual image-plane centers, then recover their grid addresses."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.special import expit

from . import grid_spacing, printed_grid
from .grid_boxes import local_spacing, square_tiles

MODEL = "gridnet-v2"
WEIGHTS = Path(__file__).with_name("gridnet_v2.onnx")
SIZE = 224
STRIDE = 4


@lru_cache(maxsize=1)
def _session():
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ValueError(
            "自动定位需要 onnxruntime，请安装 requirements-cpu.txt 中的依赖。"
        ) from exc
    if not WEIGHTS.is_file():
        raise ValueError("未找到 gridnet_v2.onnx，请检查定位模型文件。")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(WEIGHTS), options, providers=["CPUExecutionProvider"]
    )


def _detect(photo):
    """Preserve aspect ratio and average two polarities with a smaller view."""
    size = np.array(photo.size)
    dims = np.maximum(1, np.rint(size * SIZE / size.max()).astype(int))
    offset = (SIZE - dims) // 2
    gray = photo.convert("L")
    pixels = np.asarray(
        gray.resize(tuple(dims), Image.Resampling.BOX), dtype=np.float32
    )
    if pixels.std() < 1.5:
        return None
    base = np.full((SIZE, SIZE), np.median(pixels), np.float32)
    x, y = offset
    w, h = dims
    base[y : y + h, x : x + w] = pixels
    small = np.full_like(base, np.median(pixels))
    small[12:-12, 12:-12] = Image.fromarray(base).resize(
        (200, 200), Image.Resampling.BILINEAR
    )
    inputs = np.stack((base, 255 - base, small))[:, None] / 255.0
    heads = _session().run(None, {"gray": inputs})[0]
    ratio = 200 / SIZE
    heads[2, [1, 3]] -= np.log(ratio)
    yy, xx = np.indices(heads.shape[-2:])
    mapped = (np.stack([yy, xx]) + 0.5) * ratio + 12 / STRIDE - 0.5
    aligned = np.stack([ndi.map_coordinates(m, mapped, order=1) for m in heads[2]])
    logits = heads[0] * 0.50 + heads[1] * 0.22 + aligned * 0.28
    heat = expit(logits[0])
    peak = (heat == ndi.maximum_filter(heat, 3)) & (heat > 0.20)
    py, px = np.nonzero(peak)
    if not 4 <= len(px) <= 600:
        return None

    def refine(dx, dy):
        values = np.log(heat.clip(1e-5))
        mid = values[py, px]
        before = values[np.maximum(0, py - dy), np.maximum(0, px - dx)]
        after = values[
            np.minimum(len(heat) - 1, py + dy), np.minimum(len(heat) - 1, px + dx)
        ]
        return np.clip(
            0.5 * (after - before) / np.maximum(2 * mid - before - after, 1e-4),
            -0.5,
            0.5,
        )

    points = (np.column_stack([px + refine(1, 0), py + refine(0, 1)]) + 0.5) * STRIDE
    vals = logits[:, py, px].T
    valid = np.all((points >= offset) & (points < offset + dims), axis=1)
    points, vals = points[valid], vals[valid]
    pitch = np.clip(np.exp(np.clip(vals[:, [1, 3]], -1.5, 1.5)) * 28, 8, 95)
    skew = np.clip(vals[:, [2, 4]], -0.8, 0.8)
    return points, expit(vals[:, 0]), pitch, skew, expit(vals[:, 5:]), offset, dims


def _addresses(points, scores, pitch, skew):
    """Vote for integer offsets on a graph. Allow two-pitch links across holes."""
    count = len(points)
    delta = points[None, :, :] - points[:, None, :]
    edges = []
    for axis in (0, 1):
        step = (pitch[:, None, axis] + pitch[None, :, axis]) / 2
        angle = (skew[:, None, axis] + skew[None, :, axis]) / 2
        advance = delta[..., axis] / step
        drift = delta[..., 1 - axis] - delta[..., axis] * angle
        perp = (pitch[:, None, 1 - axis] + pitch[None, :, 1 - axis]) / 2
        off = drift / perp
        for d in (1, 2):
            err = ((advance - d) / (0.46 if d == 1 else 0.48)) ** 2 + (
                off / (0.38 * d**0.55)
            ) ** 2
            ii, jj = np.nonzero(err < 1.0)
            cost = err[ii, jj] + 0.7 * (2 - scores[ii] - scores[jj]) + (d - 1) * 0.60
            shift = (d, 0) if axis == 0 else (0, d)
            edges.extend((v, a, b, shift) for v, a, b in zip(cost, ii, jj))

    # Join only consistent components. A bright artifact cannot evict an existing slot.
    tag = list(range(count))
    cells = [{i: (0, 0)} for i in tag]
    for _, i, j, (dc, dr) in sorted(edges):
        a, b = tag[i], tag[j]
        if a == b:
            continue
        if len(cells[a]) < len(cells[b]):
            a, b, i, j, dc, dr = b, a, j, i, -dc, -dr
        dx = cells[a][i][0] + dc - cells[b][j][0]
        dy = cells[a][i][1] + dr - cells[b][j][1]
        move = {k: (x + dx, y + dy) for k, (x, y) in cells[b].items()}
        if not set(cells[a].values()).isdisjoint(move.values()):
            continue
        cells[a].update(move)
        for k in move:
            tag[k] = a
        cells[b].clear()
    winner = max(cells, key=lambda c: sum(float(scores[k]) for k in c))
    return np.array(list(winner), int), np.array(list(winner.values()), int)


def _trim(ids, ij, scores, sides):
    """Check the learned left/right/top/bottom evidence before keeping sparse extensions."""
    for side in (0, 1, 2, 3):
        axis = side // 2
        direction = 1 if side % 2 else -1
        while len(ids) >= 4:
            pos = direction * ij[:, axis]
            line = pos == pos.max()
            adjacent = pos == pos.max() - 1
            across = np.ptp(ij[:, 1 - axis]) + 1
            outer = scores[ids[line]]
            if not adjacent.any():
                break
            border = np.average(
                sides[ids[adjacent], side], weights=scores[ids[adjacent]]
            )
            if len(outer) >= max(2, 0.42 * across) and np.mean(outer) > 0.32:
                break
            # Keep a faint terminal line if several peaks agree on its boundary.
            if (
                len(outer) >= max(2, 0.40 * across)
                and sides[ids[line], side].mean() > 0.88
                and border < 0.82
            ):
                break
            if (outer.max() > 0.53 and border < 0.75) or (
                outer.mean() > 0.31 and border < 0.42
            ):
                break
            ids, ij = ids[~line], ij[~line]
    return ids, ij - ij.min(0)


def _projective(ij, xy, score, pitch, shape):
    """Robust planar fit plus separable residuals for nonuniform row/column spacing."""
    rows, cols = shape
    yy, xx = np.indices(shape)
    grid = np.stack((xx, yy), axis=-1)
    center = (np.array([cols, rows]) - 1) / 2
    a = np.column_stack([ij - center, np.ones(len(ij))])
    target = xy - xy.mean(0)
    z = np.zeros_like(a)
    design = np.vstack(
        [
            np.column_stack((a, z, -a[:, :2] * target[:, 0:1])),
            np.column_stack((z, a, -a[:, :2] * target[:, 1:2])),
        ]
    )
    # Fall back to an affine fit for very few observations or a degenerate design.
    if np.linalg.matrix_rank(a) < 3:
        return None
    use_h = len(ij) >= 7 and np.linalg.matrix_rank(design) == 8
    weights = score.copy()
    pred = None
    for _ in range(4):
        w = np.tile(weights, 2)
        params = np.linalg.lstsq(
            design[:, : 8 if use_h else 6] * w[:, None],
            target.T.ravel() * w,
            rcond=None,
        )[0]
        denom = 1 + (grid - center) @ params[6:] if use_h else np.ones(shape)
        if denom.min() < 0.36 or denom.max() > 1.75:
            use_h = False
            continue
        pred = (
            (grid - center) @ params[:6].reshape(2, 3)[:, :2].T
            + params[:6].reshape(2, 3)[:, 2]
        ) / denom[..., None] + xy.mean(0)
        err = np.linalg.norm(xy - pred[ij[:, 1], ij[:, 0]], axis=1) / pitch
        weights = score * np.minimum(1, 0.20 / np.maximum(err, 1e-4))
    if pred is None:
        return None
    # Estimate repeated spacing offsets without forcing every site onto a rigid lattice.
    for axis, n in ((0, cols), (1, rows)):
        res = xy - pred[ij[:, 1], ij[:, 0]]
        for i in range(n):
            mask = ij[:, axis] == i
            if mask.sum() >= 2:
                correction = np.median(res[mask], axis=0)
                pred[grid[..., axis] == i] += correction * 0.8
    return pred


def _evidence(photo, centers):
    """Measure both polarities. A flat patch is not evidence for removing a slot."""
    gray = np.asarray(photo.convert("L"))
    spacing = local_spacing(centers)
    yy, xx = np.mgrid[-0.44:0.44:33j, -0.44:0.44:33j].reshape(2, -1)
    x = np.rint(centers[..., 0, None] + xx * spacing[..., None]).astype(int)
    y = np.rint(centers[..., 1, None] + yy * spacing[..., None]).astype(int)
    patch = gray[y.clip(0, gray.shape[0] - 1), x.clip(0, gray.shape[1] - 1)]
    radius = np.hypot(xx, yy)
    core = patch[..., radius <= 0.25]
    background = np.median(patch[..., radius > 0.40], axis=2, keepdims=True)
    flat = (np.ptp(core, axis=2) < 5) & (
        np.abs(np.median(core, axis=2) - background[..., 0]) < 14
    )
    lo, hi = np.percentile(patch[..., radius < 0.36] - background, [0.5, 99.5], axis=2)
    return flat, hi, -lo


def _panel(size, centers, conf):
    """A tightly cropped panel has half a pitch to all four edges."""
    rows, cols = conf.shape
    yy, xx = np.indices((rows, cols))
    best = None
    for top, bottom, left, right in (
        (0, 0, 0, 0),
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (0, 0, 0, 1),
    ):
        h, w = rows + top + bottom, cols + left + right
        if max(h, w) > 32 or h * w > 384:
            continue
        pitch = np.array(size) / [w, h]
        if pitch.max() > pitch.min() * 1.18:
            continue
        indices = np.stack((xx + left, yy + top), axis=-1)
        error = np.linalg.norm(centers / pitch - indices - 0.5, axis=-1)
        # Only apply the panel prior if the whole detection agrees with it.
        if np.percentile(error, 90) > 0.19 or error.mean() > 0.12:
            continue
        if best is None or error.mean() < best[0]:
            best = error.mean(), h, w, top, left
    if best is None:
        return centers, conf
    _, h, w, top, left = best
    panel = (np.indices((h, w))[::-1].transpose(1, 2, 0) + 0.5) * (
        np.array(size) / [w, h]
    )
    scores = np.zeros((h, w), float)
    sl = np.s_[top : top + rows, left : left + cols]
    panel[sl] += 0.35 * (centers - panel[sl])
    scores[sl] = conf
    return panel, scores


def _postprocess(photo, centers, conf):
    """Preserve unobserved positions, including at a row's ends, after detection."""
    centers, conf = _panel(photo.size, centers, conf)
    flat, bright, dark = _evidence(photo, centers)
    # A repeated, opposite-contrast row of writing near a rim can mimic another
    # grid line. Require actual contradictory ink, never just a lack of signal.
    if np.sum(bright) < np.sum(dark):
        bright, dark = dark, bright
    ink = (dark > 12) & (dark > 2.4 * np.maximum(3, bright)) & ~flat
    keep = [slice(None), slice(None)]
    suspect = False
    if np.mean(bright > dark * 1.5) > 0.52:
        for axis in (0, 1):
            if centers.shape[axis] < 4:
                continue
            edge = ink.mean(1 - axis)
            start = int(edge[0] >= 0.6)
            stop = len(edge) - int(edge[-1] >= 0.6)
            suspect |= bool(start or stop < len(edge))
            keep[axis] = slice(start, stop)
    sl = tuple(keep)
    centers, conf, flat = centers[sl].copy(), conf[sl].copy(), flat[sl]
    inferred = (conf == 0) | flat
    # For a missing position use nearby *observed* neighbors on the same line.
    # This step never alters the grid dimensions. Avoid propagating a guess.
    original = centers.copy()
    for row, col in np.argwhere(inferred):
        estimates = []
        for axis, i, j in [(0, row, col), (1, col, row)]:
            line = np.moveaxis(original, axis, 0)[:, j]
            seen = np.flatnonzero(~np.moveaxis(inferred, axis, 0)[:, j])
            before, after = seen[seen < i], seen[seen > i]
            if len(before) and len(after):
                a, b = before[-1], after[0]
                estimates.append(line[a] + (line[b] - line[a]) * ((i - a) / (b - a)))
        if estimates:
            centers[row, col] = 0.25 * original[row, col] + 0.75 * np.mean(
                estimates, axis=0
            )
    return centers, conf, inferred, suspect


def _locate_view(photo):
    """Return oriented pixel centers and review information, or None on insufficient evidence."""
    return _decode(photo, _detect(photo))


def _decode(photo, det):
    """Decode raw peaks, retaining the same detections for the spacing check."""
    if det is None:
        return None
    xy, scores, pitch, skew, sides, offset, dims = det
    if len(xy) < 4 or np.count_nonzero(scores >= 0.45) < 3:
        return None
    ids, ij = _addresses(xy, scores, pitch, skew)
    if len(ids) < 4:
        return None
    ids, ij = _trim(ids, ij, scores, sides)
    cols, rows = map(int, ij.max(0) + 1)
    if not (2 <= cols <= 32 and 2 <= rows <= 32 and rows * cols <= 384):
        return None
    if len(ids) < 0.42 * rows * cols or scores[ids].mean() < 0.38:
        return None
    step = pitch[ids].min(1)
    fitted = _projective(ij, xy[ids], scores[ids], step, (rows, cols))
    if fitted is None:
        return None
    col, row = ij.T
    residual = xy[ids] - fitted[row, col]
    error = np.linalg.norm(residual, axis=1) / step
    accepted = error < 0.42
    if accepted.sum() < max(4, 0.45 * rows * cols):
        return None
    conf = np.zeros((rows, cols), float)
    conf[row[accepted], col[accepted]] = scores[ids[accepted]]
    fitted[row, col] += (
        residual * (0.55 * accepted * np.clip(scores[ids] / 0.6, 0, 1))[:, None]
    )
    centers = (fitted - offset) * np.array(photo.size) / dims
    if not np.isfinite(centers).all():
        return None
    centers, conf, inferred, suspect = _postprocess(photo, centers, conf)
    if (
        not np.all(np.isfinite(centers))
        or np.any(centers < 0)
        or np.any(centers >= photo.size)
        or np.any(np.diff(centers[..., 0], axis=1) <= 0)
        or np.any(np.diff(centers[..., 1], axis=0) <= 0)
    ):
        return None
    spacing = local_spacing(centers)
    if np.min(spacing) < 10:
        return None
    boundary = []
    for k in range(4):
        pos = ij[:, k // 2]
        edge = pos == (pos.max() if k % 2 else 0)
        boundary.append(np.mean(sides[ids[edge], k]))
    review = (
        suspect
        or min(boundary) < 0.42
        or np.mean(conf < 0.50) > 0.2
        or error.mean() > 0.16
        or np.any(inferred.all(0))
        or np.any(inferred.all(1))
        or scores[ids].sum() < 0.83 * scores.sum()
    )
    return {
        "centers": centers,
        "scores": conf,
        "inferred": inferred,
        "review": bool(review),
        "model": MODEL,
    }


def _panel_views(panel, step):
    """Check the independent frame against two orientations of the detector."""
    shape = (panel.height // step, panel.width // step)
    expected = np.indices(shape)[::-1].transpose(1, 2, 0) + 0.5
    accepted = []
    for mode in (
        None,
        Image.Transpose.FLIP_LEFT_RIGHT,
        Image.Transpose.ROTATE_90,
        Image.Transpose.FLIP_TOP_BOTTOM,
    ):
        prediction = _locate_view(panel if mode is None else panel.transpose(mode))
        if prediction is None:
            continue
        centers, scores, inferred = (
            prediction[k] for k in ("centers", "scores", "inferred")
        )
        if mode == Image.Transpose.FLIP_LEFT_RIGHT:
            centers = centers[:, ::-1] * [-1, 1] + [panel.width, 0]
            scores, inferred = scores[:, ::-1], inferred[:, ::-1]
        elif mode == Image.Transpose.ROTATE_90:
            centers = np.rot90(centers, -1)[..., ::-1] * [-1, 1] + [panel.width, 0]
            scores, inferred = np.rot90(scores, -1), np.rot90(inferred, -1)
        elif mode == Image.Transpose.FLIP_TOP_BOTTOM:
            centers = centers[::-1] * [1, -1] + [0, panel.height]
            scores, inferred = scores[::-1], inferred[::-1]
        if scores.shape != shape or inferred.mean() > 0.55:
            continue
        error = np.abs(centers / step - expected).max(axis=2)
        if error.max() > 0.36 or np.percentile(error, 90) > 0.21:
            continue
        current = dict(prediction, centers=centers, scores=scores, inferred=inferred)
        for other in accepted:
            residual = np.linalg.norm(other["centers"] - centers, axis=2) / step
            if np.percentile(residual, 90) <= 0.23:
                # Keep scores and flags paired with the selected view, in original row order.
                result = max((other, current), key=lambda p: p["scores"].mean())
                result["review"] |= bool(residual.max() > 0.25 or len(accepted) > 1)
                return result
        accepted.append(current)
    return None


def locate(photo):
    """Prefer confirmed printed boundaries, otherwise check recurring center spacings."""
    nodes = printed_grid.find_nodes(photo)
    if nodes is None:
        det = _detect(photo)
        return grid_spacing.refine(
            photo,
            det,
            _decode(photo, det),
            detect=_detect,
            projective=_projective,
            model=MODEL,
        )
    original = _locate_view(photo)
    panel, step = printed_grid.rectify(photo, nodes)
    # An empty printed template can itself excite the network on the raw image.
    rows, cols = np.array(nodes.shape[:2]) - 1
    # A gentle reflection over a blank panel can span many gray levels.
    # Look for local contrast inside cells, away from frame and rule strokes.
    pixels = np.asarray(panel, dtype=np.float32)
    residual = pixels - ndi.gaussian_filter(pixels, step * 0.04)
    interior = residual.reshape(rows, step, cols, step)
    pad = max(2, step // 8)
    if np.max(np.ptp(interior[:, pad:-pad, :, pad:-pad], axis=(1, 3))) < 6:
        return None
    result = _panel_views(panel, step)
    if result is not None:
        xy = printed_grid.back_project(nodes, result["centers"], step)
        try:
            square_tiles(xy, photo.size, nodes)
        except ValueError:
            pass  # A small or distorted cell cannot be sampled safely.
        else:
            result.update(centers=xy, grid_nodes=nodes)
            result["review"] |= original is None or original["scores"].shape != (
                rows,
                cols,
            )
            return result
    # Never create a layout from lines alone.
    if original is not None:
        original["review"] = True
    return original
