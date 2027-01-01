"""Locked second stress suite using the same 32 held-out photos, five variants each."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import CubicHermiteSpline
from scipy.ndimage import gaussian_filter1d, map_coordinates

if __package__:
    from . import benchmark
else:
    import benchmark

SEED = 271828183
CASES = ("perspective", "uneven", "missing_column", "glare", "rim")


def project(point, camera):
    axes = point @ camera[:, :2].T + camera[:, 2]
    return axes[..., :2] / axes[..., 2:]


def tilt(photo, grid, rng):
    """Rotate the plane in 3-D, project it with a pinhole camera, fit the canvas."""
    w, h = photo.size
    angle = rng.uniform(-np.pi, np.pi)
    tx, ty = np.array([np.cos(angle), np.sin(angle)]) * np.deg2rad(rng.uniform(27, 39))
    sx, sy, sz = np.sin([tx, ty, rng.uniform(-0.075, 0.075)])
    cx, cy, cz = np.cos(tx), np.cos(ty), np.sqrt(1 - sz**2)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    camera = rz @ ry @ rx
    camera[2, :2] /= rng.uniform(1.05, 1.35) * np.hypot(w, h)
    camera[:, 2] = [0, 0, 1]
    camera = camera @ np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]])
    corners = project(np.array([[0, 0], [w, 0], [w, h], [0, h]]), camera)
    scale = 0.96 * np.min(photo.size / np.ptp(corners, axis=0))
    x, y = (np.array(photo.size) - scale * (corners.max(0) + corners.min(0))) / 2
    camera = np.array([[scale, 0, x], [0, scale, y], [0, 0, 1]]) @ camera
    inv = np.linalg.inv(camera)
    color = tuple(np.median(np.asarray(photo)[::7, ::7], axis=(0, 1)).astype(int))
    warped = photo.transform(
        photo.size,
        Image.Transform.PERSPECTIVE,
        (inv / inv[2, 2]).ravel()[:8],
        resample=Image.Resampling.BICUBIC,
        fillcolor=color,
    )
    return warped, project(grid, camera)


def uneven(photo, grid, rng):
    """Random row/column shifts. Unit derivative at knots keeps local shape."""
    target, coords = grid.copy(), []
    for axis, size in enumerate(photo.size):
        mids = grid[..., axis].mean(axis=axis)
        knots = np.r_[0, mids, size]
        widths = np.diff(knots)
        sign = rng.permutation(np.arange(len(mids)) % 2) * 2 - 1
        shift = (
            sign
            * rng.uniform(0.12, 0.24, len(mids))
            * np.minimum(widths[:-1], widths[1:])
        )
        spline = CubicHermiteSpline(
            knots, knots + np.r_[0, shift, 0], np.ones_like(knots)
        )
        target[..., axis] = spline(grid[..., axis])
        u = np.linspace(0, size, 8 * size + 1)
        v = spline(u)
        if np.min(np.diff(v)) <= 0:
            raise ValueError("Non-invertible warp")
        coords.append(np.interp(np.arange(size) + 0.5, v, u) - 0.5)
    xx, yy = np.meshgrid(*coords)
    warped = [
        map_coordinates(c, [yy, xx], order=1, mode="nearest") for c in photo.split()
    ]
    return Image.fromarray(np.stack(warped, axis=2)), target


def missing_column(rgb, grid, rng):
    """Replace an interior strip with background sampled along both adjacent gaps."""
    col = rng.integers(1, grid.shape[1] - 1)
    base = grid[0, col]
    step = grid[0, 1] - grid[0, 0]
    down = grid[1, 0] - grid[0, 0]
    inverse = np.linalg.inv(np.column_stack((step, down)))
    y, x = np.ogrid[: rgb.shape[0], : rgb.shape[1]]
    dx, dy = x + 0.5 - base[0], y + 0.5 - base[1]
    u = inverse[0, 0] * dx + inverse[0, 1] * dy
    v = inverse[1, 0] * dx + inverse[1, 1] * dy
    d = np.maximum(np.abs(u), np.maximum(-v, v - grid.shape[0] + 1))
    region = d < 0.50
    alpha = np.minimum(1, (0.50 - d[region]) / 0.04)
    # Denoise the two edge profiles before filling the whole column by interpolation.
    rows = np.linspace(-0.5, grid.shape[0] - 0.5, grid.shape[0] * 100 + 1)
    a, b = np.meshgrid(rows, [-0.50, -0.48, -0.46, 0.46, 0.48, 0.50])
    samples = base + a[..., None] * down + b[..., None] * step - 0.5
    noise = rng.normal(0, 1.5, len(alpha))
    for channel in rgb.transpose(2, 0, 1):
        profile = map_coordinates(
            channel, [samples[..., 1], samples[..., 0]], order=1, mode="nearest"
        )
        profiles = np.median(profile.reshape(2, 3, -1), axis=1)
        left, right = (
            np.interp(v[region], rows, wave)
            for wave in gaussian_filter1d(profiles, 8, axis=1)
        )
        fill = left + (right - left) * (u[region] + 0.5) + noise
        channel[region] += alpha * (fill - channel[region])


def reflect(rgb, rng):
    """Pair of displaced, soft-edged specular reflections with clipped cores."""
    h, w = rgb.shape[:2]
    y, x = np.ogrid[:h, :w]
    x = (x.astype("f") + 0.5) / w - rng.uniform(0.3, 0.7)
    y = (y.astype("f") + 0.5) / h - rng.uniform(0.33, 0.67)
    theta = rng.uniform(-np.pi, np.pi)
    c, s = np.cos(theta), np.sin(theta)
    a, b = c * x + s * y, c * y - s * x
    for offset, size in ((0, 1), (0.17, 0.62)):
        distance = (a / (0.18 * size)) ** 2 + ((b - offset) / (0.077 * size)) ** 2
        light = 225 / (1 + distance**4) + 60 * np.exp(-distance / 3)
        rgb += light[..., None]


def rim(rgb, rng):
    """An off-center elliptical rim with directional highlights and edge shading."""
    h, w = rgb.shape[:2]
    y, x = np.ogrid[:h, :w]
    x = x.astype("f") + 0.5 - w * rng.uniform(0.40, 0.60)
    y = y.astype("f") + 0.5 - h * rng.uniform(0.4, 0.6)
    theta = rng.uniform(-np.pi, np.pi)
    c, s = np.cos(theta), np.sin(theta)
    a, b = c * x + s * y, (c * y - s * x) / rng.uniform(0.79, 0.94)
    radius = np.hypot(a, b)
    d = (radius - max(w, h) * rng.uniform(0.49, 0.56)) / min(w, h)
    angular = (a / (radius + 1)) ** 2
    reflection = (60 + 195 * angular) * np.exp(-((d / 0.012) ** 2))
    attenuation = 0.55 * np.exp(-(((d + 0.024) / 0.009) ** 2)) + 0.5 * np.clip(
        12 * d, 0, 1
    )
    rgb *= 1 - attenuation[..., None]
    rgb += reflection[..., None]


def generate(name, photo, grid):
    for case in CASES:
        digest = hashlib.sha256(f"{SEED}|{name}|{case}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        if case == "perspective":
            image, target = tilt(photo, grid, rng)
        elif case == "uneven":
            image, target = uneven(photo, grid, rng)
        else:
            rgb = np.array(photo, dtype=np.float32)
            if case == "missing_column":
                missing_column(rgb, grid, rng)
            elif case == "glare":
                reflect(rgb, rng)
            else:
                rim(rgb, rng)
            image = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
            target = grid
        if not np.all((target >= 0) & (target < image.size)):
            raise ValueError(f"Out-of-frame reference: {name}/{case}")
        yield case, image, target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=benchmark.ROOT / "outputs" / "confirm"
    )
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--baseline-cache", type=Path)
    args = parser.parse_args()
    benchmark.run(
        args.out,
        args.baseline_only,
        args.baseline_cache,
        generate=generate,
        cases=CASES,
    )
