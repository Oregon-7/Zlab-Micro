"""Deterministic image-plane transformations for the grid detector's training set."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def _load(folder, record, size):
    data = (folder / "photos" / (record["id"] + ".png")).read_bytes()
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError("Training image differs from manifest: " + record["id"])
    gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    h, w = gray.shape
    w, h = np.rint(np.array([w, h]) * size / max(w, h)).astype(int)
    small = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
    bg = int(np.median(small))
    image = np.full((size, size), bg, np.uint8)
    x, y = (size - w) // 2, (size - h) // 2
    image[y : y + h, x : x + w] = small
    a, b, c = np.asarray(record["anchors"]) * [w, h] + [x, y]
    rows, cols = record["rows"], record["cols"]
    i, j = np.indices((rows, cols))
    centers = (
        a
        + (b - a) * (j[..., None] / (cols - 1))
        + (c - a) * (i[..., None] / (rows - 1))
    )
    return image, centers.astype(np.float32), bg


def _synthetic(rng, size):
    """Simple geometry with variable density and empty sites, independent of the photos."""
    rows, cols = int(rng.integers(3, 13)), int(rng.integers(2, 11))
    pitch = size * rng.uniform(0.67, 0.99) / max(rows, cols)
    step = np.minimum(pitch * rng.uniform(0.8, 1.15, 2), size / np.array([cols, rows]))
    origin = (size - step * [cols, rows]) * rng.uniform(0.1, 0.9, 2) + step * 0.5
    centers = (
        origin + np.indices((rows, cols))[::-1].transpose(1, 2, 0) * step
    ).astype(np.float32)
    bg = int(rng.integers(15, 152))
    image = np.full((size, size), bg, np.uint8)
    radius = min(step) * rng.uniform(0.17, 0.37)
    # Vectorize random draws to keep worker overhead low on CPU.
    dots = np.rint(
        centers[..., None, :] + radius * rng.uniform(-0.75, 0.75, (rows, cols, 6, 2))
    ).astype(int)
    randoms = rng.random((rows * cols, 4))
    dots = dots.reshape(-1, 6, 2).tolist()
    for i, (x, y) in enumerate(np.rint(centers.reshape(-1, 2)).astype(int).tolist()):
        mode, count, brightness, scale = randoms[i]
        color = int(bg + (250 - bg) * (0.25 + 0.75 * brightness))
        if mode > 0.47:
            cv2.circle(
                image,
                (x, y),
                round(radius * (0.7 + 0.35 * scale)),
                color,
                -1,
                cv2.LINE_AA,
            )
        elif mode > 0.07:
            for p in dots[i][: 1 + int(6 * count)]:
                cv2.circle(
                    image, p, max(1, round(radius * 0.2)), color, -1, cv2.LINE_AA
                )
    return image, centers, bg


def _irregular(image, centers, rng):
    """Piecewise linear, invertible changes to the horizontal and vertical spacing."""
    size = image.shape[0]
    axes = []
    for dim, coords in enumerate((centers[..., 0].mean(0), centers[..., 1].mean(1))):
        step = np.diff(coords)
        varied = step * rng.uniform(0.67, 1.37, len(step))
        levels = coords[0] + varied.cumsum() * (step.sum() / varied.sum())
        old = np.r_[0, coords, size]
        new = np.r_[0, coords[0], levels, size]
        centers[..., dim] = np.interp(centers[..., dim], old, new)
        axes.append(np.interp(np.arange(size), new, old).astype(np.float32))
    return cv2.remap(image, *np.meshgrid(*axes), cv2.INTER_LINEAR), centers


def _project(image, centers, rng, bg):
    size = image.shape[0]
    middle = (size - 1) / 2
    for _ in range(6):
        offset = np.array([[1, 0, -middle], [0, 1, -middle], [0, 0, 1.0]])
        tilt = np.eye(3)
        tilt[:2] = cv2.getRotationMatrix2D(
            (0, 0), rng.uniform(-13, 13), rng.uniform(0.79, 1.24)
        )
        tilt[0, 1] += rng.uniform(-0.12, 0.12)
        tilt[2, :2] = rng.uniform(-0.49, 0.49, 2) / size
        back = np.eye(3)
        back[:2, 2] = middle
        matrix = back @ tilt @ offset
        points = cv2.perspectiveTransform(centers, matrix)
        # Fit even strong transforms without silently dropping a row or column.
        lo, hi = points.min((0, 1)), points.max((0, 1))
        scale = min(1.0, (size * 0.92) / max(hi - lo))
        if scale < 0.60:
            continue
        margin = size * 0.035
        shift = np.clip(
            rng.uniform(-0.07, 0.07, 2) * size + middle * (1 - scale),
            margin - scale * lo,
            size - margin - scale * hi,
        )
        matrix[:2] = matrix[:2] * scale + shift[:, None] * matrix[2]
        return (
            cv2.warpPerspective(image, matrix, (size, size), borderValue=bg),
            cv2.perspectiveTransform(centers, matrix),
        )
    return image, centers


def _overlay(image, rng):
    size = image.shape[0]
    if rng.random() < 0.30:
        center = tuple(np.rint(rng.uniform(0.37, 0.63, 2) * size).astype(int))
        radius = int(rng.uniform(0.38, 0.65) * size)
        cv2.circle(image, center, radius, int(rng.integers(30, 215)), 4, cv2.LINE_AA)
        cv2.circle(image, center, radius - 2, 242, 1, cv2.LINE_AA)
    if rng.random() < 0.31:
        glare = np.zeros_like(image)
        angle = int(rng.integers(0, 360))
        center = tuple(np.rint(rng.uniform(0.2, 0.8, 2) * size).astype(int))
        axes = tuple(np.rint(rng.uniform(0.15, 0.45, 2) * size).astype(int))
        cv2.ellipse(
            glare,
            center,
            axes,
            angle,
            0,
            int(rng.integers(25, 151)),
            int(rng.integers(120, 256)),
            int(rng.integers(2, 9)),
            cv2.LINE_AA,
        )
        image = cv2.add(image, cv2.GaussianBlur(glare, (5, 5), 1.1))
    return image


def _lens(image, centers, rng):
    """Random monotone coordinate maps with uneven local magnification."""
    size = image.shape[0]
    pixel = np.arange(size + 1, dtype=float)
    axes = []
    shifted = centers.copy()
    for axis in range(2):
        # Integrate a positive magnification field to keep the coordinates ordered.
        knots = np.linspace(0, size, int(rng.integers(3, 7)))
        slopes = rng.uniform(0.46, 1.58, len(knots))
        slopes[::2] *= rng.choice([0.74, 1.36])
        rate = np.interp(pixel[:-1], knots, slopes)
        rate = np.clip(rate / rate.mean(), 0.50, 1.75)
        mapped = np.r_[0, rate.cumsum()]
        mapped *= size / mapped[-1]
        shifted[..., axis] = np.interp(centers[..., axis], pixel, mapped)
        axes.append(np.interp(pixel[:-1], mapped, pixel).astype(np.float32))
    return cv2.remap(image, *np.meshgrid(*axes), cv2.INTER_LINEAR), shifted


def _streak(image, rng):
    """Overexposure, including narrow flares and soft extended highlights."""
    size = image.shape[0]
    yy, xx = np.ogrid[:size, :size]
    x0, y0 = rng.uniform(0.24, 0.76, 2) * size
    a = rng.uniform(0, np.pi)
    u = (xx - x0) * np.cos(a) + (yy - y0) * np.sin(a)
    v = (yy - y0) * np.cos(a) - (xx - x0) * np.sin(a)
    field = np.exp(-((u / rng.uniform(4, 18)) ** 2 + (v / rng.uniform(30, 125)) ** 2))
    return np.clip(image + rng.uniform(155, 350) * field, 0, 255).astype(np.uint8)


class Samples:
    """Access only explicit train records. Seed controls source and every augmentation."""

    def __init__(self, root, size=224, extended=False):
        self.extended = extended
        cv2.setNumThreads(1)
        self.size = size
        folder = Path(root) / "点样识别数据与验证"
        records = json.loads((folder / "labels.json").read_text(encoding="utf-8-sig"))
        training = [r for r in records if r["split"] == "train"]
        self.ids = [r["id"] for r in training]
        self._images = [_load(folder, r, size) for r in training]

    def sample(self, seed):
        rng = np.random.default_rng(seed)
        if rng.random() < 0.25:
            image, centers, bg = _synthetic(rng, self.size)
            source = "synthetic"
        else:
            index = int(rng.integers(len(self.ids)))
            source = self.ids[index]
            pixels, points, bg = self._images[index]
            image, centers = pixels.copy(), points.copy()
            if rng.random() < 0.13:
                return image, centers, source
        if centers.shape[1] >= 3 and rng.random() < (0.30 if self.extended else 0.21):
            col = int(rng.integers(1, centers.shape[1] - 1))
            v = np.median(np.diff(centers, axis=0), axis=(0, 1))
            u = np.median(np.diff(centers, axis=1), axis=(0, 1))
            first, last = centers[0, col] - 0.47 * v, centers[-1, col] + 0.47 * v
            strip = (
                np.array([first, first, last, last])
                + np.array([[-1], [1], [1], [-1]]) * 0.46 * u
            )
            cv2.fillConvexPoly(image, np.rint(strip).astype(np.int32), bg)
        if self.extended and rng.random() < 0.48:
            image, centers = _lens(image, centers, rng)
        elif rng.random() < 0.38:
            image, centers = _irregular(image, centers, rng)
        if rng.random() < 0.69:
            image, centers = _project(image, centers, rng, bg)
        if rng.random() < 0.22:
            image = 255 - image
        image = _overlay(image, rng)
        if self.extended and rng.random() < 0.38:
            image = _streak(image, rng)
        image = cv2.addWeighted(
            image, float(rng.uniform(0.72, 1.20)), image, 0, float(rng.uniform(-20, 20))
        )
        if rng.random() < 0.41:
            noise = rng.normal(0, rng.uniform(0.6, 4.0), image.shape).astype(np.float32)
            image = cv2.add(image, noise, dtype=cv2.CV_8U)
        return image, centers, source
