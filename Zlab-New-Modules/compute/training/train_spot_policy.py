"""Rebuild the small CPU policies from the annotated photo manifest. Run from compute/."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage as ndi
from tools import spot_lab as lab
from tools import spot_policy as policy


def reinforce(episodes, seed, steps=1200):
    """One-step REINFORCE, with an action-independent expected return baseline."""
    rng = np.random.default_rng(seed)
    width = episodes[0][0].shape[-1]
    n = len(episodes)
    max_actions = max(len(x) for x, _ in episodes)
    features = np.zeros((n, max_actions, width))
    returns = np.zeros((n, max_actions))
    mask = np.zeros((n, max_actions), dtype=bool)
    for i, (x, reward) in enumerate(episodes):
        features[i, : len(x)] = x
        returns[i, : len(x)] = reward
        mask[i, : len(x)] = True
    w = np.zeros(width)
    m = v = 0
    for step in range(1, steps + 1):
        batch = rng.integers(n, size=96)
        x, r = features[batch], returns[batch]
        logits = np.where(mask[batch], x @ w, -np.inf)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        # Sample one action per image. Only that action's advantage contributes to the update.
        chosen = (probs.cumsum(axis=1) < rng.random((len(x), 1))).sum(axis=1)
        idx = np.arange(len(x)), chosen
        advantage = r[idx] - (probs * r).sum(axis=1)
        grad = x[idx] - np.einsum("ij,ijk->ik", probs, x)
        g = (advantage[:, None] * grad).mean(axis=0) - 0.00035 * w
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g**2
        w += 0.047 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    return w.round(7).tolist()


def generated_plate(seed):
    rng = np.random.default_rng(seed)
    rows, cols = rng.integers(3, 9, 2)
    pitch = int(rng.integers(44, 76))
    pad = int(rng.uniform(0.51, 1.4) * pitch)
    image = Image.new("L", (2 * pad + (cols - 1) * pitch, 2 * pad + (rows - 1) * pitch), 80)
    draw = ImageDraw.Draw(image)
    y, x = np.indices((rows, cols))
    grid = pad + np.stack((x, y), axis=-1) * pitch
    if seed % 3 == 0:
        for axis in range(2):
            for offset in range(pad - pitch // 2, image.size[axis], pitch):
                line = [0, 0, *image.size]
                line[axis] = line[axis + 2] = offset
                draw.line(line, fill=132, width=2)
    for i, row in enumerate(grid):
        for j, (x, y) in enumerate(row):
            if seed % 4 == 0 and i >= rows * 0.6 and j >= cols / 2:
                continue
            if j == cols - 1 and i != 1 and seed % 5 == 0:
                continue
            faint_row = seed % 3 != 1 and i == rows - 1
            solid = (i + j) % 3 == 0 and j != cols - 1 and not faint_row
            radius = pitch * (rng.uniform(0.19, 0.35) if solid else rng.uniform(0.022, 0.052))
            total = 1 if solid else int(rng.integers(2, 28) if j != cols - 1 else rng.integers(1, 5))
            if faint_row:
                total = rng.integers(1, 7)
            for _ in range(total):
                a, b = (x, y) + rng.uniform(-1, 1, 2) * pitch * (0.04 if solid else 0.22)
                draw.ellipse((a - radius, b - radius, a + radius, b + radius), fill=int(rng.integers(145, 221)))
    noisy = np.asarray(image) + rng.normal(0, 1.4, (image.height, image.width))
    return Image.fromarray(np.uint8(noisy)), grid, pitch


def load_photo(folder, record):
    path = folder / "photos" / (record["id"] + ".png")
    if sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"Unexpected training image: {path}")
    return lab.read_photo(path).convert("L")


def grid_episode(example):
    photo, reference, pitch, sign, augment = example
    target_size = np.array(photo.size)
    photo.thumbnail((640, 640))
    scale = np.array(photo.size) / target_size
    reference = reference * scale
    pitch *= min(scale)
    residual, noise = lab.foreground(np.asarray(photo))
    actions = list(policy.proposals(residual, noise, lab.lattice, lab.islands, augment=augment))
    if not actions:
        return None
    features, rewards = [], []
    for vector, grid, _, polarity in actions:
        features.append(vector)
        if polarity != sign:
            rewards.append(-1.0)
            continue
        dist = np.linalg.norm(grid.reshape(-1, 2)[:, None] - reference.reshape(-1, 2), axis=2) / pitch
        # Both omissions and extra rows reduce the symmetric center matching reward.
        match = np.maximum(0, 1 - (dist / 0.36) ** 2)
        quality = (match.max(axis=0).sum() + match.max(axis=1).sum()) / (sum(dist.shape))
        rewards.append(quality - 0.62 + 0.65 * (grid.shape == reference.shape and quality > 0.50))
    return np.stack(features), np.array(rewards)


def train_grid(folder, records, workers):
    def examples(augment):
        for record in records:
            image = load_photo(folder, record)
            grid, pitch = lab.manual_grid(record, np.array(image.size))
            yield image, grid, pitch, record["polarity"], False
        for seed in range(160):
            image, grid, pitch = generated_plate(seed)
            sign = 1 if seed % 2 else -1
            yield (image if sign == 1 else ImageOps.invert(image)), grid, pitch, sign, augment and seed % 4 == 0

    with ThreadPoolExecutor(workers) as pool:
        # Mix the ordinary and truncated-grid policies to retain sensitivity to blank borders.
        models = []
        for augment in (False, True):
            episodes = [item for item in pool.map(grid_episode, examples(augment)) if item is not None]
            print("Grid episodes", len(episodes), "augmented", augment, flush=True)
            models.append(reinforce(episodes, 727, 1700))
    return np.average(models, axis=0, weights=[0.75, 0.25]).round(7).tolist()


def generated_cell(seed):
    """Independent spot crops with known counts, irregular spacing, blur and grid-line artefacts."""
    rng = np.random.default_rng(seed)
    r = int(rng.integers(16, 78))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    amplitude = rng.uniform(40, 155)
    signal = np.zeros_like(xx, dtype=float)
    kind = seed % 10
    target = 0
    if kind in (2, 3):
        support = xx**2 + yy**2 < (rng.uniform(0.40, 0.74) * r) ** 2
        signal[support] = amplitude * rng.uniform(0.75, 1, support.sum())
        target = "confluent"
    elif kind >= 4:
        size = max(1.8, rng.uniform(0.058, 0.136) * r)
        requested = int(rng.integers(1, 17))
        centers = []
        for x, y in rng.uniform(-0.68, 0.68, (160, 2)) * r:
            if np.hypot(x, y) > 0.72 * r or any(np.hypot(x - a, y - b) < 1.85 * size for a, b in centers):
                continue
            centers.append((x, y))
            signal[(xx - x) ** 2 + (yy - y) ** 2 <= size**2] = amplitude * rng.uniform(0.74, 1)
            if len(centers) == requested:
                break
        target = len(centers)
    if kind == 4:
        # Random overlapping blobs: no reliable individual count.
        for x, y in rng.uniform(-0.55, 0.55, (105, 2)) * r:
            signal[(xx - x) ** 2 + (yy - y) ** 2 <= (0.085 * r) ** 2] = amplitude * rng.uniform(0.7, 1)
        target = "review"
    if kind == 1 or seed % 7 == 0:
        line = np.abs(yy - rng.uniform(-0.18, 0.18) * xx - rng.uniform(-0.8, 0.8) * r)
        signal = np.maximum(signal, (line < max(0.7, rng.uniform(0.015, 0.052) * r)) * amplitude * 0.64)
    pixels = 65 + ndi.gaussian_filter(signal, rng.uniform(0.42, 1.12)) + rng.normal(0, 1.45, signal.shape)
    sign = 1 if rng.random() < 0.5 else -1
    image = np.uint8(pixels.clip(0, 255))
    return (image if sign == 1 else 255 - image, (r, r), r, sign, 6.0), target


def annotated_cells(folder, record):
    image = load_photo(folder, record)
    grid, spacing = lab.manual_grid(record, np.array(image.size))
    gray = np.asarray(image)
    image.thumbnail((640, 640))
    _, noise = lab.foreground(np.asarray(image))
    for address, target in record.get("labels", {}).items():
        row, col = map(int, address.split(","))
        center = grid[row - 1, col - 1]
        yield address, (gray, center, spacing * 0.46, record["polarity"], noise), target


def cell_episode(args, target):
    actions = policy.cell_actions(*args, lab.inspect_spot(*args))
    if actions is None:
        return None
    features, readings = actions
    rewards = []
    for state, marks in readings:
        output = len(marks) if state == "counted" else (0 if state == "empty" else state)
        if output == target:
            reward = 1.0
        elif state == "review":
            reward = -0.12
        elif state == "counted" and isinstance(target, int) and target > 0:
            reward = -0.55 - min(0.45, abs(output - target) / target)
        else:
            reward = -1.0
        rewards.append(reward)
    return features, np.array(rewards)


def train_cells(folder, records):
    episodes = [cell_episode(*generated_cell(seed)) for seed in range(680)]
    real = [
        cell_episode(args, target)
        for record in records
        if record.get("labels")
        for _, args, target in annotated_cells(folder, record)
    ]
    print("Spot crops", len(real), "synthetic", len(episodes), flush=True)
    return reinforce([x for x in episodes + real * 4 if x is not None], 509)


def manifest(folder):
    records = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
    if len({r["sha256"] for r in records}) != len(records):
        raise ValueError("Duplicate photos in manifest")
    if {r["split"] for r in records} != {"train", "test"}:
        raise ValueError("Expected separate train and test records")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path(policy.__file__).with_suffix(".json"))
    options = parser.parse_args()
    train = [r for r in manifest(options.folder) if r["split"] == "train"]
    start = time.perf_counter()
    weights = {
        "grid": train_grid(options.folder, train, options.workers),
        "cell": train_cells(options.folder, train),
    }
    options.output.write_bytes((json.dumps(weights, allow_nan=False) + "\n").encode("utf-8"))
    print(
        f"{len(train)} photos, elapsed {time.perf_counter() - start:.1f}s, {options.output.stat().st_size} bytes"
    )


if __name__ == "__main__":
    main()
