import numpy as np
from scipy.optimize import linear_sum_assignment


def combine(unet, yolo):
    # One-to-one pairs get a consensus bonus. Unpaired candidates retain half of their score.
    pairs = []
    used = set()
    taken = set()
    if unet and yolo:
        a, b = np.asarray(unet), np.asarray(yolo)
        sep = np.linalg.norm(a[:, None, :2] - b[None, :, :2], axis=2)
        scale = np.minimum(a[:, None, 2], b[None, :, 2])
        valid = (sep <= np.maximum(2, 0.86 * scale)) & (np.maximum(a[:, None, 2], b[None, :, 2]) < 2.2 * scale)
        i, j = linear_sum_assignment(np.where(valid, sep - 1.2 * (a[:, None, 3] + b[None, :, 3]), 1e6))
        for x, y in zip(i, j):
            if not valid[x, y]:
                continue
            u, v = a[x], b[y]
            avg = (u + v) / 2
            avg[3] = min(1.0, avg[3] + 0.10)
            pairs.append(avg.tolist())
            used.add(x)
            taken.add(y)
    for source, skip in ((unet, used), (yolo, taken)):
        pairs.extend([[x, y, r, s * 0.5] for i, (x, y, r, s) in enumerate(source) if i not in skip])
    picks = []
    for p in sorted(pairs, key=lambda a: -a[3]):
        if not any((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 < (0.42 * (p[2] + q[2])) ** 2 for q in picks):
            picks.append(p)
    return picks
