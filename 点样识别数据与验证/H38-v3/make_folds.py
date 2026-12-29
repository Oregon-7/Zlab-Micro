"""Freeze one paired 5-fold design. Inspect source and count strata only, never predictions."""

import csv
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset.zip"
DIGEST = "b050cc8676d965cd78279d904aa8be73b35bf3bc41abd34c4cd9ca89a7dcd6b9"
SEED = 122803
K = 5


def role(assignment, k):
    if assignment == k:
        return "test"
    if assignment == k % K + 1:
        return "val"
    return "train"


def balanced(rows, grouped):
    rng = np.random.default_rng(SEED + int(grouped))
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[r["group"]].append(i)
    # Match numbers of tiles, H-source tiles, objects, blanks, and count bands.
    n = np.array([len(r["marks"]) for r in rows])
    h = np.array([r["group"].startswith("H") for r in rows])
    x = np.column_stack(
        [np.ones(len(n)), h, n, n == 0, (n > 0) & (n <= 5), (n > 5) & (n <= 14), n > 14, h * n]
    ).astype(float)
    scale = np.array([0.65, 1.7, 21, 1, 3, 3, 3, 25])
    goal = x.sum(0) / K
    # Each photo is either indivisible, or distributed as evenly as possible across bins.
    # Propose 12000 feature-balanced assignments without model feedback.
    reps = 12000
    candidates = np.empty((reps, len(rows)), np.int8)
    totals = np.zeros((reps, K, len(scale)))
    axis = np.arange(reps)
    for group in sorted(by, key=lambda g: -len(by[g])):
        idx = by[group]
        if grouped:
            order = rng.random((reps, K)) * 0.1 + totals[:, :, 0]
            fold = order.argmin(axis=1)
            candidates[:, idx] = fold[:, None]
            totals[axis, fold] += x[idx].sum(0)
        else:
            # Balanced remainder allocation, with independent shuffles inside each photo.
            order = np.argsort(totals[:, :, 0] + rng.random((reps, K)) * 0.75, axis=1)
            inds = order[:, np.arange(len(idx)) % K]
            perm = np.argsort(rng.random((reps, len(idx))), axis=1)
            assignment = np.take_along_axis(inds, perm, axis=1)
            candidates[:, idx] = assignment
            for j, col in enumerate(idx):
                totals[axis, assignment[:, j]] += x[col]
    score = np.square((totals - goal) / scale).sum((1, 2))
    # Require at least two labeled negatives in each bin in both designs.
    score[totals[:, :, 3].min(axis=1) < 2] = np.inf
    assert np.isfinite(score).any()
    select = int(score.argmin())
    fold = candidates[select] + 1
    print(
        "photo" if grouped else "tile",
        "size,H,marks,blank,1-5,6-14,15+,H marks",
        totals[select].astype(int).tolist(),
    )
    for ids in by.values():
        c = np.bincount(fold[ids], minlength=6)[1:]
        if grouped:
            assert np.count_nonzero(c) == 1
        else:
            assert c.max() - c.min() <= 1
    return {r["name"]: int(v) for r, v in zip(rows, fold, strict=True)}


def main():
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == DIGEST
    with zipfile.ZipFile(DATA) as z:
        rows = json.loads(z.read("index.json"))
        for r in rows:
            assert hashlib.sha256(z.read(r["name"] + ".png")).hexdigest() == r["sha256"]
    assert len(rows) == len({r["sha256"] for r in rows}) == len({r["name"] for r in rows}) == 389
    assert sum(len(r["marks"]) for r in rows) == 4027
    assert len({r["group"] for r in rows}) == 54
    modes = {m: balanced(rows, m == "photo") for m in ["tile", "photo"]}
    plan = {"seed": SEED, "sha256": DIGEST, "folds": modes}
    manifest = []
    for r in rows:
        line = {
            "tile_name": r["name"],
            "photo_id": r["group"],
            "gt": len(r["marks"]),
            "crop_sha256": r["sha256"],
        }
        for mode, d in modes.items():
            line[mode + "_test_fold"] = d[r["name"]]
            for k in range(1, K + 1):
                line[mode + str(k)] = role(d[r["name"]], k)
            assert Counter(line[mode + str(k)] for k in range(1, 6)) == {"train": 3, "test": 1, "val": 1}
        manifest.append(line)
    for mode, d in modes.items():
        for k in range(1, K + 1):
            groups = {
                p: {r["group"] for r in rows if role(d[r["name"]], k) == p} for p in ("train", "val", "test")
            }
            same = sum(r["group"] in groups["train"] for r in rows if d[r["name"]] == k)
            if mode == "photo":
                assert sum(map(len, groups.values())) == 54 and same == 0
            print(
                mode,
                k,
                "overlap train-source test tiles",
                same,
                "H30,H36",
                [r["name"] for r in rows if d[r["name"]] == k and r["group"] in ("H30", "H36")],
            )
    (ROOT / "folds.json").write_text(json.dumps(plan, indent=2), encoding="utf8", newline="\n")
    print("plan", hashlib.sha256((ROOT / "folds.json").read_bytes()).hexdigest())
    with (ROOT / "folds.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)


if __name__ == "__main__":
    main()
