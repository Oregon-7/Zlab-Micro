"""Replay CPU localization on the 32 originals and suites A, B and C.

python grid_training/evaluate_fusion.py --suite all --out outputs/replay --verify

Only pixels are passed to each model. Each suite contains five changes to
each original and 72 synthetic inputs. A and B were seen during development.
C used new random draws but the same sources. Never pool these as independent
photographs. This replay excludes unpublished external and control images.
"""

import argparse
import csv
import json
import sys
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from grid_training import benchmark, confirm, spacing_check

# benchmark registers the repository compute package.
# isort: split
from tools import grid_locator
from tools.grid_boxes import square_tiles

SEEDS = {
    "A": (271828183, 1362395147),
    "B": (227321104, 395789817),
    "C": (417837191, 982373251),
}
MODELS = ("gridnet", "yolo", "fusion")
TOTALS = ("matched", "hits", "review", "silent_error", "no_result")
# Reference digests of the original v1.1 comparison, independent of this replay.
# Exact mode may differ across builds, particularly Pillow font rasterization.
EXPECTED = {
    "original": "91d55a57b62831d979a4831ef85ef48fb4dc85fba8bb5f3d200640720b452500",
    "A/variants": "dfe3c90562cc8a684cb832cd5517b7d99aeef22af2451fb64cc05decc8805f63",
    "A/synthetic": "282b6aff0d3f1c0fa91c5fb1f2dbf46327b565b1044df81d09b7b9dac6b96caa",
    "B/variants": "0fb32cec3c3c38da9f00e9f69c8e9686183704950e36f9c86bb74ed1e6ff0a61",
    "B/synthetic": "593d91125f60be820758a5c619747883975bfdb3417d2e58e7da9180b073cbab",
    "C/variants": "6f048411e7fbe4d0c70d25b11e0cf72a16d97ec0a75014d3cdd6c59f3f97c875",
    "C/synthetic": "8e9873b4925d12d34beb738eacfb1ecfb32b8f8da8483cb3d3f0b117e475a5d3",
}


def seeded(module, seed):
    """Use separate module instances so changing a seed never affects other runs."""
    spec = spec_from_file_location(module.__name__ + "_replay", module.__file__)
    copy = module_from_spec(spec)
    spec.loader.exec_module(copy)
    copy.SEED = seed
    return copy


def images(suite):
    if suite == "original":
        for split, name, photo, target in benchmark.evaluation_records():
            yield suite, split, name, "original", photo, target, None
        return
    variant = seeded(confirm, SEEDS[suite][0])
    synth = seeded(spacing_check, SEEDS[suite][1])
    for split, name, photo, target in benchmark.evaluation_records():
        for case, test, grid in variant.generate(name, photo, target):
            yield suite + "/variants", split, name, case, test, grid, None
    for i in range(72):
        photo, grid, gaps, ink = synth.generate(i)
        case = synth.SCENES[i % len(synth.SCENES)]
        yield suite + "/synthetic", "synthetic", str(i), case, photo, grid, (gaps, ink)


def score(fn, photo, target, masks):
    pred = fn(photo.copy())
    result = benchmark.measure(lambda _: pred, photo, target)
    result.pop("ms")
    result["no_result"] = pred is None
    result["silent_error"] = not result["matched"] and not result["review"]
    result["center_hash"] = ""
    result["ink_boxes"] = result["gaps_covered"] = "" if masks is None else 0
    if pred is not None:
        xy = pred["centers"]
        result["center_hash"] = sha256(
            np.round(xy, 5).astype("<f8").tobytes()
        ).hexdigest()
        if masks is not None:
            gaps, ink = masks
            boxes = square_tiles(xy, photo.size, pred.get("grid_nodes"))
            for k, tile in enumerate(boxes):
                left, top, right, bottom = tile["box"]
                result["ink_boxes"] += int(ink[top:bottom, left:right].any())
                if result["same_shape"]:
                    ij = divmod(k, xy.shape[1])
                    x, y = target[ij]
                    result["gaps_covered"] += int(
                        gaps[ij] and left <= x < right and top <= y < bottom
                    )
    return result


def digest(rows):
    keys = ["key", "sha256", "rows", "cols"]
    for model in MODELS:
        keys += [
            model + "_" + f
            for f in (
                "rows",
                "cols",
                "matched",
                "hits",
                "review",
                "silent_error",
                "center_hash",
                "gaps_covered",
                "ink_boxes",
            )
        ]
    h = sha256()
    for row in sorted(rows, key=lambda r: r["key"]):
        h.update(("|".join(str(row[k]) for k in keys) + "\n").encode())
    return h.hexdigest()


def summarize(rows):
    totals = TOTALS
    info = {"n": len(rows), "sites": sum(r["sites"] for r in rows)}
    if rows[0]["split"] == "synthetic":
        totals += ("gaps_covered", "ink_boxes")
        info["gaps"] = sum(r["gaps"] for r in rows)
    for m in MODELS:
        info[m] = {key: sum(r[m + "_" + key] for r in rows) for key in totals}
    return info


def run(suite, out, verify):
    from grid_fusion import locate, yolo_grid

    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Use a new or empty output directory.")
    out.mkdir(parents=True, exist_ok=True)
    methods = {
        "gridnet": grid_locator.locate,
        "yolo": yolo_grid.locate,
        "fusion": locate,
    }
    groups = {}
    print("group n", *MODELS, flush=True)
    with (out / "cases.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = None
        for code in ("original", *SEEDS) if suite == "all" else (suite,):
            for group, split, name, case, image, grid, masks in images(code):
                h = sha256(image.tobytes())
                h.update(str(image.size).encode())
                h.update(np.round(grid, 7).astype("<f8").tobytes())
                row = {
                    "group": group,
                    "key": f"{split}/{name}/{case}",
                    "split": split,
                    "id": name,
                    "case": case,
                    "sha256": h.hexdigest(),
                    "rows": grid.shape[0],
                    "cols": grid.shape[1],
                    "sites": grid.size // 2,
                    "gaps": int(masks[0].sum()) if masks is not None else "",
                }
                for model, infer in methods.items():
                    result = score(infer, image, grid, masks)
                    row.update(
                        {model + "_" + key: value for key, value in result.items()}
                    )
                if writer is None:
                    writer = csv.DictWriter(
                        stream, fieldnames=list(row), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)
                groups.setdefault(group, []).append(row)
            stream.flush()
    results = {}
    expected = {g for g in EXPECTED if suite == "all" or g.split("/")[0] == suite}
    if groups.keys() != expected:
        raise ValueError("Missing or unexpected groups")
    changed = []
    for group, rows in groups.items():
        batch = summarize(rows)
        batch["sha256"] = digest(rows)
        batch["matches_reference"] = batch["sha256"] == EXPECTED[group]
        if not batch["matches_reference"]:
            changed.append(group)
        if group.endswith("/variants"):
            batch["cases"] = {
                c: summarize([r for r in rows if r["case"] == c]) for c in confirm.CASES
            }
        results[group] = batch
        print(group, len(rows), *(batch[m]["matched"] for m in MODELS))
    report = {
        "metric": "Correct shape and mean center error below 0.25 local pitches. Hits require correct shape and individual error below 0.25. No result counts as review. Silent errors are unmatched layouts without review.",
        "warning": "A, B, C reuse the same 32 photographs. C uses new draws of the same generators.",
        "groups": results,
    }
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )
    if verify and changed:
        raise SystemExit("v1.1 reference mismatch: " + ", ".join(changed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", "original", *SEEDS), default="all")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--verify", action="store_true", help="Require exact v1.1 batch hashes."
    )
    args = parser.parse_args()
    run(args.suite, args.out, args.verify)
