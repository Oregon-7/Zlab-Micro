"""Evaluate a frozen model and optional archived baseline. No fitting on evaluation records."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from tools import spot_lab as lab
from training.train_spot_policy import (
    generated_cell,
    generated_plate,
    load_photo,
    manifest,
)


def check_grid(result, grid, pitch):
    if (result["rows"], result["cols"]) != grid.shape[:2]:
        return False, None
    coordinates = np.array([[s["x"], s["y"]] for s in result["spots"]])
    estimated = coordinates * [result["width"], result["height"]]
    error = np.linalg.norm(estimated - grid.reshape(-1, 2), axis=1) / pitch
    return bool(error.mean() < 0.25), round(float(error.mean()), 4)


def value(spot):
    if spot["state"] == "empty":
        return 0
    if spot["state"] == "counted":
        assert spot["count"] > 0 and len(spot["marks"]) == spot["count"]
        return spot["count"]
    assert spot["count"] is None and not spot["marks"]
    return spot["state"]


def summary(rows, field):
    def number(x):
        return isinstance(x, int) and x > 0

    positives = [r for r in rows if number(r["target"])]
    reported = [r for r in positives if number(r[field])]
    negatives = [r for r in rows if not number(r["target"])]
    errors = [abs(r[field] - r["target"]) for r in reported]
    return {
        "n": len(rows),
        "exact": sum(r[field] == r["target"] for r in rows),
        "review": sum(r[field] == "review" for r in rows),
        "unlocated": sum(r[field] is None for r in rows),
        "countable": len(positives),
        "counted": len(reported),
        "exact_counts": errors.count(0),
        "mae": round(float(np.mean(errors)), 3) if reported else None,
        "noncountable": len(negatives),
        "false_counts": sum(number(r[field]) for r in negatives),
        "empty": sum(r["target"] == 0 for r in rows),
        "empty_correct": sum(r[field] == r["target"] == 0 for r in rows),
        "confluent_correct": sum(r[field] == r["target"] == "confluent" for r in rows),
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def benchmark(folder, records, analyze, out, name):
    grids, spots = [], []
    for rec in records:
        photo = load_photo(folder, rec)
        grid, pitch = lab.manual_grid(rec, np.array(photo.size))
        start = time.perf_counter()
        result = analyze(photo)
        elapsed = time.perf_counter() - start
        good, error = check_grid(result, grid, pitch)
        grids.append(
            {
                "id": rec["id"],
                "rows": rec["rows"],
                "cols": rec["cols"],
                "predicted_rows": result["rows"],
                "predicted_cols": result["cols"],
                "mean_pitch_error": error,
                "matched": good,
                "seconds": round(elapsed, 4),
            }
        )
        for spot in result["spots"]:
            value(spot)
        if rec.get("labels"):
            fixed = analyze(photo, rec)
            for address, target in rec["labels"].items():
                row, col = map(int, address.split(","))
                index = (row - 1) * rec["cols"] + col - 1
                auto = value(result["spots"][index]) if good else None
                spots.append(
                    {
                        "id": rec["id"],
                        "row": row,
                        "col": col,
                        "target": target,
                        "auto": auto,
                        "reference_grid": value(fixed["spots"][index]),
                    }
                )
    write_csv(out / (name + "_grids.csv"), grids)
    write_csv(out / (name + "_spots.csv"), spots)
    errors = [g["mean_pitch_error"] for g in grids if g["matched"]]
    return {
        "photos": len(grids),
        "shape_matches": sum(g["mean_pitch_error"] is not None for g in grids),
        "matched": len(errors),
        "matched_mean_error": round(float(np.mean(errors)), 4) if errors else None,
        "median_seconds": round(float(np.median([g["seconds"] for g in grids])), 3),
        "failures": [g["id"] for g in grids if not g["matched"]],
        "automatic": summary(spots, "auto"),
        "reference_grid": summary(spots, "reference_grid"),
    }


def synthetic(out):
    # Disjoint seeds. Same simulator family, not evidence for performance on photographs.
    rows = []
    for seed in range(10000, 10200):
        args, target = generated_cell(seed)
        base = lab.inspect_spot(*args)
        reading = lab.spot_policy.classify(*args, base)
        rows.append({"seed": seed, "target": target, "predicted": value(reading)})
    write_csv(out / "synthetic_spots.csv", rows)
    grids = []
    for seed in range(10000, 10032):
        photo, grid, pitch = generated_plate(seed)
        if seed % 2 == 0:
            photo = photo.point(lambda x: 255 - x)
        result = lab.analyze_legacy(photo)
        good, error = check_grid(result, grid, pitch)
        grids.append({"seed": seed, "matched": good, "mean_pitch_error": error})
    write_csv(out / "synthetic_grids.csv", grids)
    return {
        "grids": len(grids),
        "matched": sum(g["matched"] for g in grids),
        "cells": summary(rows, "predicted"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true", help="Also run old_spot_lab from PYTHONPATH")
    options = parser.parse_args()
    options.out.mkdir(exist_ok=True, parents=True)
    records = manifest(options.folder)
    test = [r for r in records if r["split"] == "test"]
    results = {"policy": benchmark(options.folder, test, lab.analyze_legacy, options.out, "policy")}
    audit = options.folder / "audit"
    if (audit / "labels.json").is_file():
        extra = json.loads((audit / "labels.json").read_text(encoding="utf-8"))
        if len({r["sha256"] for r in records + extra}) != len(records) + len(extra):
            raise ValueError("Overlapping or duplicate audit images")
        results["audit"] = benchmark(audit, extra, lab.analyze_legacy, options.out, "audit")
    if options.baseline:
        import old_spot_lab

        results["baseline"] = benchmark(options.folder, test, old_spot_lab.analyze, options.out, "baseline")
    results["synthetic"] = synthetic(options.out)
    report = json.dumps(results, indent=2)
    (options.out / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
