"""Recheck each stored prediction, aggregate at cell and photograph levels and build a local report."""

import base64
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from compare import MODELS, ROOT, manifest, metrics


def write_csv(name, records):
    with Path(name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def report():
    methods = ["H38-v3", "MCount", *MODELS]
    _, ids = manifest()
    with ZipFile(ROOT / "dataset.zip") as z:
        index = {r["name"]: r for r in json.loads(z.read("index.json"))}
        rows = [index[n] for n in ids]
        images = {
            r["name"]: base64.b64encode(z.read(r["name"] + ".png")).decode()
            for r in rows
        }
    gt = {r["name"]: r for r in rows}
    assert len(rows) == len(gt) == 78 and sum(len(r["marks"]) for r in rows) == 843
    data = {}
    for m in methods:
        raw = json.loads(Path(m + ".json").read_text())
        ds = {r["name"]: r for r in raw}
        assert len(ds) == len(raw) and list(ds) == list(gt) == ids
        _, rec = metrics(rows, [ds[n]["circles"] for n in gt], 0.0)
        for r in rec:
            orig = ds[r["name"]]
            assert all(v == orig[k] for k, v in r.items())
        data[m] = ds
    groups = {
        "all": list(gt),
        "H": [n for n in gt if gt[n]["group"].startswith("H")],
        "F+example": [n for n in gt if not gt[n]["group"].startswith("H")],
        "H30+H36": [n for n in gt if gt[n]["group"] in ("H30", "H36")],
        "blank": [n for n in gt if not gt[n]["marks"]],
    }
    stats = []
    for g, ids in groups.items():
        for m in methods:
            batch = [data[m][n] for n in ids]
            ref, pred, tp = (sum(r[k] for r in batch) for k in ["gt", "pred", "tp"])
            errs = np.array([r["abs_error"] for r in batch])
            dt = [r["ms"] for r in batch]
            stats.append(
                {
                    "group": g,
                    "model": m,
                    "n": len(ids),
                    "manual": ref,
                    "predicted": pred,
                    "fp": pred - tp,
                    "fn": ref - tp,
                    "center_f1": round(2 * tp / (ref + pred), 6)
                    if ref + pred
                    else None,
                    "mae": round(float(np.mean(errs)), 6),
                    "exact": int(sum(errs == 0)),
                    "within_one": int(sum(errs <= 1)),
                    "blank_fp": sum(r["gt"] == 0 and r["pred"] > 0 for r in batch),
                    "outside": sum(r["outside"] for r in batch),
                    "cpu_ms_median": round(float(np.median(dt)), 3),
                    "cpu_ms_p95": round(float(np.percentile(dt, 95)), 3),
                }
            )
    write_csv("metrics.csv", stats)
    records = []
    for n, r in gt.items():
        rec = {"tile": n, "photo": r["group"], "manual": len(r["marks"])}
        for m in methods:
            d = data[m][n]
            rec.update(
                {
                    m: d["pred"],
                    m + "_abs": d["abs_error"],
                    m + "_fp": d["pred"] - d["tp"],
                    m + "_fn": d["gt"] - d["tp"],
                }
            )
        records.append(rec)
    write_csv("counts.csv", records)
    photos = sorted({r["group"] for r in rows})
    # Clustered by source photograph. Shared resamples for all comparisons.
    samples = np.random.default_rng(122803).integers(
        0, len(photos), (10000, len(photos))
    )
    sizes = np.array([sum(gt[n]["group"] == p for n in gt) for p in photos])
    paired = []
    for m in methods[1:]:
        diff = {
            n: data[m][n]["abs_error"] - data[methods[0]][n]["abs_error"] for n in gt
        }
        totals = np.array(
            [sum(diff[n] for n in gt if gt[n]["group"] == p) for p in photos]
        )
        vals = totals[samples].sum(axis=1) / sizes[samples].sum(axis=1)
        paired.append(
            {
                "model": m,
                "extra_mae": sum(diff.values()) / len(gt),
                "lo95": float(np.percentile(vals, 2.5)),
                "hi95": float(np.percentile(vals, 97.5)),
                "H38_better": sum(x > 0 for x in diff.values()),
                "equal": sum(x == 0 for x in diff.values()),
                "external_better": sum(x < 0 for x in diff.values()),
            }
        )
    write_csv("paired.csv", paired)
    for r in stats[:5] + paired:
        print(r)
    if Path("viewer.html").exists():
        items = [
            {
                "id": n,
                "group": r["group"],
                "w": r["width"],
                "image": images[n],
                "marks": [r["marks"]]
                + [
                    [
                        [round(x, 2) for x in circle[:3]]
                        for circle in data[m][n]["circles"]
                    ]
                    for m in methods
                ],
            }
            for n, r in gt.items()
        ]
        payload = json.dumps(
            {"stats": stats, "items": items, "groups": groups},
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        html = (
            Path("viewer.html")
            .read_text(encoding="utf8")
            .replace("__DATA__", payload.replace("<", r"\u003c"))
        )
        Path("78格单折对照.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    report()
