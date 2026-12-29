"""Offline Windows comparison of all archived CPU predictions against fixed labels."""

import csv
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from circles import predict
from scoring import metrics

ROOT = Path(__file__).resolve().parent
REF = ROOT.parent / "H38-v1"
OUT = ROOT / "results"
NAMES = {"plain": "H38 v1 U-Net", "uniform": "H38 v1 等权专家", "moe": "H38 v1 MoE", "v2": "H38 v2 MoE"}


def obj(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def dump(name, d):
    (OUT / name).write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def model(k):
    folder = ROOT if k == "v2" else REF
    f = folder / k / "model.onnx"
    assert (
        hashlib.sha256(f.read_bytes()).hexdigest() == obj(folder / "server_metrics.json")[k]["export"]["sha256"]
    )
    threshold = obj(f.with_suffix(".json"))["threshold"]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(f), options, providers=["CPUExecutionProvider"])
    return lambda im: predict(session, im, threshold)


def main():
    OUT.mkdir(exist_ok=True)
    assert hashlib.sha256((ROOT / "dataset.zip").read_bytes()).hexdigest() == obj(ROOT / "split.json")["sha256"]
    counts = {**obj(REF / "server_counts.json"), **obj(ROOT / "server_counts.json")}
    historical = obj(REF / "results/predictions.json")
    with zipfile.ZipFile(ROOT / "dataset.zip") as z:
        rows = [r for r in json.loads(z.read("index.json")) if r["split"] != "train"]
        images = [Image.open(io.BytesIO(z.read(r["name"] + ".png"))).convert("RGB") for r in rows]
    assert len(rows) == 156 and not any(r["group"] in ("H30", "H36") for r in rows)
    pred = {}
    bench = {}
    flat = []
    by = {}
    for k, name in NAMES.items():
        runtime = model(k)
        for _ in range(2):
            runtime(images[0])
        dt = []
        mismatch = []
        cand = []
        for r, im in zip(rows, images, strict=True):
            tic = time.perf_counter()
            y = runtime(im)
            if r["split"] == "test":
                dt.append(1000 * (time.perf_counter() - tic))
            cand.append(y)
            if k in counts and len(y) != counts[k][r["name"]]:
                mismatch.append(r["name"])
        bench[k] = {
            "median_ms": float(np.median(dt)),
            "p95_ms": float(np.percentile(dt, 95)),
            "n": len(dt),
            "different_counts": mismatch if k in counts else None,
        }
        print(k, bench[k], flush=True)
        pred[k] = {r["name"]: r for r in metrics(rows, cand, 0)[1]}
        if k in historical:
            for tile_name, row in pred[k].items():
                assert all(row[q] == historical[k][tile_name][q] for q in ("pred", "tp", "gt", "box_tp"))
        for s in ["val", "val_H", "val_F", "test", "test_H", "test_F", "extra"]:
            part = s.split("_")
            chosen = [
                i
                for i, r in enumerate(rows)
                if r["split"] == part[0] and (len(part) == 1 or r["group"].startswith(part[1]))
            ]
            m = metrics([rows[i] for i in chosen], [cand[i] for i in chosen], 0)[0]
            by.setdefault(s, {})[k] = m
            flat.append(
                {
                    "set": s,
                    "model": name,
                    **m,
                    "CPU_median_ms": round(bench[k]["median_ms"], 2) if s == "test" else "",
                }
            )
            print(s, k, round(m["f1"], 4), round(m["mae"], 3), m["exact"], m["within_one"], m["fp"], m["fn"])
    assert all(not b["different_counts"] for b in bench.values())
    assert by["test"]["moe"]["mae"] == 0.475 and by["test"]["moe"]["gt"] == 765
    dump("predictions.json", pred)
    dump("metrics.json", by)
    dump("cpu.json", bench)
    write("metrics.csv", flat)
    data = []
    for r in rows:
        x = {"split": r["split"], "photo": r["group"], "tile": r["name"], "reference": len(r["marks"])}
        for k in NAMES:
            d = pred[k][r["name"]]
            x[k] = d["pred"]
            x[k + "_fp"] = d["pred"] - d["tp"]
            x[k + "_fn"] = d["gt"] - d["tp"]
        data.append(x)
    write("counts.csv", data)


if __name__ == "__main__":
    main()
