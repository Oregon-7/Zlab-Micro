"""Replay each fold on CPU, joining predictions by original cell ID, not list position."""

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
from make_folds import DATA, DIGEST, role
from scoring import metrics

OUT = Path("results")
KEYS = ("photo", "tile")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def save(path, x):
    (OUT / path).write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def csvdata(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check_hashes():
    for line in Path("models.sha256").read_text().splitlines():
        h, p = line.split("  ", 1)
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == h, p
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == DIGEST
    assert hashlib.sha256(Path("folds.json").read_bytes()).hexdigest() == read("locked.json")["plan"]


def engine(tag):
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 4
    cfg.inter_op_num_threads = 1
    folder = Path("models") / tag
    threshold = read(folder / "model.json")["threshold"]
    session = ort.InferenceSession(str(folder / "model.onnx"), cfg, providers=["CPUExecutionProvider"])
    return lambda im: predict(session, im, threshold)


def partitions(rows, plan):
    by = {r["name"]: r for r in rows}
    for mode in KEYS:
        assert set(plan[mode]) == set(by)
        for k in range(1, 6):
            roles = {p: {n for n, i in plan[mode].items() if role(i, k) == p} for p in ("train", "val", "test")}
            assert sum(map(len, roles.values())) == 389
            assert len(set.union(*roles.values())) == 389
            train_photos = {by[n]["group"] for n in roles["train"]}
            overlap = [n for n in roles["test"] if by[n]["group"] in train_photos]
            if mode == "photo":
                assert not overlap
                assert len({(r["group"], plan[mode][r["name"]]) for r in rows}) == 54
            batch = [r for r in rows if r["name"] in roles["test"]]
            yield mode, k, batch, len(overlap)


def main():
    check_hashes()
    OUT.mkdir(exist_ok=True)
    server = read("server_predictions.json")
    plans = read("folds.json")["folds"]
    lock = read("locked.json")
    with zipfile.ZipFile(DATA) as z:
        rows = json.loads(z.read("index.json"))
        images = {r["name"]: Image.open(io.BytesIO(z.read(r["name"] + ".png"))).convert("RGB") for r in rows}
    data = {k: {} for k in KEYS}
    times = {k: [] for k in KEYS}
    cpu = {}
    differences = []
    held = []
    for mode, k, batch, overlap in partitions(rows, plans):
        tag = f"{mode}_{k}"
        model = engine(tag)
        info = lock["models"][tag]
        assert info == read(Path("models") / tag / "model.json")
        assert len(batch) == info["n_test"]
        for _ in range(2):
            model(images[batch[0]["name"]])
        cand = []
        for r in batch:
            tic = time.perf_counter()
            cand.append(model(images[r["name"]]))
            times[mode].append((time.perf_counter() - tic) * 1000)
        score, details = metrics(batch, cand, 0.0)
        for d in details:
            n = d["name"]
            assert n not in data[mode] and plans[mode][n] == k == server[mode][n]["fold"]
            data[mode][n] = {**d, "fold": k}
            for field in ["pred", "tp", "box_tp", "gt"]:
                if d[field] != server[mode][n][field]:
                    differences.append((mode, k, n, field, d[field], server[mode][n][field]))
        held.append(
            {
                "protocol": mode,
                "fold": k,
                "train": info["n_train"],
                "val": info["n_val"],
                "test": len(batch),
                "same_photo_as_training": overlap,
                "epoch": info["epoch"],
                "threshold": info["threshold"],
                **score,
            }
        )
        print(
            tag,
            score["tiles"],
            score["gt"],
            round(score["f1"], 5),
            round(score["mae"], 5),
            len(differences),
            flush=True,
        )
    for mode in KEYS:
        assert set(data[mode]) == set(images)
        cpu[mode] = {
            "n": len(times[mode]),
            "median_ms": float(np.median(times[mode])),
            "p95_ms": float(np.percentile(times[mode], 95)),
        }
    cpu["differences"] = differences
    final = engine("all")
    for im in list(images.values())[:6]:
        p = final(im)
        assert all(np.isfinite(a).all() for a in p)
    # Sanity check only, refitted weights never contribute to test scores.
    save("cpu.json", cpu)
    save("predictions.json", data)
    csvdata("fold_metrics.csv", held)
    print("CPU", cpu, flush=True)
    table = []
    photo_table = []
    pids = sorted({r["group"] for r in rows})
    groups = {
        "all": rows,
        "H": [r for r in rows if r["group"].startswith("H")],
        "F_incl_example": [r for r in rows if not r["group"].startswith("H")],
        "H30_H36": [r for r in rows if r["group"] in ("H30", "H36")],
        "H30": [r for r in rows if r["group"] == "H30"],
        "H36": [r for r in rows if r["group"] == "H36"],
        "F26": [r for r in rows if r["group"] == "F26"],
        "example": [r for r in rows if r["group"] == "example"],
    }
    for subset, record in [
        (groups, table),
        ({pid: [r for r in rows if r["group"] == pid] for pid in pids}, photo_table),
    ]:
        for group, batch in subset.items():
            for mode in KEYS:
                z, _ = metrics(batch, [data[mode][r["name"]]["circles"] for r in batch], 0)
                record.append({"group": group, "protocol": mode, **z})
    csvdata("metrics.csv", table)
    csvdata("photo_metrics.csv", photo_table)
    flat = []
    for r in rows:
        n = r["name"]
        item = {"tile_id": n, "source": r["group"], "reference": len(r["marks"])}
        for mode in KEYS:
            d = data[mode][n]
            item.update(
                {
                    mode + "_fold": d["fold"],
                    mode + "_count": d["pred"],
                    mode + "_abs_error": d["abs_error"],
                    mode + "_fp": d["pred"] - d["tp"],
                    mode + "_fn": d["gt"] - d["tp"],
                }
            )
        flat.append(item)
    csvdata("counts.csv", flat)
    assert len(flat) == 389 and sum(r["reference"] for r in flat) == 4027
    print(
        "summary",
        [(r["group"], r["protocol"], round(r["mae"], 4), round(r["f1"], 4), r["exact"]) for r in table],
    )


if __name__ == "__main__":
    main()
