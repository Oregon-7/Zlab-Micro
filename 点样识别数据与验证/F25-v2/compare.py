"""Build the offline review and UTF-8 CSVs from frozen evaluation records, with consistency checks."""

import base64
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

from prep import ARCHIVE, EXCLUDED

OUT = Path("results")
NAMES = {
    "u0": "U-Net 基线",
    "u1": "前处理 U-Net",
    "u2": "双 U-Net 平均",
    "raw": "原图 YOLO",
    "clean": "前处理 YOLO",
    "raw_sam": "原图 YOLO + MobileSAM",
    "clean_sam": "前处理 YOLO + MobileSAM",
    "fusion": "双 U-Net + 前处理 YOLO",
}


def result(stem):
    return json.loads((OUT / (stem + ".json")).read_text(encoding="utf8"))


def save_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def intervals(binary):
    # Lossless run lengths of the union of accepted masks, at native mask resolution.
    changes = np.flatnonzero(np.diff(np.r_[0, binary.ravel(), 0].astype(np.int8)))
    return changes.tolist()


def generate():
    assert hashlib.sha256(Path("dataset.zip").read_bytes()).hexdigest() == ARCHIVE
    cpus = {**result("cpu"), **result("cpu_sam")}
    locks = result("locks")
    data = {
        "names": NAMES,
        "chosen": locks["chosen"],
        "cpu": {k: round(v["median_ms"], 2) for k, v in cpus.items()},
    }
    scores, tiles = [], []
    with zipfile.ZipFile("dataset.zip") as z:
        index = {r["name"]: r for r in json.loads(z.read("index.json")) if r["name"] not in EXCLUDED}
        for split, label in [("test", "测试"), ("val", "验证")]:
            actual = {k: [i for i in index if index[i]["split"] == k] for k in ("train", "val", "test")}
            assert [len(v) for v in actual.values()] == [83, 28, 38]
            metrics = result(split + "_scores")
            predictions = result(split + "_predictions")
            proposals = result(split + "_mask_proposals")
            summary = {}
            for key, name in NAMES.items():
                info = metrics[key]
                summary[key] = m = info["metrics"]
                rows = predictions[key]
                assert [r["name"] for r in rows] == actual[split]
                assert len(rows) == m["tiles"] and sum(r["gt"] for r in rows) == m["gt"]
                assert sum(r["pred"] for r in rows) == m["pred"]
                assert sum(r["tp"] for r in rows) == m["tp"]
                assert sum(r["abs_error"] == 0 for r in rows) == m["exact"]
                assert abs(sum(r["abs_error"] for r in rows) / len(rows) - m["mae"]) < 1e-9
                assert info["threshold"] == locks["thresholds"][key]
                if split == "test":
                    assert cpus[key]["n"] == len(rows) and not cpus[key]["different_counts"]
                scores.append(
                    {
                        "数据集": label,
                        "方法": name,
                        "代码": key,
                        "阈值": round(info["threshold"], 4),
                        "点位": len(rows),
                        "人工圈": m["gt"],
                        "预测圈": m["pred"],
                        "匹配": m["tp"],
                        "误检": m["fp"],
                        "漏检": m["fn"],
                        "精确率": m["precision"],
                        "召回率": m["recall"],
                        "圆心F1": m["f1"],
                        "外框F1@0.5": m["box_f1_at_50"],
                        "计数MAE": m["mae"],
                        "计数RMSE": m["rmse"],
                        "计数完全一致": m["exact"],
                        "误差不超过1": m["within_one"],
                        "CPU中位毫秒": data["cpu"][key] if split == "test" else "",
                    }
                )
            items = []
            with np.load(OUT / (split + "_masks.npz"), allow_pickle=False) as masks:
                for i, tile in enumerate(actual[split]):
                    src = index[tile]
                    raw = z.read(tile + ".png")
                    assert hashlib.sha256(raw).hexdigest() == src["sha256"]
                    row = {
                        "name": tile,
                        "group": src["group"],
                        "width": src["width"],
                        "gt": src["marks"],
                        "image": base64.b64encode(raw).decode("ascii"),
                        "methods": {},
                    }
                    flat = {"数据集": label, "原图": src["group"], "点位": tile, "人工计数": len(row["gt"])}
                    for key, name in NAMES.items():
                        pred = predictions[key][i]
                        assert pred["gt"] == len(row["gt"]) and pred["pred"] == len(pred["circles"])
                        assert pred["abs_error"] == abs(pred["pred"] - pred["gt"])
                        item = {
                            "tp": pred["tp"],
                            "circles": [[round(v, 4) for v in p] for p in pred["circles"]],
                        }
                        if key.endswith("_sam"):
                            mid = key.split("_")[0] + "__" + tile
                            selected = [
                                j for j, c in enumerate(proposals[mid]) if c[3] >= locks["thresholds"][key]
                            ]
                            assert [proposals[mid][j] for j in selected] == pred["circles"]
                            bits = masks[mid]
                            assert bits.shape == (len(proposals[mid]), 256, 32)
                            combined = np.bitwise_or.reduce(bits[selected], axis=0)
                            item["mask"] = intervals(np.unpackbits(combined, axis=1))
                        row["methods"][key] = item
                        flat[name] = pred["pred"]
                    for key, name in NAMES.items():
                        p = predictions[key][i]
                        flat.update(
                            {
                                name + " 偏差": p["pred"] - p["gt"],
                                name + " 误检": p["pred"] - p["tp"],
                                name + " 漏检": p["gt"] - p["tp"],
                            }
                        )
                    items.append(row)
                    tiles.append(flat)
            data[split] = {"summary": summary, "rows": items}
    save_csv("模型指标.csv", scores)
    save_csv("逐点计数.csv", tiles)
    html = Path("compare.html").read_text(encoding="utf8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    (OUT / "识别对照.html").write_text(html.replace("__REPORT_DATA__", payload), encoding="utf8")
    print("Verified", len(scores), "model-split scores and", len(tiles), "tiles. Report complete.")


if __name__ == "__main__":
    generate()
