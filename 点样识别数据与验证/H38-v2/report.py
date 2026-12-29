"""Build an offline H38-v2 comparison using the archived labels and CPU predictions."""

import base64
import json
import math
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
EXCLUDED = {"H30", "H36"}
NAMES = {
    "plain": "H38 v1 · U-Net",
    "uniform": "H38 v1 · 等权专家",
    "moe": "H38 v1 · MoE",
    "v2": "本轮优化 MoE",
}
LABELS = {
    "test_H": "H 测试",
    "test_F": "F 测试",
    "test": "全部测试",
    "val": "验证集",
    "extra": "F26 复核",
}
SIZES = {"test_H": 42, "test_F": 38, "test": 80, "val": 69, "extra": 7}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_items(predictions):
    items = {}
    with zipfile.ZipFile(ROOT / "dataset.zip") as archive:
        for row in json.loads(archive.read("index.json")):
            if row["split"] == "train" or row["group"] in EXCLUDED:
                continue
            name = row["name"]
            if name in items or row["split"] not in {"test", "val", "extra"}:
                raise ValueError(f"重复点位或未知分组 {name}")
            if (row["split"] == "extra") != (row["group"] == "F26"):
                raise ValueError(f"复核组与 F26 不一致 {name}")
            item = {field: row[field] for field in ("name", "group", "split", "width")}
            item["gt"] = row["marks"]
            item["image"] = base64.b64encode(archive.read(name + ".png")).decode("ascii")
            item["methods"] = {}
            for key in NAMES:
                detail = predictions[key][name]
                gt, pred = len(row["marks"]), len(detail["circles"])
                if (
                    detail["gt"] != gt
                    or detail["pred"] != pred
                    or detail["abs_error"] != abs(gt - pred)
                    or not 0 <= detail["tp"] <= min(gt, pred)
                ):
                    raise ValueError(f"逐格结果与圈数不一致 {key} / {name}")
                item["methods"][key] = {
                    "tp": detail["tp"],
                    "circles": [[round(v, 3) for v in c[:3]] for c in detail["circles"]],
                }
            items[name] = item
    return items


def check_metrics(part, key, rows, metrics):
    """Check that every displayed score uses the same filtered set as the gallery."""
    gt, pred, tp, boxes = (sum(r[k] for r in rows) for k in ("gt", "pred", "tp", "box_tp"))
    errors = [row["abs_error"] for row in rows]
    expected = {
        "tiles": len(rows),
        "gt": gt,
        "pred": pred,
        "tp": tp,
        "fp": pred - tp,
        "fn": gt - tp,
        "exact": errors.count(0),
        "within_one": sum(err <= 1 for err in errors),
        "mae": sum(errors) / len(rows),
        "f1": 2 * tp / max(1, pred + gt),
        "box_f1_at_50": 2 * boxes / max(1, pred + gt),
    }
    for field, value in expected.items():
        if not math.isclose(metrics[field], value, abs_tol=1e-6):
            raise ValueError(f"汇总与逐格结果不一致 {part} / {key} / {field}")


def build_data():
    predictions = read_json(OUT / "predictions.json")
    metrics = read_json(OUT / "metrics.json")
    cpu = read_json(OUT / "cpu.json")
    chosen = read_json(ROOT / "lock.json")["chosen"]
    if chosen not in NAMES:
        raise ValueError(f"未知验证集选定模型 {chosen}")
    items = read_items(predictions)
    data = {
        "labels": LABELS,
        "names": NAMES,
        "chosen": chosen,
        "cpu": {k: cpu[k]["median_ms"] for k in NAMES},
        "items": items,
    }
    for part in LABELS:
        split, _, series = part.partition("_")
        names = [
            name for name, item in items.items() if item["split"] == split and item["group"].startswith(series)
        ]
        if len(names) != SIZES[part]:
            raise ValueError(f"{part} 应为 {SIZES[part]} 格，实际 {len(names)} 格")
        summary = {k: metrics[part][k] for k in NAMES}
        for key in NAMES:
            check_metrics(part, key, [predictions[key][n] for n in names], summary[key])
        data[part] = {"summary": summary, "ids": names}
    return data


def main():
    data = build_data()
    template = (ROOT / "review.html").read_text(encoding="utf8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    page = template.replace("__REPORT_DATA__", payload.replace("<", r"\u003c"))
    (OUT / "识别对照.html").write_text(page, encoding="utf8")
    print("review rows", len(data["items"]))


if __name__ == "__main__":
    main()
