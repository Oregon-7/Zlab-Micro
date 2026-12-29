"""Build the offline, paired H38-v3 viewer from the snapshot and out-of-fold predictions."""

import base64
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
NAMES = {"photo": "按原图划分", "tile": "按单格划分"}
LABELS = {
    "all": "全部点位",
    "H": "H 系列",
    "F": "F 系列",
    "H30_H36": "H30 + H36",
    "F26": "F26",
}


def prediction(row, key, detail):
    name = row["name"]
    if detail["name"] != name or detail["group"] != row["group"]:
        raise ValueError(f"{key} / {name} 的原图或点位编号不符")
    gt, pred = len(row["marks"]), len(detail["circles"])
    if (
        detail["gt"] != gt
        or detail["pred"] != pred
        or detail["abs_error"] != abs(gt - pred)
        or not 0 <= detail["tp"] <= min(gt, pred)
        or not 0 <= detail["box_tp"] <= min(gt, pred)
        or detail["fold"] not in range(1, 6)
    ):
        raise ValueError(f"{key} / {name} 的计数、匹配数或测试折无效")
    return {
        "tp": detail["tp"],
        "box_tp": detail["box_tp"],
        "fold": detail["fold"],
        "circles": [[round(v, 3) for v in c[:3]] for c in detail["circles"]],
    }


def build_data():
    pred = json.loads((OUT / "predictions.json").read_text(encoding="utf-8-sig"))
    items = {}
    photo_folds = {}
    with zipfile.ZipFile(ROOT / "dataset.zip") as archive:
        rows = json.loads(archive.read("index.json"))
        names = {r["name"] for r in rows}
        if len(names) != len(rows) or set(pred) != set(NAMES):
            raise ValueError("快照有重复点位，或预测文件的划分方案不完整")
        for key in NAMES:
            if set(pred[key]) != names:
                raise ValueError(f"{key} 的折外预测与快照点位不一致")
            if {d["fold"] for d in pred[key].values()} != set(range(1, 6)):
                raise ValueError(f"{key} 未覆盖全部五个测试折")
        for row in rows:
            name, group = row["name"], row["group"]
            methods = {key: prediction(row, key, pred[key][name]) for key in NAMES}
            fold = methods["photo"]["fold"]
            if photo_folds.setdefault(group, fold) != fold:
                raise ValueError(f"按原图划分时，{group} 的点位分散到了不同测试折")
            items[name] = {
                "name": name,
                "group": group,
                "width": row["width"],
                "gt": row["marks"],
                "image": base64.b64encode(archive.read(name + ".png")).decode("ascii"),
                "methods": methods,
            }

    data = {"names": NAMES, "labels": LABELS, "items": items}
    data["all"] = {"ids": list(items)}
    data["H"] = {"ids": [n for n, r in items.items() if r["group"].startswith("H")]}
    data["F"] = {"ids": [n for n, r in items.items() if r["group"].startswith("F") or r["group"] == "example"]}
    data["H30_H36"] = {"ids": [n for n, r in items.items() if r["group"] in {"H30", "H36"}]}
    data["F26"] = {"ids": [n for n, r in items.items() if r["group"] == "F26"]}
    # Guard against accidentally pairing a previous experiment's partial snapshot and results.
    for key, size in {"all": 389, "H": 233, "F": 156, "H30_H36": 11, "F26": 7}.items():
        if len(data[key]["ids"]) != size:
            raise ValueError(f"{key} 应有 {size} 格，实际有 {len(data[key]['ids'])} 格")
    return data


def main():
    data = build_data()
    template = (ROOT / "review.html").read_text(encoding="utf8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    page = template.replace("__REPORT_DATA__", payload.replace("<", r"\u003c"))
    (OUT / "识别对照.html").write_text(page, encoding="utf8")
    print("paired out-of-fold tiles", len(data["items"]))


if __name__ == "__main__":
    main()
