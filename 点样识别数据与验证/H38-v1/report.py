"""Create a self-contained, read-only image viewer from fixed CPU results."""

import base64
import json
import zipfile
from pathlib import Path

from verify import NAMES, OUT, obj


def main():
    pred = obj(OUT / "predictions.json")
    metrics = obj(OUT / "metrics.json")
    labels = {"test_H": "H 测试", "test_F": "F 测试", "test": "全部测试", "val": "验证集", "extra": "F26 复核"}
    data = {
        "labels": labels,
        "names": NAMES,
        "chosen": obj("lock.json")["chosen"],
        "cpu": {k: v["median_ms"] for k, v in obj(OUT / "cpu.json").items()},
        "items": {},
    }
    with zipfile.ZipFile("dataset.zip") as z:
        for a in json.loads(z.read("index.json")):
            if a["split"] == "train":
                continue
            name = a["name"]
            item = {k: a[k] for k in ("name", "group", "split", "width")}
            item["gt"] = a["marks"]
            item["image"] = base64.b64encode(z.read(name + ".png")).decode()
            item["methods"] = {}
            for k in NAMES:
                b = pred[k][name]
                assert b["gt"] == len(item["gt"]) and b["pred"] == len(b["circles"])
                item["methods"][k] = {
                    "tp": b["tp"],
                    "circles": [[round(x, 3) for x in c[:3]] for c in b["circles"]],
                }
            data["items"][name] = item
    for part in labels:
        names = [
            n
            for n, x in data["items"].items()
            if x["split"] == part.split("_")[0] and ("_" not in part or n[0] == part[-1])
        ]
        for k in NAMES:
            assert metrics[part][k]["tiles"] == len(names)
            assert metrics[part][k]["exact"] == sum(pred[k][n]["abs_error"] == 0 for n in names)
            assert metrics[part][k]["tp"] == sum(pred[k][n]["tp"] for n in names)
        data[part] = {"summary": metrics[part], "ids": names}
    page = Path("review.html").read_text(encoding="utf8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    page = page.replace(
        "__REPORT_DATA__;",
        payload + ";\nfor(const k of Object.keys(data.labels))data[k].rows=data[k].ids.map(n=>data.items[n]);",
    )
    (OUT / "识别对照.html").write_text(page, encoding="utf8")
    print("review rows", len(data["items"]))


if __name__ == "__main__":
    main()
