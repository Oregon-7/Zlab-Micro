"""Offline single-photo inference. Outputs a replayable grid.json and a vector overlay."""

import argparse
import base64
import hashlib
import html
import io
import json
import sys
from pathlib import Path

import numpy as np
from tools.grid_boxes import square_tiles
from tools.spot_lab import read_photo

from .fusion import locate

LABELS = {
    "printed": "印刷格线",
    "spacing": "间距校正",
    "round": "圆形轮廓校正",
    "blend": "中心融合",
    "panel": "面板边界校正",
    "trim": "剔除边缘干扰",
    "extend": "补回边缘",
    "conflict": "模型分歧，保留原布局",
    "fallback": "几何校验未通过，保留原布局",
    "gridnet": "沿用 GridNet",
}


def overlay(photo, data):
    stream = io.BytesIO()
    photo.save(stream, "PNG")
    uri = base64.b64encode(stream.getvalue()).decode("ascii")
    title = html.escape(data["image"])
    marks = []
    for tile in data["tiles"]:
        x, y, r, b = tile["box"]
        name = tile["key"]
        evidence = (
            "推断" if tile["inferred"] else "低分" if tile["score"] < 0.5 else "检测"
        )
        color = {"推断": "#d0a1ff", "低分": "#ffc067", "检测": "#36e6ba"}[evidence]
        size = max(4, min((r - x) // 6, photo.width // 55))
        marks.append(
            f"<g><title>{name} · {evidence} · {tile['score']:.2f}</title>"
            f'<rect x="{x}" y="{y}" width="{r - x}" height="{b - y}" stroke="{color}"/>'
            f'<text x="{x + 2}" y="{y + size + 2}" font-size="{size}">{name}</text></g>'
        )
    review = "请复核整张布局" if data["review"] else "未触发整图复核"
    method = LABELS[data["decision"]]
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} · 阵列定位</title>
<style>
body{{margin:auto;max-width:1120px;background:#101a28;color:#eff4fa;padding:20px;font:15px/1.65 "Segoe UI","Microsoft YaHei",sans-serif}}
h1{{font-size:22px;margin:8px 0;overflow-wrap:anywhere}}
header{{display:flex;align-items:center;flex-wrap:wrap;gap:10px 24px;margin-bottom:12px}}
section{{background:#172537;border-radius:12px;padding:12px}}
svg{{display:block;max-width:100%;max-height:78vh;margin:auto}}
rect{{fill:transparent;stroke-width:1.65;vector-effect:non-scaling-stroke}}
g:hover rect{{fill:#ffffff1c;stroke:white;stroke-width:2}}
text{{font-family:Arial;fill:white;stroke:black;stroke-width:.16em;paint-order:stroke;pointer-events:none}}
#show:not(:checked)~section g{{display:none}}label{{cursor:pointer}}
</style>
<h1>{title}　{data["rows"]} × {data["cols"]}</h1>
<header><b>GridNet + YOLOv8n</b><span>{method} · {review}</span>
<span style="color:#36e6ba">检测</span><span style="color:#ffc067">低分</span>
<span style="color:#d0a1ff">推断 · {int(np.sum(data["inferred"]))} 格</span></header>
<input id="show" type="checkbox" checked><label for="show">显示定位框</label>
<section><svg viewBox="0 0 {photo.width} {photo.height}" width="100%" xmlns="http://www.w3.org/2000/svg">
<image href="data:image/png;base64,{uri}" width="{photo.width}" height="{photo.height}"/>
{"".join(marks)}</svg></section>
<p>悬停可查看行列号与定位分数。推断框仅表示预期位置，不代表格内存在可计数对象。</p></html>"""


def run(path, out, tiles=False):
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("目标目录非空，请选择新目录。")
    photo = read_photo(path)
    pred = locate(photo)
    if pred is None:
        raise ValueError("未识别到可靠阵列，请人工复核。")
    centers = pred["centers"]
    boxes = square_tiles(centers, photo.size, pred.get("grid_nodes"))
    rows, cols = centers.shape[:2]
    data = {
        "image": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size": list(photo.size),
        "rows": rows,
        "cols": cols,
        "source": pred["model"],
        "decision": pred["decision"],
        "review": pred["review"],
        "centers_px": centers.tolist(),
        "scores": pred["scores"].tolist(),
        "inferred": pred["inferred"].tolist(),
        "tiles": boxes,
    }
    for field in ("grid_nodes", "pitch_px"):
        if field in pred:
            data[field] = pred[field].tolist()
    if "grid_method" in pred:
        data["grid_method"] = pred["grid_method"]
    for i, item in enumerate(boxes):
        index = divmod(i, cols)
        item.update(
            inferred=bool(pred["inferred"][index]), score=float(pred["scores"][index])
        )
        if tiles:
            item["file"] = item["key"] + ".png"
    body = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    preview = overlay(photo, data)
    out.mkdir(parents=True, exist_ok=True)
    (out / "grid.json").write_text(body, encoding="utf8")
    (out / "preview.html").write_text(preview, encoding="utf8")
    if tiles:
        for item in boxes:
            photo.crop(item["box"]).save(out / item["file"])
    return data


def main():
    parser = argparse.ArgumentParser(description="GridNet + YOLOv8n · 离线定位阵列")
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, help="新的输出目录")
    parser.add_argument("--tiles", action="store_true", help="另存每个方框的原图裁片")
    args = parser.parse_args()
    out = args.out or Path("outputs") / "fusion" / args.image.stem
    if args.out is None and out.exists():
        for k in range(2, 10000):
            alternative = out.with_name(out.name + "-" + str(k))
            if not alternative.exists():
                out = alternative
                break
    try:
        data = run(args.image, out, args.tiles)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(
        f"{data['rows']} × {data['cols']}  ·  {LABELS[data['decision']]}  ·  "
        + ("请复核" if data["review"] else "完成")
    )
    print(out / "preview.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
