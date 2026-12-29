"""Export ZLab counting squares from the grid policy or three reviewed anchors."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from PIL import ImageDraw

HERE = Path(__file__).resolve().parent
DATA = HERE / "点样识别数据与验证"
sys.path.insert(0, str(HERE / "Zlab-New-Modules" / "compute"))
from tools import spot_lab
from training.spot_labeler.server import tiles


def read_layout(photo, path, record, layout):
    if record:
        records = json.loads((DATA / "labels.json").read_text(encoding="utf-8-sig"))
        item = next((r for r in records if r["id"] == record), None)
        if (
            item is None
            or item["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
        ):
            raise ValueError(
                "原图和记录不匹配。请核对 --record 与 photos 目录中的文件。"
            )
        source = "labels.json/" + record
    elif layout:
        item = json.loads(layout.read_text(encoding="utf-8-sig"))
        if not isinstance(item, dict):
            raise ValueError("布局文件需为 JSON 对象。")
        source = "layout"
    else:
        result = spot_lab.analyze(photo)
        rows, cols, spots = result["rows"], result["cols"], result["spots"]
        if rows < 2 or cols < 2 or len(spots) != rows * cols:
            raise ValueError(
                "自动定位未得到至少 2 × 2 的完整阵列。请按指南使用 --layout 校正。"
            )
        item = {
            "rows": rows,
            "cols": cols,
            "anchors": [
                [float(spots[i]["x"]), float(spots[i]["y"])]
                for i in (0, cols - 1, (rows - 1) * cols)
            ],
        }
        source = result["model"]
    grid = {key: item[key] for key in ("rows", "cols", "anchors")}
    if any(
        type(grid[key]) is not int or not 2 <= grid[key] <= 32
        for key in ("rows", "cols")
    ):
        raise ValueError("行数和列数都需在 2–32 之间。")
    anchors = grid["anchors"]
    if (
        not isinstance(anchors, list)
        or len(anchors) != 3
        or not all(
            isinstance(pair, list)
            and len(pair) == 2
            and all(
                type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1
                for v in pair
            )
            for pair in anchors
        )
    ):
        raise ValueError("需要三组 0 到 1 的中心坐标，顺序为左上、右上、左下。")
    spot_lab.manual_grid(grid, photo.size)
    return source, grid


def crop(path, out, record=None, layout=None):
    photo = spot_lab.read_photo(path)
    source, grid = read_layout(photo, path, record, layout)
    boxes = tiles(grid, photo.size)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("目标目录非空。请选择其他 --out 路径以避免覆盖。")
    out.mkdir(exist_ok=True, parents=True)
    preview = photo.copy()
    draw = ImageDraw.Draw(preview)
    flagged = 0
    for entry in boxes:
        left, top, right, bottom = entry["box"]
        key = entry["key"]
        square = right - left == bottom - top
        edge = left == 0 or top == 0 or right == photo.width or bottom == photo.height
        flag = edge or not square
        flagged += int(flag)
        entry.update(file=key + ".png", square=square, review_edge=flag)
        photo.crop(entry["box"]).save(out / entry["file"])
        color = "#FFB825" if flag else "#2CD7B1"
        draw.rectangle((left, top, right - 1, bottom - 1), outline=color, width=2)
        draw.text(
            (left + 3, top + 2), key, fill="white", stroke_width=2, stroke_fill="black"
        )
    preview.save(out / "preview.png")
    info = {
        "image": path.name,
        "size": list(photo.size),
        "source": source,
        **grid,
        "tiles": boxes,
    }
    (out / "grid.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"{source} | {grid['rows']} × {grid['cols']} | {len(boxes)} 格 | 触边或非方形 {flagged} 格"
    )
    print(out / "preview.png")
    return info


def main():
    parser = argparse.ArgumentParser(
        description="将点样照片按行列导出为计数方格，默认自动定位。"
    )
    parser.add_argument("image", type=Path, help="整张照片")
    parser.add_argument("--out", type=Path, required=True, help="新目录或空目录")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record", help="使用归档原图的编号及已核对的锚点")
    mode.add_argument(
        "--layout", type=Path, help="包含 rows、cols 和 anchors 的 JSON 文件"
    )
    args = parser.parse_args()
    try:
        crop(args.image, args.out, args.record, args.layout)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(f"无法裁切，请检查图片、布局文件和输出位置。{exc}")


if __name__ == "__main__":
    main()
