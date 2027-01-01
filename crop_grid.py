"""Export individual grid squares from a detector, reviewed centers or three anchors."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import ImageDraw

HERE = Path(__file__).resolve().parent
DATA = HERE / "点样识别数据与验证"
sys.path.insert(0, str(HERE / "Zlab-New-Modules" / "compute"))
from tools import spot_lab
from tools.grid_boxes import ink_candidates, square_tiles
from training.spot_labeler.server import tiles


def point_grid(item, size):
    """Validate the authoritative center matrix. Never trust imported filenames or boxes."""
    rows, cols = item["rows"], item["cols"]
    if (
        any(type(n) is not int or not 2 <= n <= 32 for n in (rows, cols))
        or rows * cols > 384
    ):
        raise ValueError("行列数均应在 2–32 之间，总点位数不超过 384。")
    if item.get("size") != list(size) or any(type(n) is not int for n in item["size"]):
        raise ValueError("逐格坐标需要与照片方向校正和缩放后的 size=[宽, 高] 一致。")
    if "anchors" in item or type(item.get("review", False)) is not bool:
        raise ValueError("逐格布局不能同时使用 anchors，review 应为布尔值。")
    grid = {"rows": rows, "cols": cols, "review": item.get("review", False)}
    for key in ("centers_px", "scores", "inferred", "grid_nodes"):
        if key != "centers_px" and key not in item:
            continue
        matrix = np.asarray(item[key], dtype=object)
        shape = (rows, cols, 2) if key == "centers_px" else (rows, cols)
        if key == "grid_nodes":
            shape = (rows + 1, cols + 1, 2)
        if matrix.shape != shape:
            raise ValueError(f"{key} 需要形状为 {shape} 的矩阵。")
        if key == "inferred":
            if any(type(v) is not bool for v in matrix.flat):
                raise ValueError("inferred 仅接受布尔值。")
        else:
            limit = 1 if key == "scores" else max(size)
            if any(
                type(v) not in (int, float) or not 0 <= v <= limit for v in matrix.flat
            ):
                raise ValueError(f"{key} 含非数值或越界坐标、分数。")
        grid[key] = matrix.tolist()
    return grid


def read_layout(photo, path, record, layout, legacy=False):
    if sum(bool(x) for x in (record, layout, legacy)) > 1:
        raise ValueError("只能选择 --record、--layout、--legacy 之一。")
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
        if layout.stat().st_size > 1024 * 1024:
            raise ValueError("布局文件不能超过 1 MiB。")
        item = json.loads(layout.read_text(encoding="utf-8-sig"))
        if not isinstance(item, dict):
            raise ValueError("布局文件需为 JSON 对象。")
        source = "layout"
        if "centers_px" in item:
            return source, point_grid(item, photo.size)
        if "grid_nodes" in item:
            raise ValueError("格线交点需要同时提供 centers_px。")
    elif legacy:
        result = spot_lab.analyze_legacy(photo)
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
    else:
        from tools.grid_locator import locate

        result = locate(photo)
        if result is None:
            raise ValueError("未定位到可靠阵列，请用 --layout 校正或 --legacy 对照。")
        rows, cols = result["centers"].shape[:2]
        item = {
            "size": list(photo.size),
            "rows": rows,
            "cols": cols,
            "centers_px": result["centers"],
            "scores": result["scores"],
            "inferred": result["inferred"],
            "review": bool(result["review"]),
        }
        if "grid_nodes" in result:
            item["grid_nodes"] = result["grid_nodes"]
        grid = point_grid(item, photo.size)
        # Only attach diagnostics from this run. A manual replay may have moved centers.
        if result.get("grid_method") == "spacing":
            grid.update(grid_method="spacing", pitch_px=result["pitch_px"].tolist())
        return result["model"], grid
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


def crop(path, out, record=None, layout=None, legacy=False):
    photo = spot_lab.read_photo(path)
    source, grid = read_layout(photo, path, record, layout, legacy)
    # Historical anchor records keep the original rounding and clipping rules.
    if "centers_px" in grid:
        boxes = square_tiles(grid["centers_px"], photo.size, grid.get("grid_nodes"))
    else:
        boxes = tiles(grid, photo.size)
    ink = (
        ink_candidates(np.asarray(photo.convert("L")), boxes)
        if "grid_nodes" in grid
        else None
    )
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("目标目录非空。请选择其他 --out 路径以避免覆盖。")
    out.mkdir(exist_ok=True, parents=True)
    preview = photo.copy()
    draw = ImageDraw.Draw(preview)
    flagged = 0
    for i, entry in enumerate(boxes):
        row, col = divmod(i, grid["cols"])
        left, top, right, bottom = entry["box"]
        key = entry["key"]
        square = right - left == bottom - top
        edge = left == 0 or top == 0 or right == photo.width or bottom == photo.height
        edge = edge or not square
        score = grid["scores"][row][col] if "scores" in grid else None
        inferred = "inferred" in grid and grid["inferred"][row][col]
        low = score is not None and score < 0.5
        suspect_ink = ink is not None and bool(ink[i])
        if ink is not None:
            entry["review_ink"] = suspect_ink
        flag = edge or inferred or low or suspect_ink
        flagged += int(flag)
        entry.update(
            file=key + ".png",
            square=square,
            review_edge=edge,
            score=score,
            inferred=inferred,
            low_score=low,
            review=flag,
        )
        photo.crop(entry["box"]).save(out / entry["file"])
        color = "#FFB825" if edge else "#2CD7B1"
        if low:
            color = "#FF7043"
        if inferred:
            color = "#BD87FF"
        suffix = (
            ("*" if inferred else "") + ("?" if low else "") + ("!" if edge else "")
        )
        if suspect_ink:
            color = "#FF4283"
            suffix += "#"
        draw.rectangle((left, top, right - 1, bottom - 1), outline=color, width=2)
        draw.text(
            (left + 3, top + 2),
            key + suffix,
            fill="white",
            stroke_width=2,
            stroke_fill="black",
        )
    preview.save(out / "preview.png")
    info = {
        "image": path.name,
        "size": list(photo.size),
        "source": source,
        **grid,
        "review_tiles": flagged,
        "tiles": boxes,
    }
    (out / "grid.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"{source} | {grid['rows']} × {grid['cols']} | {len(boxes)} 格 | 待复核 {flagged} 格"
        + (" | 请复核整体阵列" if grid.get("review") else "")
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
    mode.add_argument(
        "--legacy", action="store_true", help="用旧版阵列策略定位以便对照"
    )
    mode.add_argument("--record", help="使用归档原图的编号及已核对的锚点")
    mode.add_argument(
        "--layout",
        type=Path,
        help="含 rows、cols 的 JSON，提供归一化 anchors 或 size 和逐行像素坐标 centers_px",
    )
    args = parser.parse_args()
    try:
        crop(args.image, args.out, args.record, args.layout, args.legacy)
    except (
        KeyError,
        TypeError,
        ValueError,
        OSError,
        OverflowError,
        RecursionError,
        RuntimeError,
    ) as exc:
        parser.error(f"无法裁切，请检查图片、布局文件和输出位置。{exc}")


if __name__ == "__main__":
    main()
