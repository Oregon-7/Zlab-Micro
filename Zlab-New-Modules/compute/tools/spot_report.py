"""微生物生长表型: the report of a dilution spot plate — the photograph cropped to the array with the strains or treatments
along the rows and the concentrations along the columns, in the style of every figure of the site (tools/plot_stats.py:
Times New Roman, 24 pt or more, the site's colour schemes), and the workbook of the counts.

spec (from the web server, which resolves the reviewed values and the labels):
    rows      ["WT", "Δabc", ...]                     one label per row (strain or treatment)
    cols      ["1e8 CFU/mL", "1e7 CFU/mL", ...]       one label per column (concentration), may be empty
    col_notes ["", "+ NaCl", ...]                      an optional second line per column
    cells     [{"state", "count", "note", "auto_state", "auto_count"}]   row by row, the reviewed value of every spot
    result    the cluster's reading (grid: spots with x, y, rx, ry as fractions of the photo)
    figure    {"style": {palette, font, size, line_width, dpi, width}, "title", "counts": bool, "boxes": bool,
               "margin": 0..1 (of a spot pitch), "rotate": "auto" | "0" | "45" | "90", "grayscale": bool}
"""
import io
import math
import re

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from tools import plot_stats as PS  # noqa: E402

STATES_EN = {"counted": "Countable", "confluent": "Confluent", "empty": "No growth", "review": "To review"}
STATES_ZH = {"counted": "可计数", "confluent": "融合或过密", "empty": "未见菌落", "review": "待复核"}


def _num(v, lo, hi, default):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return min(hi, max(lo, x)) if math.isfinite(x) else default


def _grid(result):
    rows, cols = int(result.get("rows") or 0), int(result.get("cols") or 0)
    spots = result.get("spots") or []
    if not rows or not cols or len(spots) != rows * cols:
        raise ValueError("没有可用的点样阵列")
    w, h = float(result.get("width") or 1), float(result.get("height") or 1)
    xy = np.array([[s["x"] * w, s["y"] * h] for s in spots]).reshape(rows, cols, 2)
    r = np.array([max(s["rx"] * w, s["ry"] * h) for s in spots]).reshape(rows, cols)
    return rows, cols, xy, r, w, h


def plate(photo, spec, outputs):
    """The annotated photograph.  photo: a PIL image (EXIF-oriented, the one the grid refers to).  -> (files, info)"""
    result = spec.get("result") or {}
    rows, cols, xy, rad, w, h = _grid(result)
    fig_set = dict(spec.get("figure") or {})
    style = dict(fig_set.get("style") or {})
    if fig_set.get("title"):
        style["title"] = fig_set["title"]
    style["size"] = int(_num(style.get("size"), 24, 48, 24))
    ctx = PS.Ctx({"style": style})
    if not style.get("palette"):
        ctx.palette = PS.Ctx({"style": {"palette": "classic"}}).palette
    dpi = int(_num(style.get("dpi"), 150, 1200, 600))
    labels_r = [PS._label(x) for x in (spec.get("rows") or [])][:rows] + [""] * max(0, rows - len(spec.get("rows") or []))
    spec_cols = [str(x or "") for x in (spec.get("cols") or [])][:cols] + [""] * max(0, cols - len(spec.get("cols") or []))
    notes_c = [str(x or "") for x in (spec.get("col_notes") or [])][:cols] + [""] * max(0, cols - len(spec.get("col_notes") or []))
    cells = list(spec.get("cells") or [])

    # the photograph cropped to the array (a margin of a part of the spot pitch around it)
    pitch_x = float(np.median(np.diff(xy[:, :, 0], axis=1))) if cols > 1 else float(rad.max() * 2.2)
    pitch_y = float(np.median(np.diff(xy[:, :, 1], axis=0))) if rows > 1 else pitch_x
    pitch = max(1.0, min(abs(pitch_x), abs(pitch_y)) if rows > 1 and cols > 1 else max(abs(pitch_x), abs(pitch_y)))
    m = _num(fig_set.get("margin"), 0.2, 1.5, 0.62) * pitch
    x0, x1 = max(0, xy[:, :, 0].min() - m), min(w, xy[:, :, 0].max() + m)
    y0, y1 = max(0, xy[:, :, 1].min() - m), min(h, xy[:, :, 1].max() + m)
    img = photo.convert("L" if fig_set.get("grayscale") else "RGB")
    sx, sy = img.width / w, img.height / h
    crop = img.crop((int(x0 * sx), int(y0 * sy), int(math.ceil(x1 * sx)), int(math.ceil(y1 * sy))))
    longest = 2400
    if max(crop.size) > longest:
        crop.thumbnail((longest, longest))
    arr = np.asarray(crop)

    # the figure: the photo at its width in inches; the margins are sized from the labels as they are drawn
    photo_w = _num(style.get("width"), 4, 24, 3.2 + 1.35 * cols)
    photo_h = photo_w * (y1 - y0) / max(1e-6, (x1 - x0))
    rot = fig_set.get("rotate") or "auto"
    with matplotlib.rc_context(PS._rc(ctx)):
        f = Figure(figsize=(photo_w + 4, photo_h + 3))
        FigureCanvasAgg(f)
        ax = f.add_axes([2 / (photo_w + 4), 0.3 / (photo_h + 3), photo_w / (photo_w + 4), photo_h / (photo_h + 3)])
        ax.imshow(arr, cmap="gray" if arr.ndim == 2 else None, extent=(x0, x1, y1, y0), interpolation="lanczos")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(ctx.lw)
        # rows: the strain or treatment at the height of its spots
        lefts = [ax.annotate(labels_r[r] or f"{r + 1}", xy=(0, float(xy[r, :, 1].mean())), xycoords=("axes fraction", "data"), xytext=(-10, 0),
                             textcoords="offset points", ha="right", va="center", fontsize=ctx.size, annotation_clip=False) for r in range(rows)]
        # columns: the concentration (and a note) above each column: on one line if it fits the column, else the unit on
        # a line of its own, else turned
        tops = []

        def put(mode):
            for t in tops:
                t.remove()
            tops.clear()
            for c in range(cols):
                conc = sci(spec_cols[c])
                if mode == "split":
                    conc = re.sub(r"^(\S+)\s+", r"\1\n", conc, count=1)
                lines = [PS._label(x) for x in (notes_c[c], conc) if x]
                if not lines:
                    continue
                angle = 0 if mode != "turn" else (90 if rot == "90" else 45)
                text = "\n".join(lines) if angle == 0 else "  ".join(x.replace("\n", " ") for x in lines)
                tops.append(ax.annotate(text, xy=(float(xy[:, c, 0].mean()), 1), xycoords=("data", "axes fraction"), xytext=(0, 8),
                                        textcoords="offset points", ha="center" if angle == 0 else "left", va="bottom", rotation=angle,
                                        rotation_mode="anchor", fontsize=ctx.size, linespacing=1.15, annotation_clip=False))
            f.canvas.draw()

        rend = f.canvas.get_renderer()
        col_px = (abs(pitch_x) if cols > 1 else (x1 - x0)) * ax.get_window_extent(rend).width / (x1 - x0)
        fits = lambda: all(t.get_window_extent(rend).width <= 0.94 * col_px for t in tops)
        modes = ["turn"] if rot in ("45", "90") else ["line"] if rot == "0" else ["line", "split", "turn"]
        for mode in modes:
            put(mode)
            if mode == "turn" or fits():
                break
        # what was read in each spot: a ring by state, and the count
        colors = {"counted": ctx.color(0, None), "confluent": ctx.color(1, None), "empty": ctx.color(2, None), "review": ctx.color(3, None)}
        small = max(12, ctx.size * 0.62)
        for k, cell in enumerate(cells[:rows * cols]):
            r, c = divmod(k, cols)
            cx, cy, rr = float(xy[r, c, 0]), float(xy[r, c, 1]), float(rad[r, c])
            st = cell.get("state")
            if fig_set.get("boxes"):
                ax.add_patch(Circle((cx, cy), rr, fill=False, lw=ctx.lw, ec=colors.get(st, "#888888")))
            if fig_set.get("counts") and st == "counted" and cell.get("count") is not None:
                ax.text(cx + rr * 0.72, cy + rr * 0.72, str(cell["count"]), ha="right", va="bottom", fontsize=small,
                        color="white", fontweight="bold",
                        bbox={"boxstyle": "round,pad=0.15", "fc": "black", "ec": "none", "alpha": 0.55})
        # the margins from what was drawn: the widest row label, the tallest column label, the title
        f.canvas.draw()
        dpi_now = f.dpi
        box = ax.get_window_extent(rend)
        left_in = max(0.3, (box.x0 - min((t.get_window_extent(rend).x0 for t in lefts), default=box.x0)) / dpi_now + 0.25)
        over = max([t.get_window_extent(rend).y1 for t in tops] + [box.y1]) - box.y1
        right_over = max([t.get_window_extent(rend).x1 for t in tops] + [box.x1]) - box.x1
        title_in = (ctx.size + 4) / 72 * 1.9 if ctx.title else 0
        top_in = over / dpi_now + 0.25 + title_in
        right_in = max(0.3, right_over / dpi_now + 0.2)
        W, H = left_in + photo_w + right_in, top_in + photo_h + 0.3
        f.set_size_inches(W, H)
        ax.set_position([left_in / W, 0.3 / H, photo_w / W, photo_h / H])
        if ctx.title:
            f.text((left_in + photo_w / 2) / W, 1 - 0.2 / H, PS.axis_label(ctx.title), ha="center", va="top", fontsize=ctx.size + 4, fontweight="bold")
        files = PS.render_outputs(f, outputs, ctx.main_font, dpi)
    return files, {"rows": rows, "cols": cols, "turned": bool(tops) and tops[0].get_rotation() != 0}


SCI = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*[eE]\s*([+-]?\d+)(.*)$")


def sci(text):
    """1e8 CFU/mL -> 10^{8} CFU/mL, 2.5e-3 M -> 2.5 × 10^{-3} M (set as superscripts by the label)."""
    m = SCI.match(str(text or ""))
    if not m:
        return str(text or "")
    mant, exp, rest = m.group(1), int(m.group(2)), m.group(3)
    head = f"10^{{{exp}}}" if float(mant) == 1 else f"{mant} × 10^{{{exp}}}"
    return head + rest


def summary(spec):
    """Per row: the spots counted, and the most diluted column that still grew (counted or confluent)."""
    rows, cols = int((spec.get("result") or {}).get("rows") or 0), int((spec.get("result") or {}).get("cols") or 0)
    cells = spec.get("cells") or []
    labels_c = list(spec.get("cols") or []) + [""] * cols
    out = []
    for r in range(rows):
        line = cells[r * cols:(r + 1) * cols]
        grew = [c for c, x in enumerate(line) if x.get("state") in ("counted", "confluent")]
        last = max(grew) if grew else None
        out.append({"row": r + 1, "counted": sum(1 for x in line if x.get("state") == "counted"),
                    "review": sum(1 for x in line if x.get("state") == "review"),
                    "last_col": None if last is None else last + 1, "last_conc": "" if last is None else labels_c[last],
                    "gap": bool(grew) and any(line[c].get("state") == "empty" for c in range(min(grew), max(grew)))})
    return out


def workbook(spec, lang="en"):
    """Counts (strains × concentrations), every spot, a summary per row and the settings."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    en = lang == "en"
    result = spec.get("result") or {}
    rows, cols = int(result.get("rows") or 0), int(result.get("cols") or 0)
    cells = spec.get("cells") or []
    labels_r = list(spec.get("rows") or []) + [""] * rows
    labels_c = list(spec.get("cols") or []) + [""] * cols
    notes_c = list(spec.get("col_notes") or []) + [""] * cols
    names = STATES_EN if en else STATES_ZH
    wb = Workbook()
    bold, head = Font(bold=True), PatternFill("solid", fgColor="E8E8E8")

    def sheet(title, header, body, first=False, widths=None):
        ws = wb.active if first else wb.create_sheet()
        ws.title = title
        ws.append(header)
        for cl in ws[1]:
            cl.font, cl.fill = bold, head
        for b in body:
            ws.append(b)
        for i in range(1, len(header) + 1):
            ws.column_dimensions[ws.cell(1, i).column_letter].width = (widths or {}).get(i, 16)
        ws.freeze_panes = "B2"
        return ws

    row_name = lambda r: labels_r[r] or (f"Row {r + 1}" if en else f"行 {r + 1}")
    col_name = lambda c: " ".join(x for x in (labels_c[c], f"({notes_c[c]})" if notes_c[c] else "") if x) or (f"Column {c + 1}" if en else f"列 {c + 1}")
    matrix = []
    for r in range(rows):
        line = [row_name(r)]
        for c in range(cols):
            x = cells[r * cols + c] if r * cols + c < len(cells) else {}
            line.append(x.get("count") if x.get("state") == "counted" and x.get("count") is not None else names.get(x.get("state"), ""))
        matrix.append(line)
    ws = sheet("Counts" if en else "菌落数", [("Strain / treatment" if en else "菌株或处理")] + [col_name(c) for c in range(cols)], matrix, first=True,
               widths={1: 24})
    for row in ws.iter_rows(min_row=2):
        for cl in row[1:]:
            cl.alignment = Alignment(horizontal="center")
    spots = []
    for k, x in enumerate(cells[:rows * cols]):
        r, c = divmod(k, cols)
        spots.append([r + 1, c + 1, row_name(r), labels_c[c], notes_c[c], names.get(x.get("auto_state"), x.get("auto_state")), x.get("auto_count"),
                      names.get(x.get("state"), x.get("state")), x.get("count") if x.get("state") == "counted" else None,
                      "yes" if x.get("reviewed") else "", x.get("note") or ""])
    sheet("Spots" if en else "点位", ["Row", "Column", "Strain / treatment", "Concentration", "Column note", "Automatic state", "Automatic count",
                                      "State", "Count", "Reviewed", "Note"] if en else
          ["行", "列", "菌株或处理", "浓度", "列备注", "自动判断", "自动计数", "状态", "菌落数", "人工复核", "备注"], spots, widths={3: 24, 11: 36})
    summ = [[row_name(s["row"] - 1), s["counted"], s["review"], s["last_col"], s["last_conc"], ("yes" if en else "是") if s["gap"] else ""]
            for s in summary(spec)]
    sheet("Summary" if en else "汇总", ["Strain / treatment", "Countable spots", "Spots to review", "Last column with growth",
                                        "Concentration there", "No growth before growth (check)"] if en else
          ["菌株或处理", "可计数点位", "待复核点位", "最后一个有生长的列", "该列浓度", "中间出现未生长（需核对）"], summ, widths={1: 24, 5: 22, 6: 30})
    settings = [[k, v] for k, v in (spec.get("settings") or {}).items()]
    sheet("Settings" if en else "设置", ["Item" if en else "项", "Value" if en else "值"], settings, widths={1: 30, 2: 60})
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def csv_text(spec, lang="en"):
    import csv

    en = lang == "en"
    result = spec.get("result") or {}
    rows, cols = int(result.get("rows") or 0), int(result.get("cols") or 0)
    cells = spec.get("cells") or []
    labels_r = list(spec.get("rows") or []) + [""] * rows
    labels_c = list(spec.get("cols") or []) + [""] * cols
    buf = io.StringIO()
    wr = csv.writer(buf)
    wr.writerow(["row", "column", "strain", "concentration", "auto_state", "auto_count", "state", "count", "note"])
    for k, x in enumerate(cells[:rows * cols]):
        r, c = divmod(k, cols)
        line = [r + 1, c + 1, labels_r[r], labels_c[c], x.get("auto_state"), x.get("auto_count"), x.get("state"),
                x.get("count") if x.get("state") == "counted" else "", x.get("note") or ""]
        wr.writerow(["'" + v if isinstance(v, str) and v[:1] in "=+-@" else v for v in line])
    return ("﻿" + buf.getvalue()).encode("utf-8")
