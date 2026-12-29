"""Colour schemes of the figures, for every tool that draws with plot_stats.Ctx.

A scheme is categorical ("cat": colour k for series k, repeating) or sequential ("seq": light to dark; the colours
are stops and a figure with n series takes n colours spread evenly from the first stop to the last, so a
concentration series runs from the lightest to the darkest whatever its length).

The ids and colours of the first five must never change: saved documents refer to them.
"""
import re

CAT, SEQ = "cat", "seq"

# (id, label, kind, group, colours)
LIBRARY = [
    # ---- the schemes that have always been there
    ("dopamine", "多巴胺", CAT, "分类", ["#FF6F91", "#FF9F45", "#FFC93C", "#3EC1A1", "#4D8DF7", "#9B72F2", "#F772C3", "#2BB5D8"]),
    ("khaki", "卡其", CAT, "分类", ["#C3A57A", "#8A7650", "#D9C8A6", "#A49174", "#6C5B43", "#9C6B4E", "#B8AE8C", "#7D8461"]),
    ("morandi", "莫兰迪", CAT, "分类", ["#8E9AAF", "#CBC0D3", "#B5838D", "#A3B18A", "#E5989B", "#6D6875", "#B7B7A4", "#9A8C98"]),
    ("classic", "经典", CAT, "分类", ["#3C5488", "#E64B35", "#00A087", "#4DBBD5", "#F39B7F", "#8491B4", "#91D1C2", "#7E6148"]),
    ("gray", "灰度", CAT, "分类", ["#4D4D4D", "#8C8C8C", "#BFBFBF", "#262626", "#A6A6A6", "#666666", "#D9D9D9", "#333333"]),
    # ---- the library of the structure viewer (core/static/core/js/struct-core.js)
    ("soft", "柔彩", CAT, "分类", ["#8FC1EE", "#F6B384", "#9FDCB0", "#F2A0C0", "#C4B2EE", "#F2DC82", "#86D4D6", "#F09F93", "#C3D688", "#DCBF9C"]),
    ("macaron", "马卡龙", CAT, "分类", ["#A8D8EA", "#FFC8A2", "#B5EAD7", "#FFB7B2", "#C7CEEA", "#FFF1A8", "#E2F0CB", "#F8C8DC", "#B8E0D2", "#D6C6E1"]),
    ("vivid", "明快", CAT, "分类", ["#4EA8DE", "#FF9F1C", "#2EC4B6", "#E71D73", "#8338EC", "#FFCA3A", "#06D6A0", "#EF476F", "#118AB2", "#FB8500"]),
    ("fresh", "清新", CAT, "分类", ["#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3", "#A6D854", "#FFD92F", "#E5C494", "#B3B3B3"]),
    ("ocean", "海洋", CAT, "分类", ["#1F6F8B", "#5AA9E6", "#99D5C9", "#3D5A80", "#7FC8F8", "#2A9D8F", "#BFD7EA", "#6C8EAD"]),
    ("sunset", "日落", CAT, "分类", ["#E76F51", "#F4A261", "#E9C46A", "#2A9D8F", "#264653", "#B56576", "#6D597A", "#8AB17D"]),
    ("berry", "莓果", CAT, "分类", ["#9D4EDD", "#E0559B", "#FF8FAB", "#5E60CE", "#48BFE3", "#C77DFF", "#F4A6C0", "#7B2CBF"]),
    ("chimerax", "ChimeraX", CAT, "分类", ["#D2B48C", "#87CEEB", "#DDA0DD", "#90EE90", "#FA8072", "#D3D3D3", "#FF1493", "#FFD700", "#1E90FF", "#A020F0"]),
    ("tableau", "Tableau", CAT, "分类", ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F", "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC"]),
    ("dark2", "深色", CAT, "分类", ["#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02", "#A6761D", "#666666"]),
    ("paired", "成对", CAT, "分类", ["#A6CEE3", "#1F78B4", "#B2DF8A", "#33A02C", "#FB9A99", "#E31A1C", "#FDBF6F", "#FF7F00", "#CAB2D6", "#6A3D9A"]),
    # ---- the colours journals are known for
    ("lancet", "Lancet", CAT, "期刊", ["#00468B", "#ED0000", "#42B540", "#0099B4", "#925E9F", "#FDAF91", "#AD002A", "#ADB6B6"]),
    ("nejm", "NEJM", CAT, "期刊", ["#BC3C29", "#0072B5", "#E18727", "#20854E", "#7876B1", "#6F99AD", "#FFDC91", "#EE4C97"]),
    ("jama", "JAMA", CAT, "期刊", ["#374E55", "#DF8F44", "#00A1D5", "#B24745", "#79AF97", "#6A6599", "#80796B"]),
    ("science", "Science", CAT, "期刊", ["#3B4992", "#EE0000", "#008B45", "#631879", "#008280", "#BB0021", "#5F559B", "#A20056"]),
    ("jco", "JCO", CAT, "期刊", ["#0073C2", "#EFC000", "#868686", "#CD534C", "#7AA6DC", "#003C67", "#8F7700", "#3B3B3B"]),
    # ---- safe for colour-blind readers
    ("okabe", "Okabe-Ito", CAT, "色盲友好", ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]),
    ("tol_bright", "Tol 明亮", CAT, "色盲友好", ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#BBBBBB"]),
    ("tol_muted", "Tol 柔和", CAT, "色盲友好", ["#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677", "#882255", "#AA4499"]),
    ("tol_vibrant", "Tol 鲜明", CAT, "色盲友好", ["#0077BB", "#33BBEE", "#009988", "#EE7733", "#CC3311", "#EE3377", "#BBBBBB"]),
    ("ibm", "IBM", CAT, "色盲友好", ["#648FFF", "#785EF0", "#DC267F", "#FE6100", "#FFB000"]),
    ("viridis", "Viridis", SEQ, "色盲友好", ["#B5DE2B", "#6ECE58", "#35B779", "#1F9E89", "#26828E", "#31688E", "#3E4989", "#482878", "#440154"]),
    ("cividis", "Cividis", SEQ, "色盲友好", ["#E1CC55", "#C3B369", "#A59C74", "#8A8678", "#707173", "#575D6D", "#3B496C", "#123570", "#00224E"]),
    # ---- one hue, light to dark (for concentration / dose / time series)
    ("seq_blue", "蓝", SEQ, "单色渐变", ["#C6DBEF", "#9ECAE1", "#6BAED6", "#4292C6", "#2171B5", "#08519C", "#08306B"]),
    ("seq_green", "绿", SEQ, "单色渐变", ["#C7E9C0", "#A1D99B", "#74C476", "#41AB5D", "#238B45", "#006D2C", "#00441B"]),
    ("seq_orange", "橙", SEQ, "单色渐变", ["#FDD0A2", "#FDAE6B", "#FD8D3C", "#F16913", "#D94801", "#A63603", "#7F2704"]),
    ("seq_red", "红", SEQ, "单色渐变", ["#FCBBA1", "#FC9272", "#FB6A4A", "#EF3B2C", "#CB181D", "#A50F15", "#67000D"]),
    ("seq_purple", "紫", SEQ, "单色渐变", ["#DADAEB", "#BCBDDC", "#9E9AC8", "#807DBA", "#6A51A3", "#54278F", "#3F007D"]),
    ("seq_pink", "粉", SEQ, "单色渐变", ["#FCC5C0", "#FA9FB5", "#F768A1", "#DD3497", "#AE017E", "#7A0177", "#49006A"]),
    ("seq_teal", "青", SEQ, "单色渐变", ["#CDEBE7", "#9FD8D0", "#6CC3B8", "#3FA99C", "#1F8A7E", "#0E6B62", "#044B45"]),
    ("seq_brown", "棕", SEQ, "单色渐变", ["#FEE391", "#FEC44F", "#FE9929", "#EC7014", "#CC4C02", "#993404", "#662506"]),
    ("seq_gray", "灰", SEQ, "单色渐变", ["#D9D9D9", "#BDBDBD", "#969696", "#737373", "#525252", "#252525", "#000000"]),
]
PALETTES = {p[0]: p[4] for p in LIBRARY}
KINDS = {p[0]: p[2] for p in LIBRARY}
DEFAULT = "dopamine"
MAX_COLORS = 64
_HEX = re.compile(r"#[0-9a-fA-F]{6}")


def catalog():
    """The library as the pages show it, in order."""
    return [{"id": i, "label": lab, "kind": kind, "group": group, "colors": list(cols)} for i, lab, kind, group, cols in LIBRARY]


def clean(colors):
    """A list of "#RRGGBB" colours given by a page, or None when it is not one."""
    if not isinstance(colors, (list, tuple)) or not colors:
        return None
    out = [c.upper() for c in colors[:MAX_COLORS] if isinstance(c, str) and _HEX.fullmatch(c)]
    return out if out and len(out) == min(len(colors), MAX_COLORS) else None


def resolve(name=None, colors=None, kind=None):
    """(colours, kind) of a scheme: the user's own colours when given, else the library scheme `name`,
    else the default one."""
    own = clean(colors)
    if own:
        return own, (SEQ if kind == SEQ else CAT)
    if isinstance(name, str) and name in PALETTES:
        return list(PALETTES[name]), KINDS[name]
    return list(PALETTES[DEFAULT]), CAT


def _rgb(c):
    return int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)


def ramp(stops, n):
    """n colours spread evenly over the stops (straight lines in RGB between neighbours).  One colour: a tone
    two thirds of the way to the dark end.  core/static/core/js/bench.js (ramp) does the same sum."""
    stops = list(stops)
    n = int(n)
    if n <= 0 or not stops:
        return []
    if len(stops) == 1:
        return [stops[0]] * n
    out = []
    for i in range(n):
        pos = (2 / 3 if n == 1 else i / (n - 1)) * (len(stops) - 1)
        k = min(int(pos), len(stops) - 2)
        f = pos - k
        a, b = _rgb(stops[k]), _rgb(stops[k + 1])
        out.append("#%02X%02X%02X" % tuple(int(x + (y - x) * f + 0.5) for x, y in zip(a, b)))
    return out
