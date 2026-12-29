"""表格统计绘图: statistics and publication-quality plots for tabular lab data.

run(spec) -> {"result": {...}, "files": {"svg": bytes, "png": bytes, ...}}

The website resolves the user's selection into groups / series and sends a
spec; everything numerical (transforms, outliers, tests, the figure, the
report) happens here, so the preview and the saved files always agree.
"""
import io
import json
import math
import re
import warnings
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats as st

import matplotlib

matplotlib.use("Agg")
from matplotlib import colors as mcolors  # noqa: E402
from matplotlib import font_manager, ticker  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from . import palettes as PAL  # noqa: E402

VERSION = "1.1"
MIN_FONT = 24

# colour schemes by id (tools/palettes.py holds the library: categorical and light-to-dark ones)
PALETTES = PAL.PALETTES

FONT_DIRS = [Path.home() / ".fonts", Path(__file__).resolve().parent / "fonts"]
FAMILIES = {
    "Times New Roman": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "Arial": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
}
CJK = ["Noto Serif CJK SC", "Noto Sans CJK SC", "Source Han Serif SC", "WenQuanYi Zen Hei", "SimSun"]

_fonts_ready = False


def _register_fonts():
    global _fonts_ready
    if _fonts_ready:
        return
    for d in FONT_DIRS:
        if d.is_dir():
            for f in list(d.glob("*.ttf")) + list(d.glob("*.otf")) + list(d.glob("*.ttc")):
                try:
                    font_manager.fontManager.addfont(str(f))
                except Exception:  # noqa: BLE001
                    pass
    _fonts_ready = True


def _font_stack(name):
    _register_fonts()
    have = {f.name for f in font_manager.fontManager.ttflist}
    main = next((f for f in FAMILIES.get(name, FAMILIES["Times New Roman"]) if f in have), "DejaVu Serif")
    cjk = next((f for f in CJK if f in have), None)
    return [main] + ([cjk] if cjk else []), main


# ------------------------------------------------------------------ small helpers

def _arr(values):
    out = []
    for v in values or []:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out.append(f)
    return np.array(out, dtype=float)


def _shade(color, amount):
    """amount > 0 darkens, < 0 lightens (towards white)."""
    r, g, b = mcolors.to_rgb(color)
    if amount >= 0:
        return (r * (1 - amount), g * (1 - amount), b * (1 - amount))
    a = -amount
    return (r + (1 - r) * a, g + (1 - g) * a, b + (1 - b) * a)


_SUP_CH = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ"
_SUB_CH = "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜ"
_SUP_TO = str.maketrans(_SUP_CH, "0123456789+-=()ni")
_SUB_TO = str.maketrans(_SUB_CH, "0123456789+-=()aeoxhklmnpst")
_UNI_SUP = re.compile(f"[{_SUP_CH}]+")
_UNI_SUB = re.compile(f"[{_SUB_CH}]+")
_BRACE_SUP = re.compile(r"\^\{([^{}$]{1,40})\}")
_BRACE_SUB = re.compile(r"_\{([^{}$]{1,40})\}")
_NUM_SUP = re.compile(r"\^([+\-−]?\d+(?:\.\d+)?[+\-−]?)")          # 10^9, 10^-3, cm^2, Ca^2+
_NUM_SUB = re.compile(r"(?<=[A-Za-z)\]])_(\d+(?:\.\d+)?)")         # OD_600, IC_50, t_1/2 (axis and figure titles only)
_TEX = str.maketrans({c: "\\" + c for c in "#$%&{}_^~"})


def _script(kind, text):
    """Raised or lowered text in the face of the label around it (mathtext \\mathregular: the same font, not a math font)."""
    body = text.replace("−", "-").translate(_TEX).replace(" ", "\\ ")
    body = re.sub(r"[+\-=]", lambda m: "{" + m.group(0) + "}", body)        # a sign, not an operator: no space around it
    return f"${kind}{{\\mathregular{{{body}}}}}$"


def rich(v, axis=False):
    """Superscripts and subscripts in a label the user typed: 10^9, 10^-3, x^{2+}, H_{2}O, and the Unicode forms 10⁹,
    H₂O; in axis and figure titles also a number after an underscore (OD_600).  A label that already holds mathtext
    ($...$) is left as it is."""
    s = str(v if v is not None else "")
    if not s or s.count("$") >= 2:
        return s
    parts = []

    def keep(kind, text):
        parts.append(_script(kind, text))
        return f"\x00{len(parts) - 1}\x01"

    s = _UNI_SUP.sub(lambda m: keep("^", m.group(0).translate(_SUP_TO)), s)
    s = _UNI_SUB.sub(lambda m: keep("_", m.group(0).translate(_SUB_TO)), s)
    s = _BRACE_SUP.sub(lambda m: keep("^", m.group(1)), s)
    s = _BRACE_SUB.sub(lambda m: keep("_", m.group(1)), s)
    s = _NUM_SUP.sub(lambda m: keep("^", m.group(1)), s)
    if axis:
        s = _NUM_SUB.sub(lambda m: keep("_", m.group(1)), s)
    if not parts:
        return s
    return re.sub(r"\x00(\d+)\x01", lambda m: parts[int(m.group(1))], s.replace("$", "\\$"))


def _label(v):
    """Display name: "\\n" typed by the user starts a new line; 10^9, x^{2+}, H_{2}O, 10⁹ are set as superscripts and
    subscripts."""
    return "\n".join(rich(line) for line in str(v if v is not None else "").replace("\\n", "\n").strip().split("\n"))


def axis_label(v):
    """An axis or figure title: like _label, and a number after an underscore is a subscript too (OD_600)."""
    return "\n".join(rich(line, axis=True) for line in str(v if v is not None else "").replace("\\n", "\n").strip().split("\n"))


def stars(p):
    if p is None or not np.isfinite(p):
        return ""
    if p < 0.0001:
        return "****"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "—"
    if p < 0.0001:
        return "p < 0.0001"
    if p < 0.001:
        return f"p = {p:.4f}"
    return f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}"


def _num(x, sig=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return float(f"{x:.{sig}g}")


def describe(v):
    n = len(v)
    if n == 0:
        return {"n": 0}
    mean = float(np.mean(v))
    sd = float(np.std(v, ddof=1)) if n > 1 else float("nan")
    sem = sd / math.sqrt(n) if n > 1 else float("nan")
    q1, med, q3 = (float(x) for x in np.percentile(v, [25, 50, 75]))
    ci = st.t.ppf(0.975, n - 1) * sem if n > 1 else float("nan")
    return {"n": n, "mean": mean, "sd": sd, "sem": sem, "median": med, "q1": q1, "q3": q3,
            "min": float(np.min(v)), "max": float(np.max(v)), "ci_low": mean - ci, "ci_high": mean + ci,
            "cv": (sd / mean * 100) if (n > 1 and mean != 0) else float("nan")}


def center_err(v, kind, logscale, with_range=False):
    """(centre, lower error, upper error) for drawing.  On log axes the centre is
    the geometric mean and the error is multiplicative (computed on log10).
    kind "range" (centre down to the smallest value, up to the largest) is only drawn when with_range is set:
    column and grouped graphs used to ignore it, and graphs saved then must not change."""
    if not len(v):
        return np.nan, 0.0, 0.0
    if kind == "range" and with_range:
        c = center_err(v, "none", logscale)[0]
        return c, max(c - float(np.min(v)), 0.0), max(float(np.max(v)) - c, 0.0)
    if logscale and np.all(v > 0):
        lv = np.log10(v)
        d = describe(lv)
        e = _err(d, kind) if kind != "none" else 0.0
        e = 0.0 if not np.isfinite(e) else e
        c = 10 ** d["mean"]
        return c, c - 10 ** (d["mean"] - e), 10 ** (d["mean"] + e) - c
    d = describe(v)
    e = _err(d, kind) if kind != "none" else 0.0
    e = 0.0 if not np.isfinite(e) else e
    return d["mean"], e, e


def _err(d, kind):
    if kind == "sd":
        return d.get("sd", np.nan)
    if kind == "sem":
        return d.get("sem", np.nan)
    if kind == "ci95":
        return d.get("ci_high", np.nan) - d.get("mean", np.nan)
    return 0.0


# ------------------------------------------------------------------ transforms and outliers

def _grubbs(v, alpha=0.05):
    keep = list(v)
    out = []
    while len(keep) > 2:
        a = np.array(keep)
        mean, sd = a.mean(), a.std(ddof=1)
        if sd == 0:
            break
        idx = int(np.argmax(np.abs(a - mean)))
        g = abs(a[idx] - mean) / sd
        n = len(a)
        t = st.t.ppf(1 - alpha / (2 * n), n - 2)
        gcrit = (n - 1) / math.sqrt(n) * math.sqrt(t * t / (n - 2 + t * t))
        if g > gcrit:
            out.append(keep.pop(idx))
        else:
            break
    return np.array(keep), np.array(out)


def _iqr(v):
    if len(v) < 4:
        return v, np.array([])
    q1, q3 = np.percentile(v, [25, 75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    return v[(v >= lo) & (v <= hi)], v[(v < lo) | (v > hi)]


def transform_values(groups, tf, warn):
    """groups: list of np arrays (raw).  Returns transformed arrays."""
    kind = (tf or {}).get("kind", "none")
    ctrl = int((tf or {}).get("control", 0) or 0)
    if kind in ("none", "", None):
        return groups
    if kind in ("log10", "log2", "ln"):
        fn = {"log10": np.log10, "log2": np.log2, "ln": np.log}[kind]
        out = []
        dropped = 0
        for v in groups:
            dropped += int(np.sum(v <= 0))
            out.append(fn(v[v > 0]))
        if dropped:
            warn.append(f"取对数时去掉了 {dropped} 个 ≤ 0 的值")
        return out
    if kind in ("pct_control", "fold_control", "minus_control"):
        if not (0 <= ctrl < len(groups)) or len(groups[ctrl]) == 0:
            warn.append("对照组没有数据，未做归一化")
            return groups
        m = float(np.mean(groups[ctrl]))
        if kind == "minus_control":
            return [v - m for v in groups]
        if m == 0:
            warn.append("对照组均值为 0，无法归一化")
            return groups
        f = 100.0 if kind == "pct_control" else 1.0
        return [v / m * f for v in groups]
    if kind == "zscore":
        allv = np.concatenate([v for v in groups if len(v)]) if any(len(v) for v in groups) else np.array([])
        if len(allv) > 1 and allv.std(ddof=1) > 0:
            return [(v - allv.mean()) / allv.std(ddof=1) for v in groups]
        return groups
    if kind == "scale":
        k = float((tf or {}).get("k") or 1)
        return [v * k for v in groups]
    return groups


def drop_outliers(groups, method, warn):
    if method not in ("grubbs", "iqr"):
        return groups, [np.array([]) for _ in groups]
    kept, out = [], []
    for v in groups:
        k, o = (_grubbs(v) if method == "grubbs" else _iqr(v))
        kept.append(k)
        out.append(o)
    n = sum(len(o) for o in out)
    if n:
        warn.append(f"{'Grubbs 检验' if method == 'grubbs' else '1.5×IQR'} 剔除了 {n} 个离群值")
    return kept, out


# ------------------------------------------------------------------ statistics

def _correct(ps, method):
    ps = np.asarray(ps, dtype=float)
    if method in (None, "none") or len(ps) <= 1:
        return ps
    from statsmodels.stats.multitest import multipletests

    m = {"holm": "holm", "bonferroni": "bonferroni", "fdr_bh": "fdr_bh", "sidak": "sidak",
         "holm_sidak": "holm-sidak"}.get(method, "holm")
    return multipletests(ps, method=m)[1]


CORR_NAMES = {"holm": "Holm", "bonferroni": "Bonferroni", "fdr_bh": "Benjamini–Hochberg (FDR)", "sidak": "Šidák",
              "holm_sidak": "Holm–Šidák", "none": "不校正"}

TEST_NAMES = {
    "t": "Student t 检验（非配对）", "welch": "Welch t 检验", "paired_t": "配对 t 检验",
    "mwu": "Mann–Whitney U 检验", "wilcoxon": "Wilcoxon 符号秩检验",
    "anova_tukey": "单因素方差分析 + Tukey 多重比较", "anova_dunnett": "单因素方差分析 + Dunnett（与对照比较）",
    "anova_holm": "单因素方差分析 + 两两 t 检验（校正）", "welch_anova": "Welch 方差分析 + Games–Howell",
    "kruskal_dunn": "Kruskal–Wallis 检验 + Dunn 多重比较", "rm_anova": "重复测量方差分析 + 配对 t 检验（校正）",
    "friedman": "Friedman 检验 + Wilcoxon（校正）", "twoway": "双因素方差分析 + 组内比较",
    "linreg": "线性回归", "pearson": "Pearson 相关", "spearman": "Spearman 秩相关", "4pl": "四参数 logistic 拟合",
}


def _pairs_for(k, compare, control, pairs):
    if compare == "control":
        c = control if 0 <= control < k else 0
        return [(c, j) for j in range(k) if j != c]
    if compare == "pairs" and pairs:
        return [(int(a), int(b)) for a, b in pairs if 0 <= int(a) < k and 0 <= int(b) < k and int(a) != int(b)]
    return list(combinations(range(k), 2))


def _dunn(groups, pairs):
    allv = np.concatenate(groups)
    ranks = st.rankdata(allv)
    N = len(allv)
    _, counts = np.unique(allv, return_counts=True)
    ties = np.sum(counts ** 3 - counts)
    idx, mean_rank = 0, []
    for v in groups:
        mean_rank.append(ranks[idx:idx + len(v)].mean())
        idx += len(v)
    out = []
    for a, b in pairs:
        na, nb = len(groups[a]), len(groups[b])
        se = math.sqrt((N * (N + 1) / 12 - ties / (12 * (N - 1))) * (1 / na + 1 / nb))
        z = (mean_rank[a] - mean_rank[b]) / se if se > 0 else 0.0
        out.append(2 * st.norm.sf(abs(z)))
    return out


def _games_howell(groups, pairs):
    k = len(groups)
    out = []
    for a, b in pairs:
        va, vb = groups[a], groups[b]
        na, nb = len(va), len(vb)
        sa, sb = va.var(ddof=1) / na, vb.var(ddof=1) / nb
        se = math.sqrt((sa + sb) / 2)
        df = (sa + sb) ** 2 / (sa ** 2 / (na - 1) + sb ** 2 / (nb - 1)) if (sa + sb) > 0 else na + nb - 2
        q = abs(va.mean() - vb.mean()) / se if se > 0 else 0.0
        out.append(float(st.studentized_range.sf(q, k, df)) if se > 0 else 1.0)
    return out


def _normality(groups, names, alpha):
    """Per-group Shapiro–Wilk for the report; the decision uses the residuals
    pooled over all groups (the assumption ANOVA / t tests actually make),
    which is far less sensitive to chance than testing each small group."""
    res, unknown = [], False
    for v, n in zip(groups, names):
        if 3 <= len(v) <= 5000 and np.ptp(v) > 0:
            w, p = st.shapiro(v)
            res.append({"group": n, "W": _num(w), "p": float(p)})
        else:
            unknown = True
            res.append({"group": n, "W": None, "p": None})
    resid = np.concatenate([v - v.mean() for v in groups if len(v) >= 2]) if groups else np.array([])
    all_normal = True
    if 3 <= len(resid) <= 5000 and np.ptp(resid) > 0:
        w, p = st.shapiro(resid)
        res.append({"group": "残差（合并）", "W": _num(w), "p": float(p)})
        all_normal = p > alpha
    return res, all_normal, unknown


def column_stats(groups, names, sp, paired):
    """groups: list of arrays (already transformed / cleaned)."""
    test = sp.get("test", "auto") or "auto"
    alpha = float(sp.get("alpha") or 0.05)
    tails = int(sp.get("tails") or 2)
    alt = "two-sided" if tails == 2 else "greater"
    corr = sp.get("correction", "holm") or "holm"
    compare, control = sp.get("compare", "all"), int(sp.get("control") or 0)
    use = [i for i, v in enumerate(groups) if len(v) >= 2]
    out = {"method": None, "reason": "", "omnibus": None, "pairs": [], "normality": [], "levene": None, "notes": []}
    if test == "none":
        return out
    if len(use) < 2:
        out["notes"].append("至少需要两组、每组至少 2 个数值才能做检验")
        return out
    if paired:
        n_min = min(len(groups[i]) for i in use)
        if any(len(groups[i]) != n_min for i in use):
            out["notes"].append("配对数据各组长度不同，已按最短的组截齐")
        G = [groups[i][:n_min] for i in use]
    else:
        G = [groups[i] for i in use]
    N = [names[i] for i in use]
    k = len(G)
    norm, all_normal, unknown = _normality(G if not (paired and k == 2) else [G[0] - G[1]],
                                           N if not (paired and k == 2) else [f"{N[0]} − {N[1]}"], alpha)
    out["normality"] = norm
    lev = None
    if not paired and all(len(v) >= 2 for v in G):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s, p = st.levene(*G, center="median")
        if np.isfinite(p):
            lev = {"stat": _num(s), "p": float(p)}
    out["levene"] = lev
    equal_var = lev is None or lev["p"] > alpha
    reason = []
    if test == "auto":
        reason.append("Shapiro–Wilk（合并残差）：" + ("未偏离正态" if all_normal else "偏离正态") +
                      ("（部分组 n < 3）" if unknown else ""))
        if lev:
            reason.append(f"Brown–Forsythe：方差{'齐' if equal_var else '不齐'}（p = {lev['p']:.3f}）")
        if k == 2:
            test = ("paired_t" if all_normal else "wilcoxon") if paired else (
                ("t" if equal_var else "welch") if all_normal else "mwu")
        else:
            if paired:
                test = "rm_anova" if all_normal else "friedman"
            elif all_normal:
                test = ("anova_dunnett" if compare == "control" else "anova_tukey") if equal_var else "welch_anova"
            else:
                test = "kruskal_dunn"
        reason.append(f"→ {TEST_NAMES.get(test, test)}")
    out["reason"] = "；".join(reason)
    out["method"] = TEST_NAMES.get(test, test)
    two_tests = {"t", "welch", "paired_t", "mwu", "wilcoxon"}
    if k == 2 and test not in two_tests:
        test = {"anova_tukey": "t", "anova_dunnett": "t", "anova_holm": "t", "welch_anova": "welch",
                "kruskal_dunn": "mwu", "rm_anova": "paired_t", "friedman": "wilcoxon"}.get(test, "t")
        out["method"] = TEST_NAMES[test]
    if k > 2 and test in two_tests:
        # a two-group test chosen for several groups: pairwise, corrected
        pairs = _pairs_for(k, compare, control, sp.get("pairs"))
        ps, res = [], []
        for a, b in pairs:
            ps.append(_two(G[a], G[b], test, alt))
        adj = _correct(ps, corr)
        for (a, b), p, pa in zip(pairs, ps, adj):
            res.append(_pair_row(G, N, a, b, p, pa, TEST_NAMES[test] + f"（{CORR_NAMES.get(corr, corr)} 校正）"))
        out["pairs"] = res
        out["method"] = TEST_NAMES[test] + f"，两两比较 {CORR_NAMES.get(corr, corr)} 校正"
        return _remap(out, use)
    if k == 2:
        p = _two(G[0], G[1], test, alt)
        stat_txt = _two_stat(G[0], G[1], test, alt)
        out["omnibus"] = {"name": out["method"], "text": stat_txt, "p": p}
        out["pairs"] = [_pair_row(G, N, 0, 1, p, p, out["method"])]
        return _remap(out, use)
    pairs = _pairs_for(k, compare, control, sp.get("pairs"))
    if test in ("anova_tukey", "anova_dunnett", "anova_holm"):
        f, p = st.f_oneway(*G)
        dfb, dfw = k - 1, sum(len(v) for v in G) - k
        out["omnibus"] = {"name": "单因素方差分析", "text": f"F({dfb}, {dfw}) = {f:.3f}", "p": float(p)}
        if test == "anova_tukey":
            tk = st.tukey_hsd(*G)
            ci = tk.confidence_interval(0.95)
            out["pairs"] = [_pair_row(G, N, a, b, None, float(tk.pvalue[a, b]), "Tukey HSD",
                                      ci=(float(ci.low[b, a]), float(ci.high[b, a]))) for a, b in pairs]
        elif test == "anova_dunnett":
            c = control if 0 <= control < k else 0
            others = [j for j in range(k) if j != c]
            dn = st.dunnett(*[G[j] for j in others], control=G[c], alternative=alt)
            pmap = {j: float(pv) for j, pv in zip(others, dn.pvalue)}
            out["pairs"] = [_pair_row(G, N, c, j, None, pmap[j], "Dunnett") for j in others]
        else:
            ps = [_two(G[a], G[b], "t", alt) for a, b in pairs]
            adj = _correct(ps, corr)
            out["pairs"] = [_pair_row(G, N, a, b, p, pa, f"t 检验（{CORR_NAMES.get(corr, corr)} 校正）")
                            for (a, b), p, pa in zip(pairs, ps, adj)]
    elif test == "welch_anova":
        from statsmodels.stats.oneway import anova_oneway

        r = anova_oneway(G, use_var="unequal")
        out["omnibus"] = {"name": "Welch 方差分析", "text": f"F({r.df_num:.0f}, {r.df_denom:.1f}) = {r.statistic:.3f}",
                          "p": float(r.pvalue)}
        ps = _games_howell(G, pairs)
        out["pairs"] = [_pair_row(G, N, a, b, None, p, "Games–Howell") for (a, b), p in zip(pairs, ps)]
    elif test == "kruskal_dunn":
        h, p = st.kruskal(*G)
        out["omnibus"] = {"name": "Kruskal–Wallis", "text": f"H({k - 1}) = {h:.3f}", "p": float(p)}
        ps = _dunn(G, pairs)
        adj = _correct(ps, corr)
        out["pairs"] = [_pair_row(G, N, a, b, p0, pa, f"Dunn（{CORR_NAMES.get(corr, corr)} 校正）")
                        for (a, b), p0, pa in zip(pairs, ps, adj)]
    elif test == "rm_anova":
        import pandas as pd
        from statsmodels.stats.anova import AnovaRM

        n = len(G[0])
        df = pd.DataFrame({"s": np.tile(np.arange(n), k), "g": np.repeat(np.arange(k), n), "y": np.concatenate(G)})
        r = AnovaRM(df, "y", "s", within=["g"]).fit().anova_table
        out["omnibus"] = {"name": "重复测量方差分析",
                          "text": f"F({r['Num DF'].iloc[0]:.0f}, {r['Den DF'].iloc[0]:.0f}) = {r['F Value'].iloc[0]:.3f}",
                          "p": float(r["Pr > F"].iloc[0])}
        ps = [_two(G[a], G[b], "paired_t", alt) for a, b in pairs]
        adj = _correct(ps, corr)
        out["pairs"] = [_pair_row(G, N, a, b, p, pa, f"配对 t（{CORR_NAMES.get(corr, corr)} 校正）")
                        for (a, b), p, pa in zip(pairs, ps, adj)]
    elif test == "friedman":
        s, p = st.friedmanchisquare(*G)
        out["omnibus"] = {"name": "Friedman", "text": f"χ²({k - 1}) = {s:.3f}", "p": float(p)}
        ps = [_two(G[a], G[b], "wilcoxon", alt) for a, b in pairs]
        adj = _correct(ps, corr)
        out["pairs"] = [_pair_row(G, N, a, b, p0, pa, f"Wilcoxon（{CORR_NAMES.get(corr, corr)} 校正）")
                        for (a, b), p0, pa in zip(pairs, ps, adj)]
    return _remap(out, use)


def _two(a, b, test, alt):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if test == "t":
            return float(st.ttest_ind(a, b, equal_var=True, alternative=alt).pvalue)
        if test == "welch":
            return float(st.ttest_ind(a, b, equal_var=False, alternative=alt).pvalue)
        if test == "paired_t":
            return float(st.ttest_rel(a, b, alternative=alt).pvalue)
        if test == "mwu":
            return float(st.mannwhitneyu(a, b, alternative=alt).pvalue)
        if test == "wilcoxon":
            d = a - b
            if np.allclose(d, 0):
                return 1.0
            return float(st.wilcoxon(a, b, alternative=alt).pvalue)
    return float("nan")


def _two_stat(a, b, test, alt):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if test in ("t", "welch"):
            r = st.ttest_ind(a, b, equal_var=(test == "t"), alternative=alt)
            return f"t({r.df:.1f}) = {r.statistic:.3f}" if test == "welch" else f"t({len(a) + len(b) - 2}) = {r.statistic:.3f}"
        if test == "paired_t":
            r = st.ttest_rel(a, b, alternative=alt)
            return f"t({len(a) - 1}) = {r.statistic:.3f}"
        if test == "mwu":
            r = st.mannwhitneyu(a, b, alternative=alt)
            return f"U = {r.statistic:.1f}"
        if test == "wilcoxon":
            if np.allclose(a - b, 0):
                return "W = 0"
            r = st.wilcoxon(a, b, alternative=alt)
            return f"W = {r.statistic:.1f}"
    return ""


def _pair_row(G, N, a, b, p, p_adj, method, ci=None):
    diff = float(np.mean(G[b]) - np.mean(G[a])) if len(G[a]) and len(G[b]) else None
    return {"a": a, "b": b, "a_name": N[a], "b_name": N[b], "diff": _num(diff), "ci": [_num(ci[0]), _num(ci[1])] if ci else None,
            "p": float(p) if p is not None else None, "p_adj": float(p_adj), "stars": stars(p_adj), "method": method}


def _remap(out, use):
    for r in out["pairs"]:
        r["a"], r["b"] = use[r["a"]], use[r["b"]]
    return out


def grouped_stats(cats, series_names, cells, sp):
    """cells[c][s] = array.  Two-way ANOVA + comparisons of series within each category."""
    import pandas as pd

    alpha = float(sp.get("alpha") or 0.05)
    corr = sp.get("correction", "holm") or "holm"
    test = sp.get("test", "auto") or "auto"
    compare, control = sp.get("compare", "all"), int(sp.get("control") or 0)
    out = {"method": None, "reason": "", "omnibus": None, "pairs": [], "twoway": None, "notes": []}
    if test == "none":
        return out
    rows = [(c, s, y) for c in range(len(cats)) for s in range(len(series_names)) for y in cells[c][s]]
    if len(rows) >= 4 and len(cats) >= 2 and len(series_names) >= 2:
        try:
            import statsmodels.formula.api as smf
            from statsmodels.stats.anova import anova_lm

            df = pd.DataFrame(rows, columns=["A", "B", "y"])
            model = smf.ols("y ~ C(A) * C(B)", data=df).fit()
            tab = anova_lm(model, typ=2)
            names = {"C(A)": "分类（行）", "C(B)": "系列（列）", "C(A):C(B)": "交互作用"}
            out["twoway"] = [{"term": names.get(i, i), "df": _num(r["df"]), "F": _num(r["F"]), "p": float(r["PR(>F)"])}
                             for i, r in tab.iterrows() if i in names]
        except Exception as exc:  # noqa: BLE001
            out["notes"].append(f"双因素方差分析未完成：{exc}")
    S = len(series_names)
    pairs = _pairs_for(S, compare, control, sp.get("pairs"))
    nonpar = test in ("mwu", "kruskal_dunn")
    within = "mwu" if nonpar else ("t" if test in ("t", "anova_tukey", "twoway") else "welch")
    if test == "auto":
        within = "welch"
    ps, meta = [], []
    for c in range(len(cats)):
        for a, b in pairs:
            va, vb = cells[c][a], cells[c][b]
            if len(va) >= 2 and len(vb) >= 2:
                ps.append(_two(va, vb, within, "two-sided"))
                meta.append((c, a, b))
    adj = _correct(ps, corr)
    tname = TEST_NAMES[within]
    out["method"] = "双因素方差分析；每个分类内比较各系列：" + tname + f"（{CORR_NAMES.get(corr, corr)} 校正）"
    for (c, a, b), p, pa in zip(meta, ps, adj):
        va, vb = cells[c][a], cells[c][b]
        out["pairs"].append({"cat": c, "a": a, "b": b, "a_name": f"{cats[c]} · {series_names[a]}",
                             "b_name": f"{cats[c]} · {series_names[b]}", "diff": _num(float(vb.mean() - va.mean())),
                             "ci": None, "p": float(p), "p_adj": float(pa), "stars": stars(pa), "method": tname})
    return out


def _four_pl(x, bottom, top, logec50, hill):
    return bottom + (top - bottom) / (1 + 10 ** ((logec50 - x) * hill))


def xy_stats(series, sp, x_log):
    from scipy.optimize import curve_fit

    test = sp.get("test", "auto") or "auto"
    out = {"method": None, "fits": [], "notes": []}
    for s in series:
        xs = np.array([x for x, ys in s["points"] for _ in ys], dtype=float)
        ys = np.array([y for _, yy in s["points"] for y in yy], dtype=float)
        if len(xs) < 3:
            continue
        t = test if test != "auto" else ("4pl" if s.get("chart") == "dose" else "linreg")
        row = {"series": s["name"], "test": TEST_NAMES.get(t, t)}
        if t == "linreg":
            xx = np.log10(xs) if x_log else xs
            ok = np.isfinite(xx)
            r = st.linregress(xx[ok], ys[ok])
            row.update({"slope": _num(r.slope), "intercept": _num(r.intercept), "r2": _num(r.rvalue ** 2),
                        "p": float(r.pvalue), "line": [float(r.slope), float(r.intercept)]})
        elif t in ("pearson", "spearman"):
            f = st.pearsonr if t == "pearson" else st.spearmanr
            r = f(xs, ys)
            row.update({"r": _num(float(r.statistic)), "p": float(r.pvalue)})
        elif t == "4pl":
            ok = xs > 0
            if ok.sum() < 4:
                out["notes"].append(f"{s['name']}：至少需要 4 个大于 0 的浓度点")
                continue
            lx, yy = np.log10(xs[ok]), ys[ok]
            p0 = [yy.min(), yy.max(), np.median(lx), 1.0 if yy[np.argmax(lx)] > yy[np.argmin(lx)] else -1.0]
            try:
                popt, pcov = curve_fit(_four_pl, lx, yy, p0=p0, maxfev=20000)
                perr = np.sqrt(np.diag(pcov)) if np.all(np.isfinite(pcov)) else [np.nan] * 4
                pred = _four_pl(lx, *popt)
                ss_res, ss_tot = np.sum((yy - pred) ** 2), np.sum((yy - yy.mean()) ** 2)
                ec = 10 ** popt[2]
                lo, hi = 10 ** (popt[2] - 1.96 * perr[2]), 10 ** (popt[2] + 1.96 * perr[2])
                row.update({"bottom": _num(popt[0]), "top": _num(popt[1]), "ec50": _num(ec), "ec50_ci": [_num(lo), _num(hi)],
                            "hill": _num(popt[3]), "r2": _num(1 - ss_res / ss_tot if ss_tot > 0 else np.nan),
                            "curve": [float(v) for v in popt]})
            except Exception as exc:  # noqa: BLE001
                out["notes"].append(f"{s['name']}：拟合未收敛（{exc.__class__.__name__}）")
                continue
        out["fits"].append(row)
        out["method"] = TEST_NAMES.get(t, t)
    return out


# ------------------------------------------------------------------ plotting

class Ctx:
    def __init__(self, spec):
        style = spec.get("style") or {}
        self.size = max(MIN_FONT, int(style.get("size") or MIN_FONT))
        self.lw = float(style.get("line_width") or 2.0)
        self.pt = max(0.5, float(style.get("point_size") or 9))
        self.bar_w = float(style.get("bar_width") or 0.62)
        self.fill = style.get("fill", "solid")
        self.points = style.get("points", True)
        # how a point is outlined: "none" (no ring: the point is one colour), "color" a slightly darker shade of its own
        # colour, "black", "white"
        self.point_edge = style.get("point_edge") if style.get("point_edge") in ("color", "black", "white", "none") else "none"
        # style.palette = id of a library scheme; style.palette_colors (+ palette_kind "seq") = the user's own scheme
        self.palette, kind = PAL.resolve(style.get("palette", "dopamine"), style.get("palette_colors"), style.get("palette_kind"))
        self.stops = list(self.palette) if kind == PAL.SEQ else None
        self.fonts, self.main_font = _font_stack(style.get("font", "Times New Roman"))
        self.title = (style.get("title") or "").strip()

    def spread(self, n):
        """A light-to-dark scheme gives n colours from its lightest to its darkest to a figure with n series
        (call before asking for colours); a categorical scheme stays as it is."""
        if self.stops and n:
            self.palette = PAL.ramp(self.stops, n)
        return self

    def color(self, i, given=None):
        if given:
            try:
                mcolors.to_rgb(given)
                return given
            except ValueError:
                pass
        return self.palette[i % len(self.palette)]

    def face(self, c):
        if self.fill == "outline":
            return "white"
        if self.fill == "light":
            return _shade(c, -0.45)
        return c

    def edge(self, c):
        return _shade(c, 0.35) if self.fill != "outline" else c

    def pt_lw(self, k=0.5):
        """The width of the outline of a point: k line widths, less when the point is small (the ring must not
        swallow the dot)."""
        return min(self.lw * k, self.pt * 0.14)

    def pt_edge(self, c):
        """The outline of a point filled with colour c."""
        if self.point_edge == "black":
            return "#1A1A1A"
        if self.point_edge == "white":
            return "white"
        if self.point_edge == "color":
            return _shade(c, 0.2)
        return c


def _rc(ctx):
    return {
        "font.family": ctx.fonts, "font.size": ctx.size, "mathtext.fontset": "stix" if "Times" in ctx.main_font or
        "Serif" in ctx.main_font or "Roman" in ctx.main_font else "dejavusans",
        "axes.linewidth": ctx.lw, "axes.labelsize": ctx.size + 2, "axes.labelweight": "bold",
        "axes.titlesize": ctx.size + 4, "axes.titleweight": "bold", "axes.unicode_minus": True,
        "xtick.labelsize": ctx.size, "ytick.labelsize": ctx.size,
        "xtick.major.width": ctx.lw, "ytick.major.width": ctx.lw, "xtick.major.size": 8, "ytick.major.size": 8,
        "xtick.minor.width": ctx.lw * 0.7, "ytick.minor.width": ctx.lw * 0.7, "xtick.minor.size": 4.5, "ytick.minor.size": 4.5,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.pad": 6, "ytick.major.pad": 6,
        "legend.fontsize": ctx.size, "legend.frameon": False,
        "svg.fonttype": "path", "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
    }


def _snap(ax):
    return {id(a) for a in ax.get_children()}


def _tag(ax, before, gid):
    """Give every artist drawn since `before` an id prefix, so the page can click it."""
    k = 0
    for a in ax.get_children():
        if id(a) not in before and a.get_gid() is None:
            a.set_gid(f"{gid}-{k}")
            k += 1


def _legend(ax, axes, n):
    mode = (axes or {}).get("legend", "auto")
    if mode == "none" or n == 0:
        return
    kw = {"handlelength": 1.3, "handleheight": 1.0, "borderaxespad": 0.0}
    if mode == "top":
        leg = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=min(n, 4), columnspacing=1.2, **kw)
    elif mode == "inside":
        leg = ax.legend(loc="best", handlelength=1.3)
    elif mode == "custom" and axes.get("legend_xy"):
        x, y = axes["legend_xy"][:2]
        leg = ax.legend(loc="upper left", bbox_to_anchor=(float(x), float(y)), **kw)
    else:  # auto / right: outside the plotting area, never on top of the data
        leg = ax.legend(loc="upper left", bbox_to_anchor=(1.03, 1.0), **kw)
    if leg is not None:
        leg.set_gid("legend")


def _setup_axes(ax, ctx):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(ctx.lw)
    ax.tick_params(which="both", direction="out")
    ax.patch.set_gid("axes-bg")


def _swarm_offsets(ax, x, ys, max_half, diameter_pt, fig):
    """Beeswarm: horizontal offsets (data units) so points of one group do not overlap."""
    if len(ys) == 0:
        return np.array([])
    if len(ys) > 200:
        rng = np.random.default_rng(7)
        return rng.uniform(-max_half * 0.8, max_half * 0.8, len(ys))
    trans = ax.transData
    px_per_pt = fig.dpi / 72.0
    d = diameter_pt * px_per_pt * 1.05
    disp = trans.transform(np.column_stack([np.full(len(ys), x), ys]))
    x0 = disp[0, 0]
    half_px = abs(trans.transform((x + max_half, 0))[0] - x0)
    order = np.argsort(disp[:, 1])
    placed = []
    offs = np.zeros(len(ys))
    for i in order:
        y = disp[i, 1]
        near = [(px, py) for px, py in placed if abs(py - y) < d]
        best = 0.0
        if near:
            for k in range(0, 400):
                cand = (k // 2 + (k % 2)) * (1 if k % 2 else -1) * d * 0.5
                if all((cand - px) ** 2 + (y - py) ** 2 >= d * d for px, py in near):
                    best = cand
                    break
        best = max(-half_px, min(half_px, best))
        placed.append((best, y))
        offs[i] = best
    to_data = abs(trans.transform((x + 1, 0))[0] - x0)
    return offs / to_data if to_data else offs


def _ylim(ax, lo_data, hi_data, axes, scale, zero_base):
    y_min, y_max = axes.get("y_min"), axes.get("y_max")
    if scale == "linear":
        lo = min(0.0, lo_data) if zero_base else lo_data
        hi = hi_data
        span = hi - lo if hi > lo else (abs(hi) or 1.0)
        if not zero_base:
            lo = lo - span * 0.06
        hi = hi + span * 0.06
    else:
        base = 10 if scale == "log10" else 2
        # keep points off the frame: at least ~0.12 decade of room below / above
        lo = base ** math.floor(math.log(max(lo_data, 1e-300), base) - 0.12) if lo_data > 0 else 1e-3
        hi = base ** math.ceil(math.log(max(hi_data, 1e-300), base) + 0.05) if hi_data > 0 else 1.0
    if y_min not in (None, ""):
        lo = float(y_min)
    if y_max not in (None, ""):
        hi = float(y_max)
    ax.set_ylim(lo, hi)
    return lo, hi


def _apply_scale(ax, scale, axis="y"):
    if scale in ("log10", "log2"):
        base = 10 if scale == "log10" else 2
        (ax.set_yscale if axis == "y" else ax.set_xscale)("log", base=base)
        loc = ax.yaxis if axis == "y" else ax.xaxis
        loc.set_major_formatter(ticker.LogFormatterMathtext(base=base))
    else:
        loc = ax.yaxis if axis == "y" else ax.xaxis
        loc.set_major_locator(ticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        fmt = ticker.ScalarFormatter(useMathText=True)
        fmt.set_powerlimits((-3, 4))
        loc.set_major_formatter(fmt)


def _plain(v, _pos=None):
    if v == 0:
        return "0"
    if abs(v) >= 1e4 or abs(v) < 1e-3:
        e = int(math.floor(math.log10(abs(v))))
        m = v / 10 ** e
        return f"$10^{{{e}}}$" if abs(m - 1) < 1e-9 else f"${m:g}\\times10^{{{e}}}$"
    return f"{v:g}"


def _finalize_log(ax):
    """Readable log axes: few decades -> 1, 2, 5 x 10^n as plain numbers; many -> 10^n only."""
    for axis, scale, lim in ((ax.xaxis, ax.get_xscale(), ax.get_xlim()), (ax.yaxis, ax.get_yscale(), ax.get_ylim())):
        if scale != "log":
            continue
        base = getattr(axis.get_transform(), "base", 10)
        lo, hi = sorted(lim)
        if lo <= 0:
            continue
        axis.set_minor_formatter(ticker.NullFormatter())
        decades = math.log(hi / lo, base)
        if base == 10 and decades < 2.2:
            axis.set_major_locator(ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            axis.set_major_formatter(ticker.FuncFormatter(_plain))
            axis.set_minor_locator(ticker.LogLocator(base=10, subs=np.arange(1, 10) * 1.0))
        else:
            axis.set_major_locator(ticker.LogLocator(base=base, numticks=12))
            axis.set_major_formatter(ticker.LogFormatterMathtext(base=base))
            axis.set_minor_locator(ticker.LogLocator(base=base, subs=np.arange(2, 10) * 1.0 if base == 10 else (1.5,)))


def _step(ax, axes):
    step = axes.get("y_step")
    if step not in (None, "") and float(step) > 0 and ax.get_yscale() == "linear":
        ax.yaxis.set_major_locator(ticker.MultipleLocator(float(step)))


def _cmp_id(a, b):
    if isinstance(a, tuple):  # grouped: (category, series)
        return f"cmp-c{a[0]}-{min(a[1], b[1])}-{max(a[1], b[1])}"
    return f"cmp-{min(a, b)}-{max(a, b)}"


def _annotate(ax, fig, ctx, comps, xs, tops, scale, display, show_ns, hide=()):
    """comps: list of (key_a, key_b, p_adj); xs[key] = x position; tops[key] = highest drawn y."""
    if display == "none":
        return
    hidden = set(hide or ())
    items = [(a, b, p) for a, b, p in comps if p is not None and np.isfinite(p) and (show_ns or p < 0.05)
             and _cmp_id(a, b) not in hidden]
    if not items:
        return
    lo, hi = ax.get_ylim()
    logy = scale in ("log10", "log2")
    f = (lambda v: math.log10(v)) if logy else (lambda v: v)
    finv = (lambda v: 10 ** v) if logy else (lambda v: v)
    flo, fhi = f(lo), f(hi)
    rng = fhi - flo if fhi > flo else 1.0
    # vertical room for one bracket = tick + label height + a little air, from the font size
    ax_h_pt = max(ax.get_window_extent().height / fig.dpi * 72.0, 100.0)
    label_frac = (ctx.size * (0.62 if display == "stars" else 1.05)) / ax_h_pt
    tick = rng * 0.022
    gap = rng * 0.04
    step = rng * (0.022 + label_frac + 0.035)
    items.sort(key=lambda t: (abs(xs[t[1]] - xs[t[0]]), min(xs[t[0]], xs[t[1]])))
    placed = []  # (x1, x2, level)
    top_used = fhi - rng * 0.06
    for a, b, p in items:
        x1, x2 = sorted((xs[a], xs[b]))
        base = max(f(tops[k]) for k in tops if x1 - 1e-9 <= xs[k] <= x2 + 1e-9) + gap
        y = base
        for (px1, px2, py) in sorted(placed, key=lambda t: t[2]):
            if not (x2 < px1 - 1e-9 or x1 > px2 + 1e-9) and abs(py - y) < step * 0.98:
                y = py + step
        while any(not (x2 < px1 - 1e-9 or x1 > px2 + 1e-9) and abs(py - y) < step * 0.98 for px1, px2, py in placed):
            y += step
        placed.append((x1, x2, y))
        before = _snap(ax)
        ax.plot([x1, x1, x2, x2], [finv(y - tick), finv(y), finv(y), finv(y - tick)], color="#1A1A1A",
                lw=ctx.lw * 0.8, solid_capstyle="butt", clip_on=False, zorder=6)
        label = stars(p) if display == "stars" else fmt_p(p)
        is_ns = label == "ns"
        ax.text((x1 + x2) / 2, finv(y + rng * (0.004 if not is_ns and display == "stars" else 0.012)), label,
                ha="center", va="bottom", fontsize=ctx.size,
                fontweight="normal" if (is_ns or display != "stars") else "bold", color="#1A1A1A", zorder=7, clip_on=False)
        _tag(ax, before, _cmp_id(a, b))
        top_used = max(top_used, y + rng * (label_frac + 0.03))
    if top_used > fhi - rng * 0.02:
        ax.set_ylim(lo, finv(top_used + rng * 0.03))


def _category_axis(ax, fig, ctx, positions, labels, rotate):
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.tick_params(axis="x", length=8 if len(positions) else 0)
    if rotate == "auto":
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        boxes = [t.get_window_extent(r) for t in ax.get_xticklabels()]
        overlap = any(boxes[i].x1 + 4 > boxes[i + 1].x0 for i in range(len(boxes) - 1))
        rotate = 45 if overlap else 0
    for i, t in enumerate(ax.get_xticklabels()):
        t.set_gid(f"xtick-{i}")
    rotate = int(rotate or 0)
    if rotate:
        for t in ax.get_xticklabels():
            t.set_rotation(rotate)
            t.set_ha("right" if rotate < 90 else "center")
            t.set_rotation_mode("anchor")


def draw_column(fig, ax, ctx, spec, groups, names, colors, raw_excluded, stats_res):
    chart = spec.get("chart", "bar_dots")
    axes = spec.get("axes") or {}
    scale = axes.get("y_scale", "linear")
    err_kind = spec.get("error", "sd")
    err_dir = spec.get("error_dir", "both")
    k = len(groups)
    xs = np.arange(k, dtype=float)
    desc = [describe(v) for v in groups]
    _apply_scale(ax, scale)
    # data extent for limits
    logy = scale in ("log10", "log2")
    ce = [center_err(v, err_kind, logy, bool(spec.get("range_err"))) for v in groups]
    if logy and err_kind != "none" and chart in ("bar", "bar_dots", "dots", "mean", "line"):
        result_note = "对数坐标：柱高 / 横线为几何均值，误差线为对数尺度上的 " + {"sd": "SD", "sem": "SEM", "ci95": "95% CI"}.get(err_kind, "")
        if err_kind == "range" and spec.get("range_err"):
            result_note = "对数坐标：柱高 / 横线为几何均值，误差线从最小值到最大值"
    else:
        result_note = None
    tops, lows = [], []
    for v, (cm, el, eu) in zip(groups, ce):
        if not len(v):
            tops.append(np.nan)
            lows.append(np.nan)
            continue
        if chart in ("bar", "bar_dots", "dots", "mean", "line"):
            with_points = chart in ("bar_dots", "dots") and ctx.points
            hi = max(cm + eu, v.max() if with_points else -np.inf)
            lo = min(cm - el, v.min() if with_points else np.inf)
        else:
            hi, lo = v.max(), v.min()
        tops.append(hi)
        lows.append(lo)
    valid_hi = [t for t in tops if np.isfinite(t)]
    valid_lo = [t for t in lows if np.isfinite(t)]
    if not valid_hi:
        return {}
    if scale != "linear":
        pos = [x for v in groups for x in v if x > 0]
        lo_d = min(pos) if pos else 1e-3
        valid_lo = [max(lo_d * 0.5, x) if x <= 0 else x for x in valid_lo]
    zero_base = chart in ("bar", "bar_dots") and scale == "linear"
    lo, hi = _ylim(ax, min(valid_lo), max(valid_hi), axes, scale, zero_base)
    bottom = lo if scale != "linear" else 0.0
    w = ctx.bar_w
    for i, (v, d, c) in enumerate(zip(groups, desc, colors)):
        if not len(v):
            continue
        before = _snap(ax)
        x = xs[i]
        cm, el, eu = ce[i]
        if chart in ("bar", "bar_dots"):
            ax.bar(x, cm - bottom, w, bottom=bottom, color=ctx.face(c), edgecolor=ctx.edge(c),
                   linewidth=ctx.lw, zorder=2)
            if err_kind != "none" and eu > 0:
                lower = 0 if err_dir == "up" else el
                ax.errorbar(x, cm, yerr=[[lower], [eu]], fmt="none", ecolor="#1A1A1A", elinewidth=ctx.lw,
                            capsize=w * 18, capthick=ctx.lw, zorder=4)
        elif chart == "box":
            bp = ax.boxplot([v], positions=[x], widths=w * 0.85, patch_artist=True, showfliers=not ctx.points,
                            whis=1.5, manage_ticks=False, zorder=2,
                            boxprops={"facecolor": ctx.face(c) if ctx.fill != "solid" else _shade(c, -0.15),
                                      "edgecolor": ctx.edge(c), "linewidth": ctx.lw},
                            medianprops={"color": "#1A1A1A", "linewidth": ctx.lw * 1.2},
                            whiskerprops={"color": ctx.edge(c), "linewidth": ctx.lw},
                            capprops={"color": ctx.edge(c), "linewidth": ctx.lw},
                            flierprops={"marker": "o", "markersize": ctx.pt * 0.6, "markerfacecolor": "white",
                                        "markeredgecolor": ctx.edge(c)})
            del bp
        elif chart == "violin":
            if len(v) >= 2 and np.ptp(v) > 0:
                vp = ax.violinplot([v], positions=[x], widths=w * 1.1, showmeans=False, showextrema=False,
                                   showmedians=False)
                for body in vp["bodies"]:
                    body.set_facecolor(ctx.face(c) if ctx.fill != "solid" else _shade(c, -0.1))
                    body.set_edgecolor(ctx.edge(c))
                    body.set_linewidth(ctx.lw * 0.9)
                    body.set_alpha(0.9)
                    body.set_zorder(2)
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            ax.vlines(x, q1, q3, color="#1A1A1A", lw=ctx.lw * 2.6, zorder=4)
            ax.scatter([x], [med], s=(ctx.pt * 0.9) ** 2, color="white", edgecolor="#1A1A1A", linewidth=ctx.lw * 0.6,
                       zorder=5)
        elif chart == "dots":
            ax.hlines(cm, x - w * 0.38, x + w * 0.38, color="#1A1A1A", lw=ctx.lw * 1.4, zorder=4)
            if err_kind != "none" and eu > 0:
                ax.errorbar(x, cm, yerr=[[0 if err_dir == "up" else el], [eu]], fmt="none", ecolor="#1A1A1A",
                            elinewidth=ctx.lw, capsize=w * 12, capthick=ctx.lw, zorder=4)
        elif chart in ("mean", "line"):
            if err_kind != "none" and eu > 0:
                ax.errorbar(x, cm, yerr=[[0 if err_dir == "up" else el], [eu]], fmt="none", ecolor="#1A1A1A",
                            elinewidth=ctx.lw, capsize=w * 12, capthick=ctx.lw, zorder=4)
            ax.plot([x], [cm], linestyle="none", marker="o", markersize=ctx.pt * 1.3, markerfacecolor=ctx.face(c),
                    markeredgecolor=c if ctx.fill == "outline" else ctx.pt_edge(c), markeredgewidth=ctx.pt_lw(0.6), zorder=5,
                    clip_on=False)
        elif chart == "float":
            ax.bar(x, v.max() - v.min(), w, bottom=v.min(), color=ctx.face(c), edgecolor=ctx.edge(c), linewidth=ctx.lw,
                   zorder=2)
            ax.hlines(cm, x - w / 2, x + w / 2, color="#1A1A1A", lw=ctx.lw * 1.2, zorder=4)
        _tag(ax, before, f"group-{i}")
    if chart == "line":
        have = [i for i in range(k) if len(groups[i])]
        before = _snap(ax)
        ax.plot([xs[i] for i in have], [ce[i][0] for i in have], color="#1A1A1A", lw=ctx.lw, zorder=3)
        _tag(ax, before, "meanline")
    # individual points (after limits so the swarm knows the scale)
    show_points = ctx.points and chart in ("bar_dots", "box", "violin", "dots", "paired", "float")
    if show_points or chart == "paired":
        fig.canvas.draw_idle()
        offsets = {}
        for i, (v, c) in enumerate(zip(groups, colors)):
            if not len(v):
                continue
            if chart == "paired":
                offs = np.zeros(len(v))
            else:
                half = w * (0.30 if chart in ("bar_dots", "dots", "float") else 0.22)
                offs = _swarm_offsets(ax, xs[i], v, half, ctx.pt, fig)
            offsets[i] = offs
            before = _snap(ax)
            pc = _shade(c, 0.25) if ctx.fill == "solid" else c
            if chart in ("bar_dots", "float") and ctx.fill == "solid":
                fcol, ecol = "white", _shade(c, 0.45)
            else:
                fcol, ecol = pc, ctx.pt_edge(pc)
            ax.scatter(xs[i] + offs, v, s=ctx.pt ** 2, facecolor=fcol, edgecolor=ecol, linewidth=ctx.pt_lw(0.55),
                       zorder=5, clip_on=False)
            _tag(ax, before, f"group-{i}-p")
        if chart == "paired":
            n = min(len(v) for v in groups if len(v)) if any(len(v) for v in groups) else 0
            for r in range(n):
                ax.plot(xs, [v[r] if r < len(v) else np.nan for v in groups], color="#8C8C8C", lw=ctx.lw * 0.7,
                        zorder=3, alpha=0.9)
            for i, d in enumerate(desc):
                if d.get("n"):
                    ax.hlines(d["mean"], xs[i] - w * 0.3, xs[i] + w * 0.3, color="#1A1A1A", lw=ctx.lw * 1.6, zorder=6)
    # excluded outliers, hollow grey
    for i, o in enumerate(raw_excluded):
        if len(o) and spec.get("show_excluded"):
            ax.scatter(np.full(len(o), xs[i]), o, s=ctx.pt ** 2, facecolor="none", edgecolor="#9A9A9A",
                       linewidth=ctx.lw * 0.6, zorder=5, marker="o")
    ax.set_xlim(-0.6, k - 0.4)
    _category_axis(ax, fig, ctx, xs, names, axes.get("rotate", "auto"))
    _step(ax, axes)
    st_ = (spec.get("stats") or {})
    keys = {i: xs[i] for i in range(k)}
    tops_d = {i: (tops[i] if np.isfinite(tops[i]) else lo) for i in range(k)}
    comps = [(r["a"], r["b"], r["p_adj"]) for r in (stats_res or {}).get("pairs", [])]
    _annotate(ax, fig, ctx, comps, keys, tops_d, scale, st_.get("display", "stars"), st_.get("show_ns", False),
              st_.get("hide"))
    return {"desc": desc, "note": result_note}


def draw_hist(fig, ax, ctx, spec, groups, names, colors):
    axes = spec.get("axes") or {}
    allv = np.concatenate([v for v in groups if len(v)]) if any(len(v) for v in groups) else np.array([0.0])
    bins = np.histogram_bin_edges(allv, bins=spec.get("bins") or "fd")
    if len(bins) > 60:
        bins = np.histogram_bin_edges(allv, bins=40)
    multi = sum(1 for v in groups if len(v)) > 1
    for i, (v, n, c) in enumerate(zip(groups, names, colors)):
        if len(v):
            before = _snap(ax)
            ax.hist(v, bins=bins, color=c, alpha=0.62 if multi else 0.9, edgecolor=_shade(c, 0.35), linewidth=ctx.lw * 0.7,
                    label=n, zorder=2)
            _tag(ax, before, f"group-{i}")
    _apply_scale(ax, axes.get("y_scale", "linear"))
    if multi:
        _legend(ax, axes, sum(1 for v in groups if len(v)))
    if not axes.get("y_title"):
        ax.set_ylabel("频数")


def draw_xy(fig, ax, ctx, spec, series, colors, fits):
    axes = spec.get("axes") or {}
    chart = spec.get("chart", "line")
    err_kind = spec.get("error", "sd")
    xscale, yscale = axes.get("x_scale", "linear"), axes.get("y_scale", "linear")
    if chart == "dose" and xscale == "linear":
        xscale = "log10"
    fitmap = {f["series"]: f for f in (fits or {}).get("fits", [])}
    all_x, all_y = [], []
    for si, (s, c) in enumerate(zip(series, colors)):
        before = _snap(ax)
        _draw_series(ax, ctx, s, c, chart, err_kind, xscale, fitmap, all_x, all_y, spec.get("err_style"), yscale != "linear")
        _tag(ax, before, f"series-{si}")
    _xy_finish(ax, axes, series, chart, xscale, yscale, all_y)


def _draw_series(ax, ctx, s, c, chart, err_kind, xscale, fitmap, all_x, all_y, err_style=None, logy=False):
    pts = sorted(((float(x), _arr(ys)) for x, ys in s["points"] if len(_arr(ys))), key=lambda t: t[0])
    if xscale == "log10":
        pts = [p for p in pts if p[0] > 0]
    if not pts:
        return
    X = np.array([p[0] for p in pts])
    M = np.array([p[1].mean() for p in pts])
    E = np.array([_err(describe(p[1]), err_kind) if len(p[1]) > 1 else 0 for p in pts])
    E = np.where(np.isfinite(E), E, 0)
    all_x += list(X)
    all_y += list(M + E) + list(M - E)
    mk = {"marker": "o", "markersize": ctx.pt, "markerfacecolor": c, "markeredgecolor": ctx.pt_edge(c),
          "markeredgewidth": ctx.lw * 0.5}
    if chart == "scatter":
        for x, ys in pts:
            ax.scatter(np.full(len(ys), x), ys, s=ctx.pt ** 2, color=c, edgecolor=ctx.pt_edge(c),
                       linewidth=ctx.pt_lw(0.5), zorder=4, label=None)
        ax.scatter([], [], s=ctx.pt ** 2, color=c, edgecolor=ctx.pt_edge(c), linewidth=ctx.pt_lw(0.5), label=s["name"])
        f = fitmap.get(s["name"])
        if f and f.get("line"):
            xx = np.linspace(X.min(), X.max(), 200)
            lx = np.log10(xx) if xscale == "log10" else xx
            ax.plot(xx, f["line"][0] * lx + f["line"][1], color=_shade(c, 0.2), lw=ctx.lw * 1.2, zorder=3)
    elif chart == "dose":
        if err_kind != "none" and not (err_style == "band" and _err_band(ax, X, M, E, c, logy)):
            ax.errorbar(X, M, yerr=E, fmt="none", ecolor="#1A1A1A",
                        elinewidth=ctx.lw * 0.8, capsize=6, capthick=ctx.lw * 0.8, zorder=3)
        ax.plot(X, M, linestyle="none", label=s["name"], zorder=4, **mk)
        f = fitmap.get(s["name"])
        if f and f.get("curve"):
            xx = np.logspace(np.log10(X.min()) - 0.3, np.log10(X.max()) + 0.3, 300)
            ax.plot(xx, _four_pl(np.log10(xx), *f["curve"]), color=_shade(c, 0.15), lw=ctx.lw * 1.3, zorder=3)
    else:
        # the line through the means; its error as a see-through band of the same colour (bars when asked for)
        if err_kind != "none" and not (err_style != "bar" and _err_band(ax, X, M, E, c, logy)):
            ax.errorbar(X, M, yerr=E, fmt="none", ecolor=_shade(c, 0.35), elinewidth=ctx.lw * 0.9, capsize=6,
                        capthick=ctx.lw * 0.9, zorder=3)
        ax.plot(X, M, color=c, lw=ctx.lw * 1.8, label=s["name"], zorder=4, **{**mk, "markersize": ctx.pt * 1.2})


def _err_band(ax, X, M, E, c, log=False):
    """The error around a line as a see-through band of its colour.  -> whether it was drawn (one point has no band)."""
    X, M, E = np.asarray(X, float), np.asarray(M, float), np.asarray(E, float)
    if len(X) < 2 or not E.size or not np.nanmax(E) > 0:
        return False
    lo, hi = M - E, M + E
    if log:                                                     # a band cannot reach zero on a log axis
        lo = np.where(lo > 0, lo, M * 0.2)
    ax.fill_between(X, lo, hi, color=c, alpha=0.22, lw=0, zorder=2)
    return True


def _xy_finish(ax, axes, series, chart, xscale, yscale, all_y):
    _apply_scale(ax, xscale, "x")
    _apply_scale(ax, yscale, "y")
    if all_y:
        lo, hi = min(all_y), max(all_y)
        if yscale == "linear":
            span = (hi - lo) or abs(hi) or 1
            ax.set_ylim(axes.get("y_min") if axes.get("y_min") not in (None, "") else lo - span * 0.08,
                        axes.get("y_max") if axes.get("y_max") not in (None, "") else hi + span * 0.08)
        else:
            _ylim(ax, max(min(y for y in all_y if y > 0), 1e-300) if any(y > 0 for y in all_y) else 1e-3, hi, axes, yscale, False)
    if axes.get("x_min") not in (None, "") or axes.get("x_max") not in (None, ""):
        ax.set_xlim(float(axes["x_min"]) if axes.get("x_min") not in (None, "") else None,
                    float(axes["x_max"]) if axes.get("x_max") not in (None, "") else None)
    _step(ax, axes)
    if len(series) > 1 or chart == "dose":
        _legend(ax, axes, len(series))


def draw_grouped(fig, ax, ctx, spec, cats, sers, cells, colors, stats_res):
    axes = spec.get("axes") or {}
    chart = spec.get("chart", "gbar_dots")
    scale = axes.get("y_scale", "linear")
    err_kind = spec.get("error", "sd")
    C, S = len(cats), len(sers)
    group_w = min(0.84, 0.28 * S + 0.2)
    # spec["v"] >= 2 (and the kinds added with it): the bar width option widens or narrows the groups, and boxes
    # take the fill option; before, grouped graphs ignored both, and graphs saved then must stay as they were
    wide = (spec.get("v") or 1) >= 2 or chart in ("gdots", "gviolin")
    if wide:
        group_w = min(0.96, group_w * ctx.bar_w / 0.62)
    box_face = (lambda c_: ctx.face(c_) if ctx.fill != "solid" else _shade(c_, -0.15)) if wide else (lambda c_: _shade(c_, -0.15))
    bw = group_w / S
    range_err = err_kind == "range" and wide     # smallest .. largest value; ignored before, like the bar width
    _apply_scale(ax, scale)
    pos, tops = {}, {}
    los, his = [], []
    for c in range(C):
        for s in range(S):
            x = c + (s - (S - 1) / 2) * bw
            pos[(c, s)] = x
            v = cells[c][s]
            if len(v):
                d = describe(v)
                e = _err(d, err_kind) if err_kind != "none" else 0
                e = 0 if not np.isfinite(e) else e
                el = eu = e
                if range_err:
                    el, eu = d["mean"] - v.min(), v.max() - d["mean"]
                spread = chart in ("gbox", "gviolin")   # drawn from the values themselves, not mean ± error
                hi = max(d["mean"] + eu, v.max() if ctx.points and chart != "gbar" else -np.inf) if not spread else v.max()
                lo = min(d["mean"] - el, v.min() if (ctx.points or chart != "gdots") else np.inf) if not spread else v.min()
                tops[(c, s)] = hi
                his.append(hi)
                los.append(lo)
    if not his:
        return
    lo, hi = _ylim(ax, min(los) if scale == "linear" else min([x for x in los if x > 0] or [1e-3]), max(his), axes,
                   scale, chart in ("gbar", "gbar_dots") and scale == "linear")
    bottom = 0.0 if scale == "linear" else lo
    for c in range(C):
        for s in range(S):
            v = cells[c][s]
            if not len(v):
                continue
            x, col = pos[(c, s)], colors[s]
            before = _snap(ax)
            d = describe(v)
            e = _err(d, err_kind) if err_kind != "none" else 0
            e = 0 if not np.isfinite(e) else e
            el = eu = e
            if range_err:
                el, eu = d["mean"] - v.min(), v.max() - d["mean"]
                e = max(el, eu)
            if chart in ("gbar", "gbar_dots"):
                ax.bar(x, d["mean"] - bottom, bw * 0.9, bottom=bottom, color=ctx.face(col), edgecolor=ctx.edge(col),
                       linewidth=ctx.lw, zorder=2, label=sers[s] if c == 0 else None)
                if err_kind != "none" and e > 0:
                    ax.errorbar(x, d["mean"], yerr=[[0 if spec.get("error_dir") == "up" else el], [eu]], fmt="none",
                                ecolor="#1A1A1A", elinewidth=ctx.lw, capsize=bw * 16, capthick=ctx.lw, zorder=4)
            elif chart == "gdots":
                if err_kind != "none" and e > 0:
                    ax.errorbar(x, d["mean"], yerr=[[0 if spec.get("error_dir") == "up" else el], [eu]], fmt="none",
                                ecolor="#1A1A1A", elinewidth=ctx.lw, capsize=bw * 12, capthick=ctx.lw, zorder=4)
                if ctx.points:   # a line at the mean; the values are drawn below
                    ax.hlines(d["mean"], x - bw * 0.36, x + bw * 0.36, color="#1A1A1A", lw=ctx.lw * 1.4, zorder=4)
                else:
                    ax.plot([x], [d["mean"]], linestyle="none", marker="o", markersize=ctx.pt * 1.2, markerfacecolor=ctx.face(col),
                            markeredgecolor=col if ctx.fill == "outline" else ctx.pt_edge(col), markeredgewidth=ctx.pt_lw(0.6), zorder=5)
            elif chart == "gviolin":
                if len(v) >= 2 and np.ptp(v) > 0:
                    vp = ax.violinplot([v], positions=[x], widths=bw * 0.9, showmeans=False, showextrema=False, showmedians=False)
                    for body in vp["bodies"]:
                        body.set_facecolor(ctx.face(col) if ctx.fill != "solid" else _shade(col, -0.1))
                        body.set_edgecolor(ctx.edge(col))
                        body.set_linewidth(ctx.lw * 0.9)
                        body.set_alpha(0.9)
                        body.set_zorder(2)
                q1, med, q3 = np.percentile(v, [25, 50, 75])
                ax.vlines(x, q1, q3, color="#1A1A1A", lw=ctx.lw * 2.2, zorder=4)
                ax.scatter([x], [med], s=(ctx.pt * 0.75) ** 2, color="white", edgecolor="#1A1A1A", linewidth=ctx.lw * 0.6, zorder=6)
            else:
                ax.boxplot([v], positions=[x], widths=bw * 0.8, patch_artist=True, showfliers=not ctx.points,
                           manage_ticks=False, zorder=2,
                           boxprops={"facecolor": box_face(col), "edgecolor": ctx.edge(col), "linewidth": ctx.lw},
                           medianprops={"color": "#1A1A1A", "linewidth": ctx.lw * 1.2},
                           whiskerprops={"color": ctx.edge(col), "linewidth": ctx.lw},
                           capprops={"color": ctx.edge(col), "linewidth": ctx.lw})
                if c == 0:
                    ax.bar([np.nan], [np.nan], color=box_face(col), edgecolor=ctx.edge(col), label=sers[s])
            _tag(ax, before, f"series-{s}-c{c}")
    if chart in ("gdots", "gviolin"):   # legend keys that do not depend on which cells have values
        for s in range(S):
            if chart == "gdots":
                ax.plot([], [], linestyle="none", marker="o", markersize=ctx.pt, markerfacecolor=ctx.face(colors[s]) if not ctx.points else colors[s],
                        markeredgecolor=ctx.pt_edge(colors[s]), markeredgewidth=ctx.pt_lw(0.5), label=sers[s])
            else:
                ax.bar([np.nan], [np.nan], color=ctx.face(colors[s]) if ctx.fill != "solid" else _shade(colors[s], -0.1),
                       edgecolor=ctx.edge(colors[s]), label=sers[s])
    if ctx.points and chart in ("gbar_dots", "gbox", "gdots", "gviolin"):
        fig.canvas.draw_idle()
        for (c, s), x in pos.items():
            v = cells[c][s]
            if len(v):
                col = colors[s]
                before = _snap(ax)
                offs = _swarm_offsets(ax, x, v, bw * 0.28, ctx.pt * 0.85, fig)
                fcol, ecol = ("white", _shade(col, 0.45)) if (ctx.fill == "solid" and chart == "gbar_dots") else (col, ctx.pt_edge(col))
                ax.scatter(x + offs, v, s=(ctx.pt * 0.85) ** 2, facecolor=fcol, edgecolor=ecol, linewidth=ctx.pt_lw(0.5),
                           zorder=5, clip_on=False)
                _tag(ax, before, f"series-{s}-c{c}-p")
    ax.set_xlim(-0.6, C - 0.4)
    _category_axis(ax, fig, ctx, np.arange(C), cats, axes.get("rotate", "auto"))
    _step(ax, axes)
    _legend(ax, axes, S)
    st_ = (spec.get("stats") or {})
    comps = [((r["cat"], r["a"]), (r["cat"], r["b"]), r["p_adj"]) for r in (stats_res or {}).get("pairs", [])]
    tops_d = {k: tops.get(k, lo) for k in pos}
    _annotate(ax, fig, ctx, comps, pos, tops_d, scale, st_.get("display", "stars"), st_.get("show_ns", False),
              st_.get("hide"))


# ------------------------------------------------------------------ report

def _report_xlsx(spec, names, groups, excluded, desc, res, kind):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = Workbook()
    head = Font(bold=True)
    fill = PatternFill("solid", fgColor="EEEBE4")

    def sheet(title, rows, widths=None):
        ws = wb.create_sheet(title)
        for r in rows:
            ws.append(r)
        if rows:
            for c in ws[1]:
                c.font, c.fill = head, fill
        for i, w in enumerate(widths or [], 1):
            ws.column_dimensions[chr(64 + i) if i <= 26 else "A"].width = w
        return ws

    wb.remove(wb.active)
    if kind == "column":
        n = max([len(v) for v in groups] + [0])
        rows = [list(names)] + [[(float(v[i]) if i < len(v) else None) for v in groups] for i in range(n)]
        sheet("数据", rows, [14] * len(names))
        drows = [["组", "n", "均值", "SD", "SEM", "中位数", "Q1", "Q3", "最小值", "最大值", "95% CI 下限", "95% CI 上限", "CV%", "剔除"]]
        for nm, d, o in zip(names, desc, excluded):
            drows.append([nm, d.get("n")] + [(_num(d.get(k), 6) if d.get("n") else None) for k in
                                              ("mean", "sd", "sem", "median", "q1", "q3", "min", "max", "ci_low", "ci_high", "cv")]
                         + [", ".join(f"{x:g}" for x in o) if len(o) else ""])
        sheet("描述统计", drows, [14, 6] + [12] * 12)
    t = [["项目", "结果"], ["方法", res.get("method") or "—"]]
    if res.get("reason"):
        t.append(["选择依据", res["reason"]])
    om = res.get("omnibus")
    if om:
        t.append([om.get("name", "总体检验"), f"{om.get('text', '')}，{fmt_p(om.get('p'))}"])
    for nr in res.get("normality") or []:
        t.append([f"Shapiro–Wilk · {nr['group']}", f"W = {nr['W']}，{fmt_p(nr['p'])}" if nr.get("p") is not None else "n < 3，未检验"])
    if res.get("levene"):
        t.append(["Brown–Forsythe 方差齐性", f"{fmt_p(res['levene']['p'])}"])
    for tw in res.get("twoway") or []:
        t.append([f"双因素方差分析 · {tw['term']}", f"F({tw['df']}) = {tw['F']}，{fmt_p(tw['p'])}"])
    for f in res.get("fits") or []:
        t.append([f"{f['series']} · {f['test']}", json.dumps({k: v for k, v in f.items() if k not in ("series", "test", "line", "curve")},
                                                              ensure_ascii=False)])
    for note in res.get("notes") or []:
        t.append(["说明", note])
    ws = sheet("检验结果", t, [34, 80])
    for row in ws.iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
    if res.get("pairs"):
        prs = [["比较 A", "比较 B", "均值差 (B − A)", "95% CI", "p", "校正后 p", "显著性", "方法"]]
        for r in res["pairs"]:
            ci = f"{r['ci'][0]} ~ {r['ci'][1]}" if r.get("ci") else ""
            prs.append([r["a_name"], r["b_name"], r.get("diff"), ci, r.get("p"), r.get("p_adj"), r.get("stars"), r.get("method")])
        sheet("两两比较", prs, [18, 18, 14, 22, 12, 12, 8, 36])
    ps = sheet("参数", [["生成时间", datetime.now().strftime("%Y-%m-%d %H:%M:%S")], ["引擎", f"zlab plot_stats {VERSION}"],
                        ["参数（JSON）", json.dumps({k: v for k, v in spec.items() if k not in ("groups", "series", "cells")},
                                                  ensure_ascii=False, indent=1)]], [16, 100])
    ps["B3"].alignment = Alignment(wrap_text=True, vertical="top")
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ------------------------------------------------------------------ entry point

def _figsize(spec, kind, k):
    style = spec.get("style") or {}
    w, h = style.get("width"), style.get("height")
    if kind == "column":
        dw = min(14.0, max(4.6, 2.4 + 1.0 * k))
    elif kind == "grouped":
        dw = min(16.0, max(6.0, 3.6 + 1.25 * k))
    else:
        dw = 7.2
    return (float(w) if w else dw), (float(h) if h else 6.2)


def _render(fig, fmt, main_font, dpi=600):
    buf = io.BytesIO()
    kw = {"bbox_inches": "tight", "pad_inches": 0.18, "facecolor": "white"}
    if fmt == "png":
        fig.savefig(buf, format="png", dpi=dpi, **kw)
    elif fmt == "png_preview":
        fig.savefig(buf, format="png", dpi=110, **kw)
    elif fmt == "tiff":
        pbuf = io.BytesIO()
        fig.savefig(pbuf, format="png", dpi=dpi, **kw)
        from PIL import Image

        im = Image.open(io.BytesIO(pbuf.getvalue())).convert("RGB")
        im.save(buf, format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
    elif fmt == "pdf":
        fig.savefig(buf, format="pdf", **kw)
    elif fmt == "svg_edit":
        with matplotlib.rc_context({"svg.fonttype": "none"}):
            fig.savefig(buf, format="svg", **kw)
        data = buf.getvalue().decode("utf-8")
        # editing programs should pick the real Times New Roman when present
        data = data.replace(f"font-family:{main_font}", "font-family:'Times New Roman', '" + main_font + "', serif") \
            if "Times" in main_font or "Liberation Serif" in main_font else data
        return data.encode("utf-8")
    else:
        fig.savefig(buf, format="svg", **kw)
    return buf.getvalue()


LAYER_FORMATS = ("png", "pdf", "svg_edit", "tiff")


def _render_layers(fig, fmt, main_font, dpi=600):
    """The figure as two files of one size that fit on top of each other: the drawing with no lettering at all, and the
    lettering alone on a clear ground (the numbers along the axes, the titles, the legend, the stars and p values).
    -> (figure, labels)"""
    from matplotlib.axes import Axes
    from matplotlib.axis import Axis, Tick
    from matplotlib.figure import Figure
    from matplotlib.legend import Legend
    from matplotlib.table import Table
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    tight, pad = fig.get_tightbbox(fig.canvas.get_renderer()), 0.18
    box = Bbox.from_extents(tight.x0 - pad, tight.y0 - pad, tight.x1 + pad, tight.y1 + pad)      # one frame for both
    legends = fig.findobj(Legend)
    in_legend = {id(a) for lg in legends for a in lg.findobj()}
    lettering = [a for a in fig.findobj(Text) if id(a) not in in_legend] + legends
    holders = (Figure, Axes, Axis, Tick, Table, Legend)          # they only hold other things: hidden, their lettering would go too
    drawing = [a for a in fig.findobj() if not isinstance(a, holders + (Text,)) and id(a) not in in_legend]

    def write(hidden, clear):
        was = [(a, a.get_visible()) for a in hidden]
        for a in hidden:
            a.set_visible(False)
        try:
            buf = io.BytesIO()
            kw = {"bbox_inches": box, "pad_inches": 0, "facecolor": "none" if clear else "white", "transparent": clear}
            if fmt in ("png", "tiff"):
                fig.savefig(buf, format="png", dpi=dpi, **kw)
                if fmt == "tiff":
                    from PIL import Image

                    im = Image.open(io.BytesIO(buf.getvalue())).convert("RGBA" if clear else "RGB")
                    buf = io.BytesIO()
                    im.save(buf, format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
            elif fmt == "pdf":
                fig.savefig(buf, format="pdf", **kw)
            else:
                with matplotlib.rc_context({"svg.fonttype": "none"}):
                    fig.savefig(buf, format="svg", **kw)
                if "Times" in main_font or "Liberation Serif" in main_font:
                    return buf.getvalue().decode("utf-8").replace(f"font-family:{main_font}", "font-family:'Times New Roman', '" + main_font + "', serif").encode("utf-8")
            return buf.getvalue()
        finally:
            for a, v in was:
                a.set_visible(v)

    return write(lettering, False), write(drawing, True)


def render_outputs(fig, outputs, main_font, dpi):
    """The files asked for.  "<format>_layers" gives two: "<format>_figure" and "<format>_labels"."""
    files = {}
    for fmt in outputs:
        if fmt in ("svg", "svg_edit", "png", "pdf", "tiff", "png_preview"):
            files[fmt] = _render(fig, fmt, main_font, dpi)
        elif fmt.endswith("_layers") and fmt[:-7] in LAYER_FORMATS:
            files[fmt[:-7] + "_figure"], files[fmt[:-7] + "_labels"] = _render_layers(fig, fmt[:-7], main_font, dpi)
    return files


def run(spec):
    warn = []
    kind = spec.get("kind", "column")
    ctx = Ctx(spec)
    sp = spec.get("stats") or {}
    axes = spec.get("axes") or {}
    outputs = spec.get("outputs") or ["svg"]
    result = {"kind": kind, "warnings": warn}
    names, groups, excluded, desc, res = [], [], [], [], {}
    with matplotlib.rc_context(_rc(ctx)):
        if kind == "column":
            src = [g for g in spec.get("groups", []) if g.get("include", True)]
            names = [_label(g.get("name")) or f"组 {i + 1}" for i, g in enumerate(src)]
            ctx.spread(len(src))
            colors = [ctx.color(i, g.get("color")) for i, g in enumerate(src)]
            raw = [_arr(g.get("values")) for g in src]
            tf = dict(spec.get("transform") or {})
            tf["control"] = int(sp.get("control") or 0)
            vals = transform_values(raw, tf, warn)
            vals, excluded = drop_outliers(vals, spec.get("outliers", "none"), warn)
            groups = vals
            desc = [describe(v) for v in groups]
            if spec.get("chart") != "hist":
                res = column_stats(groups, names, sp, bool(spec.get("paired")) or spec.get("chart") == "paired")
            fig = Figure(figsize=_figsize(spec, kind, len(groups)))
            FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)
            _setup_axes(ax, ctx)
            if spec.get("chart") == "hist":
                draw_hist(fig, ax, ctx, spec, groups, names, colors)
            else:
                info = draw_column(fig, ax, ctx, spec, groups, names, colors, excluded, res)
                if info and info.get("note"):
                    warn.append(info["note"])
            result["groups"] = [{"name": n, "n": len(v), "excluded": [float(x) for x in o], "color": c}
                                for n, v, o, c in zip(names, groups, excluded, colors)]
        elif kind == "grouped":
            cats = [_label(c) for c in spec.get("categories", [])]
            sers = spec.get("series", [])
            snames = [_label(s.get("name")) or f"系列 {i + 1}" for i, s in enumerate(sers)]
            ctx.spread(len(sers))
            colors = [ctx.color(i, s.get("color")) for i, s in enumerate(sers)]
            cells = [[_arr((s.get("values") or [[]] * len(cats))[c] if c < len(s.get("values") or []) else [])
                      for s in sers] for c in range(len(cats))]
            tf = dict(spec.get("transform") or {})
            if tf.get("kind") not in (None, "none"):
                for c in range(len(cats)):
                    cells[c] = transform_values(cells[c], {**tf, "control": int(sp.get("control") or 0)}, warn)
            res = grouped_stats(cats, snames, cells, sp)
            fig = Figure(figsize=_figsize(spec, kind, len(cats) * max(1, len(sers)) / 1.6))
            FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)
            _setup_axes(ax, ctx)
            draw_grouped(fig, ax, ctx, spec, cats, snames, cells, colors, res)
            names = snames
            result["groups"] = [{"name": n, "color": c} for n, c in zip(snames, colors)]
            desc = []
            result["cells"] = [[{"cat": cats[c], "series": snames[s], **{k: _num(v, 6) for k, v in describe(cells[c][s]).items()}}
                                for s in range(len(sers))] for c in range(len(cats))]
        else:  # xy
            sers = spec.get("series", [])
            ctx.spread(len(sers))
            colors = [ctx.color(i, s.get("color")) for i, s in enumerate(sers)]
            for i, s in enumerate(sers):
                s["chart"] = spec.get("chart")
                s["name"] = _label(s.get("name")) or f"系列 {i + 1}"
            xlog = axes.get("x_scale") == "log10" or spec.get("chart") == "dose"
            res = xy_stats(sers, sp, xlog) if sp.get("test") != "none" else {}
            fig = Figure(figsize=_figsize(spec, kind, len(sers)))
            FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)
            _setup_axes(ax, ctx)
            draw_xy(fig, ax, ctx, spec, sers, colors, res)
            names = [s.get("name") for s in sers]
            result["groups"] = [{"name": n, "color": c} for n, c in zip(names, colors)]
        if axes.get("x_title"):
            ax.set_xlabel(axis_label(axes["x_title"]), labelpad=10)
        if axes.get("y_title"):
            ax.set_ylabel(axis_label(axes["y_title"]), labelpad=12)
        if ctx.title:
            ax.set_title(axis_label(ctx.title), pad=18 if (axes.get("legend") != "top") else 52)
        ax.xaxis.label.set_gid("x_title")
        ax.yaxis.label.set_gid("y_title")
        ax.title.set_gid("title")
        _finalize_log(ax)
        files = render_outputs(fig, outputs, ctx.main_font, max(150, min(1200, int((spec.get("style") or {}).get("dpi") or 600))))
        if "xlsx" in outputs:
            files["xlsx"] = _report_xlsx(spec, names, groups, excluded, desc, res, kind)
    result["stats"] = res
    result["summary"] = [{"name": n, **{k: _num(v, 6) for k, v in d.items()}} for n, d in zip(names, desc)] if desc else []
    result["font"] = ctx.main_font
    return {"result": result, "files": files}
