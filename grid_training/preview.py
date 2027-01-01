"""Build a self-contained alignment viewer for one training image and five stress cases.

python grid_training/preview.py --id H36 --out outputs/preview-dev
"""

import argparse
import base64
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops

if __package__:
    from . import benchmark as bench
else:
    import benchmark as bench

from tools.grid_boxes import square_tiles
from tools.grid_locator import locate
from training.spot_labeler.server import tiles

LABELS = {
    "original": ("原图", "按原图标注检查点位与裁切框。"),
    "blank": (
        "单格空白",
        "把第 3 行第 4 列置为空白。查看紫色虚线框，原有 24 个编号应完整保留。",
    ),
    "perspective": ("透视变形", "四角经过透视变换，参考中心同步投影。"),
    "uneven": ("间距不均", "沿两个方向拉伸和压缩局部间距，保留点位顺序。"),
    "missing_column": ("整列缺失", "遮住中间一列，观察空缺位置能否被补全。"),
    "glare": ("强反光", "叠加斜向高光，观察亮区附近的定位。"),
    "rim": ("培养皿边缘", "叠加圆弧高光与内侧阴影，观察边缘干扰。"),
}


def training_image(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("图片编号无效。")
    rows = json.loads((bench.DATA / "labels.json").read_text(encoding="utf-8-sig"))
    row = next((r for r in rows if r["split"] == "train" and r["id"] == name), None)
    if row is None or row["cols"] < 3:
        raise ValueError("请选择至少三列的训练图片，例如 H36 或 F08。")
    path = bench.DATA / "photos" / (name + ".png")
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError("原图与归档的校验值不同。")
    photo = bench.lab.read_photo(path)
    grid, _ = bench.lab.manual_grid(row, photo.size)
    return photo, grid


def encode(photo):
    """Embed lossless pixels once per case, even when showing both overlays."""
    r, g, b = photo.split()
    if (
        not ImageChops.difference(r, g).getbbox()
        and not ImageChops.difference(r, b).getbbox()
    ):
        photo = r
    buf = io.BytesIO()
    photo.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def predict(photo, target, *, old):
    result = (bench.legacy if old else locate)(photo.copy())
    metrics = bench.measure(lambda _: result, photo, target)
    del metrics["ms"]  # Cached result, not an inference timing.
    metrics["boxes"] = []
    if result is None or min(metrics["rows"], metrics["cols"]) < 2:
        return metrics
    xy = result["centers"]
    if old:
        # Reproduce the legacy cropper's rounded, normalized three-anchor grid.
        anchors = xy[[0, 0, -1], [0, -1, 0]] / photo.size
        layout = {"rows": len(xy), "cols": xy.shape[1], "anchors": anchors.tolist()}
        try:
            bench.lab.manual_grid(layout, photo.size)
        except ValueError:
            metrics["review"] = True
            return metrics
        entries = tiles(layout, photo.size)
        inferred = np.zeros(xy.shape[:2], dtype=bool)
    else:
        entries = square_tiles(xy, photo.size, result.get("grid_nodes"))
        inferred = result["inferred"]
    metrics["boxes"] = [
        [*entry["box"], *center.tolist(), bool(missing)]
        for entry, center, missing in zip(
            entries, xy.reshape(-1, 2), inferred.ravel(), strict=True
        )
    ]
    return metrics


def examples(name, photo, grid):
    yield "original", photo, grid
    if name == "H36":
        # Match the single-site regression. The model only sees the modified pixels.
        pixels = np.array(photo)
        h, w = pixels.shape[:2]
        site = pixels[round(h / 3) : round(h / 2), round(3 * w / 4) :]
        site[:] = np.median(site, axis=(0, 1)).astype(np.uint8)
        yield "blank", Image.fromarray(pixels), grid
    for variant in bench.variants(name, photo, grid):
        if variant[0] != "original":
            yield variant


def generate(name, out):
    photo, grid = training_image(name)
    cases = []
    for key, image, target in examples(name, photo, grid):
        title, note = LABELS[key]
        cases.append(
            {
                "title": title,
                "note": note,
                "image": encode(image),
                "refs": target.reshape(-1, 2).tolist(),
                "old": predict(image, target, old=True),
                "new": predict(image, target, old=False),
            }
        )
    data = {
        "id": name,
        "size": photo.size,
        "shape": grid.shape[:2],
        "limit": bench.LIMIT,
        "cases": cases,
    }
    payload = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    out.mkdir(parents=True, exist_ok=True)
    page = out / "index.html"
    page.write_text(
        PAGE.replace("__DATA__", payload.replace("<", "\\u003c")),
        encoding="utf-8",
        newline="\n",
    )
    print(page)


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>ZLab Micro · 阵列定位对照</title>
<style>
*{box-sizing:border-box}
:root{font:14px/1.5 system-ui,"Microsoft YaHei",sans-serif;color:#192f3b;background:#f3f6f7;font-variant-numeric:tabular-nums;--line:#d9e3e7;--muted:#536b76}
body{max-width:1320px;margin:auto;padding:16px clamp(12px,3vw,42px)}
header,nav,.bar,.head,.stats,.actions,.keys,label,.brand{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.bar,.head{justify-content:space-between}
.brand{gap:9px;color:#006d69;font-weight:700;letter-spacing:.04em}
.logo{display:grid;grid-template-columns:repeat(3,6px);gap:3px}
.logo i{background:#00897e;border-radius:50%;aspect-ratio:1}.logo i:nth-child(3n){opacity:.46}.logo i:nth-child(3n+2){opacity:.72}
h1{font-size:21px;letter-spacing:.015em;color:#192f3b;margin:0 0 0 6px}
#source,.bar,footer,.keys{color:var(--muted);font-size:13px}
nav{margin:15px 0 8px;gap:5px}
button{font:inherit;cursor:pointer;border:1px solid var(--line);background:white;border-radius:7px;padding:6px 14px;color:#27434f}
button:hover{background:#e5f3f1}button[aria-pressed=true]{background:#006d69;color:white;border-color:#006d69}
button:focus-visible,input:focus-visible{outline:3px solid #2793bd;outline-offset:2px}
.bar{gap:7px;margin:8px 0}.actions{gap:6px}.actions button{padding:4px 9px;min-width:29px}
.actions button#reset{min-width:62px}label{gap:4px;cursor:pointer}input{accent-color:#006d69;margin:0}
main{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
article,#overlay{padding:12px;border:1px solid var(--line);background:white;border-radius:11px}
.head{gap:4px}strong{font-size:15px}small{font-size:12px}
.state{color:#006958;background:#e1f6ed;border-radius:5px;padding:2px 7px}
.warn{background:#fff0d9;color:#914810}
.stats{justify-content:space-between;gap:5px;color:var(--muted);font-size:13px;margin:8px 0}
.stats b{color:#192f3b}
.stage{background:#14212b;border-radius:6px;height:clamp(320px,calc(100svh - 314px),820px);display:grid;place-items:center;overflow:hidden}
svg{display:block;width:100%;height:100%;touch-action:pan-y}
svg.zoom{cursor:grab;touch-action:none}svg.zoom:active{cursor:grabbing}
svg rect,svg path,svg circle{vector-effect:non-scaling-stroke;stroke-width:1.6;fill:none}
svg path{stroke-width:2}svg .box{stroke-width:1.4}svg .infer{stroke-dasharray:6 3;stroke-width:2.2}
svg circle{stroke:#ffe766;stroke-width:2;paint-order:stroke}
svg .back{stroke:#071723;stroke-width:4;opacity:.75}
.old{stroke:#ff9773}.new{stroke:#3fefd1}.inferred{stroke:#d7a3ff}
#overlay{display:none;grid-column:1/-1}.over #overlay{display:block}
.over article .stage{display:none}.over .stats{margin-bottom:0}.over #overlay .stage{height:clamp(320px,calc(100svh - 346px),820px)}
.over .old .box{stroke-dasharray:5 4}
.keys{gap:8px 16px;justify-content:center;margin:12px 0}.keys span{display:inline-flex;align-items:center;gap:5px}
.keys i{display:inline-block;width:15px;border-top:3px solid #d5633e}
.keys .net{border-color:#00998b}.keys .ghost{border-top:3px dashed #9357bd}.keys .ref{width:10px;height:10px;border:2px solid #ac7b00;border-radius:50%}
footer{font-size:12px;border-top:1px solid var(--line);padding-top:8px}
@media(max-width:760px){body{padding:10px}nav{display:grid;grid-template-columns:repeat(3,1fr);margin-top:10px}
nav button{padding:6px 3px}main{gap:6px}article,#overlay{padding:7px}.stats{font-size:12px;display:grid}
.stage{height:clamp(220px,55vw,395px)}.over #overlay .stage{height:clamp(300px,97vw,530px)}h1{font-size:18px}.actions{flex:1}
.bar{align-items:start;flex-direction:column}.keys{justify-content:start;gap:5px 10px}.head{align-items:start;flex-direction:column}strong{font-size:14px}}
</style>
<header><div class="brand"><span class="logo" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></span>
ZLab Micro<h1>阵列定位对照</h1></div><span id="source"></span></header>
<nav aria-label="对照场景"></nav>
<div class="bar"><span id="note"></span><div class="actions">
<label><input id="reference" type="checkbox" checked>参考中心</label>
<label><input id="boxes" type="checkbox" checked>预测框</label>
<button id="mode" aria-pressed="false">叠图</button>
<button id="minus" aria-label="缩小">−</button><button id="reset" title="恢复全图">100%</button><button id="plus" aria-label="放大">＋</button>
</div></div>
<main aria-live="polite">
<article id="old"></article><article id="new"></article><section id="overlay" aria-label="叠图"></section>
</main>
<div class="keys"><span><i class="ref"></i>参考中心</span><span><i></i>旧版</span><span><i class="net"></i>GridNet</span>
<span><i class="ghost"></i>推断点位</span><span>＋ 预测中心</span><span>放大后拖动可同步查看细节</span></div>
<footer id="foot"></footer>
<script>
"use strict";
const data=__DATA__;
const $=s=>document.querySelector(s), [W,H]=data.size, [rows,cols]=data.shape;
const R=Math.min(W,H)/90;
let scene=data.cases[0], overlay=false, zoom=1, x=0, y=0, drag=null;
$("#source").textContent='训练图 '+data.id+'　·　'+W+' × '+H+' px　·　参考 '+rows+' 行 × '+cols+' 列';
$("#foot").textContent='本页展示一张训练图及其模拟变体，仅供目视核对。行列数一致且平均中心偏差小于局部间距的 '+(data.limit*100)+'% 时，判为布局匹配。对齐数按同一阈值逐点统计。行列不符时无法逐点对应。';
function layer(method){
  const shapes=scene[method].boxes.map(([l,t,r,b,cx,cy,inf])=>
   `<g class="${inf?'inferred':''}"><rect class="box ${inf?'infer':''}" x="${l}" y="${t}" width="${r-l}" height="${b-t}"/>
   <path d="M${cx-R} ${cy}h${R*2}M${cx} ${cy-R}v${R*2}"/></g>`).join('');
  return `<g class="${method}">${shapes}</g>`;
}
function stage(methods){
  const ref=scene.refs.map(([cx,cy])=>`<circle class="back" cx="${cx}" cy="${cy}" r="${R*1.6}"/><circle cx="${cx}" cy="${cy}" r="${R*1.6}"/>`).join('');
  return `<div class="stage"><svg role="img" aria-label="${scene.title}定位图" viewBox="0 0 ${W} ${H}">
   <image width="${W}" height="${H}" href="${scene.image}"/>
   <g class="boxes">${methods.map(layer).join('')}</g><g class="refs">${ref}</g></svg></div>`;
}
function panel(method,title){
  const p=scene[method], shape=p.rows ? p.rows+' × '+p.cols : '—';
  const state=!p.rows?'未定位':!p.same_shape?'行列不符':p.matched?'布局匹配':'中心偏移';
  const avg=p.same_shape?(100*p.mean_error).toFixed(1)+'%':'—';
  const hits=p.same_shape?p.hits+' / '+scene.refs.length:'—';
  const inferred=p.boxes.filter(b=>b[6]).length;
  $('#'+method).innerHTML=`<div class="head"><strong>${title}　${shape}</strong>
   <small class="state ${!p.matched||p.review?'warn':''}">${state}${p.review&&p.rows?' · 待复核':''}</small></div>
   <div class="stats"><span>平均偏差 <b>${avg}</b></span><span>对齐 <b>${hits}</b></span>
   <span>${!p.boxes.length?'无可用方框':method==='new'?'推断 '+inferred+' 格':'三点等距裁切'}</span></div>`+
   (overlay?'':stage([method]));
}
function view(){
  x=Math.min(Math.max(x,0),W-W/zoom);y=Math.min(Math.max(y,0),H-H/zoom);
  $("#reset").textContent=Math.round(zoom*100)+'%';
  document.querySelectorAll('svg').forEach(s=>{
    s.setAttribute('viewBox',[x,y,W/zoom,H/zoom].join(' '));
    s.classList.toggle('zoom',zoom>1);
    s.querySelector('.refs').style.display=$('#reference').checked?'':'none';
    s.querySelector('.boxes').style.display=$('#boxes').checked?'':'none';
  });
}
function scale(factor){
  const before=zoom;
  zoom=Math.max(1,Math.min(5,zoom*factor));
  x+=W*(1/before-1/zoom)/2;y+=H*(1/before-1/zoom)/2;view();
}
function render(){
  drag=null;
  document.querySelectorAll('nav button').forEach((b,i)=>b.setAttribute('aria-pressed',scene===data.cases[i]));
  $('#note').textContent=scene.note;
  $('main').classList.toggle('over',overlay);
  $('#mode').setAttribute('aria-pressed',overlay);
  panel('old','旧版');panel('new','GridNet');
  $('#overlay').innerHTML=overlay?stage(['new','old']):'';
  document.querySelectorAll('svg').forEach(s=>{
    s.onpointerdown=e=>{
      if(zoom<=1)return;
      s.setPointerCapture(e.pointerId);
      drag={px:e.clientX,py:e.clientY,x,y,k:s.getScreenCTM().a};
    };
    s.onpointermove=e=>{
      if(!drag||!s.hasPointerCapture(e.pointerId))return;
      x=drag.x+(drag.px-e.clientX)/drag.k;y=drag.y+(drag.py-e.clientY)/drag.k;view();
    };
    s.onlostpointercapture=()=>{drag=null};
  });
  view();
}
for(const item of data.cases){
  const b=document.createElement('button');b.textContent=item.title;
  b.onclick=()=>{scene=item;render()};$('nav').append(b);
}
$('#mode').onclick=()=>{overlay=!overlay;render()};
$('#plus').onclick=()=>scale(1.5);$('#minus').onclick=()=>scale(1/1.5);$('#reset').onclick=()=>scale(0);
$('#reference').onchange=view;$('#boxes').onchange=view;
render();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", default="H36", help="训练图编号，如 H36 或 F08")
    parser.add_argument(
        "--out", type=Path, default=bench.ROOT / "outputs" / "preview-dev"
    )
    args = parser.parse_args()
    try:
        generate(args.id, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
