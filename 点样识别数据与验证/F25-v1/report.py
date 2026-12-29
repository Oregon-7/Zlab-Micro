"""Produce a self-contained review report with selectable overlays from the frozen dataset."""

import base64
import csv
import json
import zipfile
from pathlib import Path

p = Path("results")


def load(name):
    return json.loads((p / name).read_text(encoding="utf8"))


m = load("model.json")
cpu = load("cpu_check.json")
details = load("test_predictions.json")
items = []
with zipfile.ZipFile("dataset.zip") as z:
    manifest = {a["name"]: a for a in json.loads(z.read("index.json"))}
    for d in sorted(details, key=lambda a: (-a["abs_error"], a["name"])) + [{"name": n} for n in m["excluded"]]:
        name = d["name"]
        a = manifest[name]
        items.append(
            {**d, "im": base64.b64encode(z.read(name + ".png")).decode(), "marked": a["marks"], "w": a["width"]}
        )
with (p / "测试逐格计数.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["照片", "行-列", "人工计数", "模型计数", "预测减人工", "匹配数", "误检", "漏检", "绝对误差"])
    for row in details:
        w.writerow(
            [
                *row["name"].split("_"),
                row["gt"],
                row["pred"],
                row["pred"] - row["gt"],
                row["tp"],
                row["pred"] - row["tp"],
                row["gt"] - row["tp"],
                row["abs_error"],
            ]
        )
html = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Zlab · F25 菌落检测评估</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f5;color:#172e29;font:15px/1.6 'Segoe UI','Microsoft YaHei',sans-serif}main{max-width:1140px;margin:auto;padding:24px}
h1,h2,p{margin:0 0 10px}h1{font-size:29px}h2{font-size:18px}small,.dim{font-size:13px;color:#58716b}header{display:flex;justify-content:space-between;align-items:center;font-weight:700;color:#146451;letter-spacing:1px;padding:8px 0 18px}
section,.stat{border:1px solid #dce5e2;background:white;border-radius:13px;padding:18px}section{margin-top:16px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}.stat b{display:block;font-size:26px;color:#176650}
.grid{display:grid;grid-template-columns:minmax(250px,1fr) minmax(300px,1.12fr);gap:20px}
#stage{background:#172429;border-radius:9px;overflow:hidden;display:flex;align-items:center;justify-content:center}
svg{width:100%;aspect-ratio:1;display:block}button,select{font:inherit;border:1px solid #cedbd7;border-radius:7px;background:white;color:#164c42;padding:5px 12px;cursor:pointer}button:hover,button.active{background:#e1f5ed;border-color:#318266}button:disabled{opacity:.45}
.controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:10px}
#list{position:relative;max-height:384px;overflow:auto;border:1px solid #dde8e4;border-radius:8px}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:7px 9px;text-align:right;border-bottom:1px solid #ebefee}th{background:#f3f7f5;position:sticky;top:0}th:first-child,td:first-child{text-align:left}
tbody tr{cursor:pointer}tbody tr:hover,tbody tr.active{background:#dff5ea}tr.active td:first-child{border-left:3px solid #16745b;font-weight:bold}.warn{color:#ae5113;font-weight:600}
#detail{margin:10px 0;font-size:14px}#hint{padding:10px 0}label{white-space:nowrap;cursor:pointer}input{accent-color:#196751}i{display:inline-block;border:2px solid #11816b;border-radius:50%;width:12px;height:12px;margin-right:4px}i.p{border:2px dashed #d47b0a}
@media(max-width:760px){main{padding:13px}.stats{grid-template-columns:1fr 1fr;gap:8px}.grid{grid-template-columns:1fr}.stat,section{padding:12px}h1{font-size:24px}#list{max-height:260px}}
</style>
<main><header><span>Zlab &nbsp; / &nbsp; 图像分析</span><small>F25 · 单点检测 v1</small></header>
<h1>菌落定位与计数验证</h1>
<p class="dim">5 张留出原图 · 38 个点位 · 295 个人工圈。以下只展示保留测试集的模型。所有图片和数据均在本地。</p>
<div id="stats" class="stats"></div>
<section class="grid">
<div><div class="controls"><b id="title"></b><label><input type="checkbox" id="gt" checked><i></i>人工圈</label><label><input type="checkbox" id="pred" checked><i class="p"></i>模型圈</label></div>
<div id="stage"></div><div id="detail"></div><div class="controls"><button id="back">上一个</button><button id="next">下一个</button><span class="dim" id="seq"></span></div></div>
<div><div class="controls"><select id="filter"><option value="all">全部测试点位</option><option value="wrong">计数有偏差</option><option value="mismatch">存在误检或漏检</option><option value="blank">空白点位</option><option value="exclude">排除的两格</option></select><select id="source"><option value="">全部测试图</option></select></div>
<div id="list"><table><thead><tr><th>点位</th><th>人工</th><th>模型</th><th>误检</th><th>漏检</th></tr></thead><tbody id="rows"></tbody></table></div>
<div id="hint" class="dim">按计数绝对误差从大到小排列。点击表格可切换图片。即使计数相同，也可能同时出现漏检和误检。</div></div>
</section><section><h2>验证范围与限制</h2><p id="quality"></p><p>按原图划分 83 格训练、28 格调参、38 格测试。圆心一对一匹配，容许距离为 2 像素和人工半径的 75% 中较大者。外接框另按 IoU ≥ 0.5 评估。模型用手画圆监督，圆的边缘不能当作像素级轮廓。</p>
<p>这 5 张测试图来自同一公开来源，尚未评估外部设备。仅针对已裁好的单点图，未测试整板阵列定位或连片判定。原示例照片参加了训练。全量重训版使用过测试图，不能沿用以上成绩。</p>
<p class="dim" id="speed"></p></section></main>
<script>
const data=__ITEMS__, metrics=__STATS__, cpu=__CPU__;
const $=id=>document.getElementById(id),m=metrics.test,pc=n=>(100*n).toFixed(1)+'%';
const cards=[['圆心匹配 F1',pc(m.f1)],['计数完全一致',m.exact+' / '+m.tiles],['相差不超过 1 个',m.within_one+' / '+m.tiles],['平均绝对误差',m.mae.toFixed(2)+' 个']];
$('stats').innerHTML=cards.map(([t,v])=>'<div class="stat">'+t+'<b>'+v+'</b></div>').join('');
$('quality').textContent='人工 '+m.gt+' 个，模型预测 '+m.pred+' 个，匹配 '+m.tp+' 个，误检 '+m.fp+' 个，漏检 '+m.fn+' 个。精确率 '+pc(m.precision)+'，召回率 '+pc(m.recall)+'，外接框 F1 为 '+pc(m.box_f1_at_50)+'。'+m.blanks+' 个空白点位中有 '+m.blanks_with_fp+' 个出现误检。';
$('speed').textContent='最佳轮次 '+metrics.epoch+'，阈值 '+metrics.threshold.toFixed(3)+'。本机 CPU 使用 4 线程和 4 个方向的预测，单格中位耗时 '+cpu.model.median_ms.toFixed(1)+' ms。';
let rows=[], index=0;
for(const id of [...new Set(data.map(d=>d.group).filter(Boolean))].sort())$('source').add(new Option(id,id));
function draw(){
 let d=rows[index];$('back').disabled=index<=0;$('next').disabled=index>=rows.length-1;
 $('seq').textContent=rows.length?(index+1)+' / '+rows.length:'';
 $('title').textContent=d?d.name.replace('_',' · '):'无匹配点位';
 $('stage').innerHTML='';$('detail').textContent='';if(!d)return;
 const rings=(a,gt)=>a.map(([x,y,r])=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="none" stroke="'+(gt?'#39ffcb':'#ffc05e')+'" stroke-width="1.8" vector-effect="non-scaling-stroke" '+(gt?'':'stroke-dasharray="4 2"')+'/>').join('');
 $('stage').innerHTML='<svg viewBox="0 0 '+d.w+' '+d.w+'"><image href="data:image/png;base64,'+d.im+'" width="'+d.w+'" height="'+d.w+'"/>'+($('gt').checked?rings(d.marked,true):'')+($('pred').checked?rings(d.circles||[],false):'')+'</svg>';
 $('detail').textContent=d.group?'人工 '+d.gt+' 个，模型 '+d.pred+' 个，圆心匹配 '+d.tp+' 个。':'原标注为空白，图中有明显前景。本轮已排除，原记录未改动。';
 [...$('rows').children].forEach((r,i)=>{r.classList.toggle('active',i===index);if(i===index){const box=$('list');if(r.offsetTop-box.scrollTop<32||r.offsetTop+r.offsetHeight-box.scrollTop>box.clientHeight)box.scrollTop=r.offsetTop-70}});
}
function select(){
 const f=$('filter').value;
 $('source').disabled=f==='exclude';
 rows=data.filter(d=>f==='exclude'?!d.group:d.group&&(!$('source').value||d.group===$('source').value)&&(f==='all'||f==='wrong'&&d.gt!==d.pred||f==='mismatch'&&(d.tp!==d.gt||d.tp!==d.pred)||f==='blank'&&!d.gt));
 index=0;$('rows').replaceChildren();
 rows.forEach((d,i)=>{const tr=document.createElement('tr');tr.innerHTML='<td>'+d.name+'</td>'+(d.group?'<td>'+d.gt+'</td><td class="'+(d.gt!==d.pred?'warn':'')+'">'+d.pred+'</td><td>'+(d.pred-d.tp)+'</td><td>'+(d.gt-d.tp)+'</td>':'<td colspan="4">未训练，待核对</td>');tr.onclick=()=>{index=i;draw()};$('rows').append(tr)});
 $('list').scrollTop=0;draw();
}
$('gt').onchange=$('pred').onchange=draw;
$('filter').onchange=$('source').onchange=select;
$('next').onclick=()=>{index++;draw()};$('back').onclick=()=>{index--;draw()};
select();
</script></html>"""
html = (
    html.replace("__ITEMS__", json.dumps(items))
    .replace("__STATS__", json.dumps(m))
    .replace("__CPU__", json.dumps(cpu))
)
(p / "验证结果.html").write_text(html, encoding="utf8")
