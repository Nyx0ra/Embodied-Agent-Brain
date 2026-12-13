"""Build a local, dependency-free comparison from the three completed replays."""
import argparse
import json
from pathlib import Path


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>619 · 目标可识别性对照</title>
<style>
body{margin:auto;max-width:960px;background:#faf9f6;color:#192f3d;padding:3vw;font:16px/1.6 system-ui}
h1,h2{line-height:1.3}h2{border-top:1px solid #b6c7cc;padding-top:22px;margin-top:36px}
p{color:#456071}strong{color:#00665b}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:7px;border-bottom:1px solid #dce2e6;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{font-size:14px;color:#536779}
select{font:inherit;background:white;border:1px solid #8ba3af;padding:4px 6px;margin:4px;border-radius:4px}
div{overflow:auto}summary{cursor:pointer}small{color:#526778}label{display:inline-block;margin-right:10px}
</style>
<small>619 &nbsp; / &nbsp; 离线开发集 &nbsp; / &nbsp; 2026.12.13</small>
<h1>看见桌面之后，目标看得清吗？</h1>
<p>同一张桌子，可见点更多的方向未必能给小物留下足够像素。下面可切换假设尺寸和像素要求，再对照实拍。各组单位、场景和证据独立。</p>
<h2>棕桌 374 · 尺寸假设会改变比较结果</h2>
<label>假设横宽 <select id="width"></select></label><label>模型输入最少像素 <select id="px"></select></label>
<p>每格为至少一次符合条件的点数，分母 851。原朝向和固定朝向共用站位。额外要求横向线段完整入画，按 640 像素宽折算。三点末站超出旧范围，五步含起点。仅作投影敏感性分析。</p>
<div id="routes"></div>
<h2>真碗 · 哪些遮挡让模型失去唯一定位？</h2>
<p>每格显示三张底图中通过的张数。筛选要求原图和镜像均定位到同一参照框，交并比至少 0.5。横向尺寸以模型输入计，原始为 167–193 像素。遮挡比例指参照矩形的面积。</p>
<div id="matrix"></div>
<details><summary>展开查看各底图的模型判定</summary><div id="details"></div></details>
<h2>纸堆 203 · 两次取景补回了哪些点？</h2>
<label>先看帧 <select id="first"></select></label><label>再看帧 <select id="second"></select></label>
<label>深度容差 <select id="tol"></select> mm</label>
<p id="gain"></p><div id="paper"></div>
<p>距离为相机到 48 个来源点的距离中位数。跨度为画内点的投影宽度。前景可能来自自遮挡、其他物体或配准偏差，缺测与更远回波均不算匹配。</p>
<h2>实拍小物 · 原始检测通道</h2>
<div id="objects"></div><p>仅统计目视参照框。两次输出都要置信度至少 0.45 且交并比至少 0.5。有效深度取框中心半宽半高区域，可能混有背景。不能由此确认身份或量出碗的识别距离。</p>
<script>
const data=DATA;
const el=id=>document.getElementById(id);
function table(id,head,rows){
 const row=(r,tag)=>'<tr>'+r.map(x=>'<'+tag+'>'+x+'</'+tag+'>').join('')+'</tr>';
 el(id).innerHTML='<table>'+row(head,'th')+rows.map(r=>row(r,'td')).join('')+'</table>';
}
function select(id,options,start){
 const node=el(id);
 options.forEach(x=>node.add(new Option(x,x)));
 node.value=start;
 node.onchange=render;
}
function render(){
 const key=el('width').value+'mm_'+el('px').value+'px';
 table('routes',['回放','原朝向可见','固定可见','原朝向达标','固定达标','原减固定'],data.routes.map(([n,a,b])=>{
 const d=a[key]-b[key];
 return [n,a.visible,b.visible,a[key],b[key],'<strong>'+(d>0?'+':'')+d+'</strong>'];
 }));
 const tol=el('tol').value;
 const pair=['first','second'].map(k=>el(k).value);
 const [a,b]=pair.map(i=>new Set(data.paper[i].tolerances[tol].ids));
 const union=new Set([...a,...b]).size;
 el('gain').textContent='第二帧新增 '+(union-a.size)+' 点，重复 '+(a.size+b.size-union)+' 点。合计 '+union+' / 48，比两帧中较好的一帧多 '+(union-Math.max(a.size,b.size))+' 点。';
 table('paper',['帧','距离 m','跨度 px','画内','一致','前景','更远','缺测'],pair.map(i=>{
 const p=data.paper[i], c=p.tolerances[tol].counts;
 return [i,p.range_m.toFixed(2),p.span_px?Math.round(p.span_px[0]):'—',p.in_frame,c.matched,c.nearer,c.farther,c.unknown];
 }));
}
const frames=Object.keys(data.paper);
select('width',[80,120,160],120);select('px',[24,48,72],48);
select('first',frames,374);select('second',frames,87);select('tol',[30,55,100],55);
render();
const header=['遮挡位置','原始','96','72','48','24'];
table('matrix',header,data.matrix.map(([name,...values])=>[name,...values.map(n=>'<span style="padding:4px 10px;background:rgba(0,150,120,'+n*.10+')">'+n+'/3</span>')]));
table('details',['底图','宽度','位置','状态','原因','通过'],data.details);
table('objects',['帧','目标','输入宽 × 高','中心区有效深度','双向命中'],data.objects);
</script></html>"""


def render(folder):
    def read(file):
        return json.loads((folder/file).read_bytes())
    views = read("views.json")
    cases = [c for c in read("cpu/pixels.json")["cases"] if c["natural"] is None]
    objects = read("objects/objects.json")["frames"]
    rows = []
    for kit, routes in views["routes"].items():
        for route, methods in routes.items():
            values = [{key: v["union"] for key, v in methods[m]["targets"]["374"].items()}
                      for m in ("archive", "fixed")]
            rows.append([kit+" / "+route, *values])
    names = {"clear": "无遮挡", "control": "框外对照", "left": "左", "right": "右",
             "top": "上", "bottom": "下"}
    def label(case):
        return names[case["side"]] + {0: "", 1/3: " ⅓", .5: " ½"}[case["fraction"]]
    matrix = []
    details = []
    for name in dict.fromkeys(map(label, cases)):
        counts = []
        for size in ("native", 96, 72, 48, 24):
            group = [c for c in cases if label(c) == name and c["width_bin"] == size]
            if sorted(c["frame"] for c in group) != [2, 13, 14]:
                raise ValueError("incomplete comparison")
            counts.append(sum(c["unique_at_roi"] for c in group))
            for c in group:
                details.append([c["frame"], size, name, c["result"]["status"], c["result"]["reason"],
                                "是" if c["unique_at_roi"] else "否"])
        matrix.append([name, *counts])
    small = [[i, label_name, "%.1f × %.1f" % tuple(row["input_size"]), f"{row['valid_fraction']:.1%}",
              "是" if row["both"] else "否"]
             for i, f in objects.items() for label_name, row in f["references"].items()]
    data = dict(routes=rows, matrix=matrix, details=details, paper=views["d3"]["paper"], objects=small)
    return PAGE.replace("DATA", json.dumps(data, allow_nan=False).replace("<", r"\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    with (args.folder/"index.html").open("x", encoding="utf8") as output:
        output.write(render(args.folder))
