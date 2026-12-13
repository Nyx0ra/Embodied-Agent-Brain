"""Render the archived policies, without reranking on user-selected test settings."""
import argparse
import json
from pathlib import Path


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>619 · 同预算选点对照</title>
<style>
body{max-width:1030px;margin:auto;padding:3vw;color:#1c3343;background:#fafaf8;font:16px/1.6 system-ui}
h1,h2{line-height:1.3}h2{margin-top:25px}p,small{color:#455e6c}
label{display:inline-block;margin:4px 14px 4px 0}select{padding:5px;font:inherit;background:white;border:1px solid #a5b4bd;border-radius:4px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:8px;border-bottom:1px solid #d9e1e4;text-align:right;white-space:nowrap}
td:first-child,th:first-child{text-align:left}th{font-size:14px;color:#435965}
tr:last-child{background:#def0ec;font-weight:600}div{overflow:auto}strong{color:#007269}
.bar{height:9px;min-width:110px;background:#e6ebec;border-radius:4px}.bar b{display:block;height:100%;background:#007269;border-radius:4px}
</style>
<small>619 &nbsp; / &nbsp; 主动观察 &nbsp; / &nbsp; 2026.12.13</small>
<h1>相同取景次数和里程上限，哪种选择更有用？</h1>
<label>回放 <select id="kit"></select></label><label>取景次数 <select id="shots"></select></label>
<label>目标 <select id="target"></select></label>
<br><label>假设横宽 <select id="mm"></select> mm</label><label>至少 <select id="px"></select> px</label>
<label>相机高度及俯角 <select id="setting"></select></label>
<p id="budget"></p>
<div id="comparison"></div>
<p id="note"></p>
<small>每个预算单独选方案。改动横宽、像素或相机只切换留出评测，不重新挑选。达标格数为两次来源切分之和。只评估历史几何采样，不能推断找到碗的概率。</small>
<h2>两次切分各自选了什么？</h2>
<p>选择集为前半或后半来源帧。方向按取景顺序显示，原代表陈给出的方向，固代表起始方向。五步第一个位置是起点，原和固相同。</p>
<div id="plans"></div>
<h2>实拍深度复核 · 单独的纸堆实验</h2>
<p id="depth"></p>
<section id="review" hidden>
<h2>第 374、409 帧 · 旧图与实拍深度</h2>
<label>候选帧 <select id="frame"></select></label>
<label>标出 <select id="overlay"></select></label>
<label>邻近半径 <select id="radius"></select></label>
<p>青色为深度一致，红色为更近回波，紫色为更远回波，灰色为缺测。悬停查看点编号和旧图最近点标签。画面为本地原图局部，所有预测仅用于复查。</p>
<div id="plot"></div><p id="counts"></p>
<div id="depthTable"></div>
<small>主设定为 0.50 m 和 120 mm。改变半径只影响邻帧投票和排序。实拍复核与上面的路线回放分别计分。</small>
</section>
<script>
const d=DATA, depth=DEPTH, review=REVIEW;
const el=id=>document.getElementById(id), val=id=>el(id).value;
function fill(id,opts,initial){
 const node=el(id);node.length=0;
 for(const [key,label] of opts) node.add(new Option(label,key));
 node.value=initial;node.onchange=paint;
}
function table(id,heads,rows){
 const row=(r,t)=>'<tr>'+r.map(x=>'<'+t+'>'+x+'</'+t+'>').join('')+'</tr>';
 el(id).innerHTML='<table>'+row(heads,'th')+rows.map(r=>row(r,'td')).join('')+'</table>';
}
const policies=[['local/archive','陈原路线与朝向'],['local/fixed','原路线固定朝向'],
 ['local/target','原路线按效用选朝向'],['cap/area','按可见格数选点和朝向'],
 ['cap/fixed','按效用选点，固定朝向'],['cap/target','按效用选点和朝向']];
if(review)policies.push(['cap/guarded','新增 · 保留固定朝向已有采样']);
function paint(){
 const kit=val('kit'),n=+val('shots'),m=+val('mm'),p=+val('px'),j=+val('setting');
 const pack=d.results[kit],folds=pack.tasks[val('target')],den=folds.reduce((s,f)=>s+f.withheld.length,0);
 const cost=pack.routes.local[n-1].distance_m, short=kit==='view3';
 el('budget').textContent='里程上限 '+cost.toFixed(2)+' m，取景 '+n+' 次。'+(short?'三点包原路线在该预算下是唯一可选路线。'+(n===3?'末站越出旧范围。':''):'含起点，三条路线里程相同。');
 const details=[];
 const rows=policies.map(([key,title])=>{
   const grades=folds.map(f=>f.evaluations[j].grades[n][key]);
   const hit=grades.map(g=>g.counts[m][p]),total=hit[0]+hit[1];
   for(const [i,f] of folds.entries()){
    const plan=f.plans[n][key];
    details.push([title,i?'后半':'前半',plan.route,plan.directions.map(x=>x==='archive'?'原':'固').join(' · '),
     plan.distance_m.toFixed(2),plan.turn_deg.toFixed(1)+'°',hit[i]+'/'+f.withheld.length]);
   }
   return [title,...hit,total+'/'+den,'<div class="bar"><b style="width:'+total*100/den+'%"></b></div>',grades[0].area+grades[1].area];
 });
 table('comparison',['策略','前组选','后组选','达标合计','占留出格','可见合计'],rows);
 table('plans',['策略','选择集','路线','朝向','里程 m','总转角','达标格'],details);
 const sums=rows.map(x=>x[1]+x[2]);
 const last=sums[sums.length-1];
 el('note').textContent='最后一行相对陈的方案变化 '+(last-sums[0])+' 格，相对同样能选点的固定朝向方案变化 '+(last-sums[4])+' 格。';
}
function refresh(){
 const n=val('kit')==='view3'?3:6;
 fill('shots',Array.from({length:n},(_,i)=>[i+1,i+1]),review?Math.min(n,3):n);paint();
}
fill('kit',[['view3','三点'],['view5','五步']],'view5');
el('kit').onchange=refresh;
fill('target',[[374,'棕桌 374'],[373,'浅桌 373 对照']],374);
fill('mm',d.widths_mm.map((x,i)=>[i,x]),1);
fill('px',d.thresholds_px.map((x,i)=>[i,x]),1);
fill('setting',d.results.view3.tasks[374][0].evaluations.map((x,i)=>[i,x.height+' m / '+x.pitch+'°']),0);
refresh();
el('depth').textContent=[1,2].map(n=>{
 const s=depth.scores[n][55];
 return n+' 次取景，效用评分选中帧 '+depth.choices[n].target.join(' 和 ')+'，一致点 '+s.matches.target+' / 48，可见量策略 '+s.matches.area+' / 48，事后最佳 '+s.best_observed+' / 48。';
}).join(' ')+'仅匹配取景次数，使用 55 mm 容差，与路线对照分开统计。';
if(review){
 el('review').hidden=false;
 fill('frame',[[374,'374'],[409,'409'],[381,'381'],[353,'353'],[388,'388']],374);
 fill('overlay',[['all','所有来源点'],['miss','旧图判遮挡但深度一致'],['select','邻帧支持点']], 'miss');
 fill('radius',[['0.25','0.25 m'],['0.5','0.50 m'],['0.75','0.75 m']], '0.5');
 function draw(){
  const i=val('frame'), group=review.review[val('radius')], v=group.votes[i];
  const all=review.frames[i].points;
  const rows=all.filter(x=>val('overlay')==='all'||(val('overlay')==='miss'?(!x.old&&x.measured==='matched'):v.selected.includes(x.id)));
  const color={matched:'#06b7ae',nearer:'#e82e24',farther:'#7e29ed',unknown:'#778899'};
  const x=Math.max(0,Math.min(800,Math.min(...all.map(a=>a.uv[0]))-110));
  const marks=rows.map(r=>'<circle cx="'+r.uv[0]+'" cy="'+r.uv[1]+'" r="3.4" fill="'+color[r.measured]+'" stroke="white" stroke-width="0.7"><title>点 '+r.id+' · 旧图最近点标签 '+r.closest_label+' · '+r.measured+'</title></circle>').join('');
  const file='../../data/handover/d3_619_v1/rgbd_conceptgraphs/results/frame'+String(i).padStart(6,'0')+'.jpg';
  el('plot').innerHTML='<svg viewBox="'+x+' 0 480 270" width="100%"><image width="1280" height="960" href="'+file+'"/>'+marks+'</svg>';
  el('counts').textContent='标出 '+rows.length+' 点，其中 '+rows.filter(x=>x.measured==='matched').length+' 点与实拍深度一致。该帧加权得分 '+v.weights.reduce((a,b)=>a+b,0).toFixed(2)+'。';
  const data=[['旧版',review.original],['等权计数',group.scores],['位置与像素加权',group.weighted['0.12']]];
  table('depthTable',['策略','单帧','一致点','双帧','去重一致点'],data.map(([name,s])=>[name,s[1].frames[0],s[1].measured[55],s[2].frames.join(' + '),s[2].measured[55]]));
 }
 for(const key of ['frame','overlay','radius'])el(key).onchange=draw;
 draw();
}
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--guarded", action="store_true")
    args = parser.parse_args()

    def data(name):
        source = (args.folder/f"{name}.json").read_bytes()
        return json.dumps(json.loads(source), allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")

    name = "guarded_utility" if args.guarded else "recognition_utility"
    review = data("occlusion_weighted") if args.guarded else "null"
    page = PAGE.replace("DATA", data(name)).replace("DEPTH", data("recognition_depth")).replace("REVIEW", review)
    with (args.folder/f"{name}.html").open("x", encoding="utf8") as out:
        out.write(page)


if __name__ == "__main__":
    main()
