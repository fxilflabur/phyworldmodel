"""Rebuild the offline results page from the locked per-case analysis."""
import argparse,json,csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/"results/abc_a4"
HTML=ROOT/"docs/ABC-A4-review.html"
TEMPLATE=r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>反馈、停止与物理规划 · Physon</title>
<style>
:root{color-scheme:light;--paper:#f4f4ef;--ink:#162e32;--dim:#496267;--rule:#cdd8d3;--teal:#096c64;--rust:#aa4025;--tile:white;--bay:#dceae5;--indigo:#4a60a3}
*{box-sizing:border-box}body{margin:0;font:15px/1.65 "Segoe UI","Microsoft YaHei",system-ui,sans-serif;background:var(--paper);color:var(--ink);font-variant-numeric:tabular-nums}main{max-width:1110px;margin:auto;padding:30px 36px 48px}header{border-bottom:1px solid var(--rule);display:flex;gap:12px;flex-wrap:wrap;justify-content:space-between;padding:0 0 16px}small,.meta,.desc{color:var(--dim);font-size:13px}.meta{letter-spacing:.08em;font-weight:600}h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,4vw,42px);line-height:1.3;letter-spacing:-.03em;margin:22px 0 10px}h2{font-size:20px;line-height:1.5;margin-bottom:9px}h3{font-size:15px}p{max-width:78ch;line-height:1.8}section{margin-top:21px;padding:24px;background:var(--tile);border:1px solid var(--rule);border-radius:14px}.row,.options{display:flex;flex-wrap:wrap;gap:8px;align-items:center}.row{justify-content:space-between;gap:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(195px,100%),1fr));gap:14px;margin-top:19px}.grid>div{min-width:0}.big{font-size:clamp(23px,3.5vw,32px);font-weight:650;letter-spacing:-.025em;line-height:1.4}.muted{color:var(--dim)}.up{color:var(--rust)}.down{color:var(--teal)}button,select{font:inherit;min-height:38px;color:var(--ink);background:var(--tile);border:1px solid var(--rule);padding:6px 14px;border-radius:8px;cursor:pointer}select{max-width:100%}button:hover{background:var(--bay)}button[aria-pressed=true]{background:var(--teal);border-color:var(--teal);color:#fff}input{accent-color:var(--teal)}.bars{margin:17px 0 8px}.bar{display:grid;grid-template-columns:158px 1fr 108px;align-items:center;gap:13px;padding:6px 0}.bar b{font-weight:600;text-align:right}.track{width:100%;background:var(--paper);height:13px;border-radius:4px}.fill{height:100%;background:var(--teal);border-radius:4px}.tag{color:var(--teal);font-size:13px;font-weight:650}a{color:var(--teal);text-underline-offset:3px}.tip{background:var(--bay);font-size:14px;padding:12px 16px;border-radius:8px;margin:15px 0 0}.tables{overflow:auto;margin-top:15px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid var(--rule)}th:first-child,td:first-child{text-align:left}th{font-weight:600;color:var(--dim)}footer{margin-top:24px;color:var(--dim);font-size:13px;line-height:1.85}label{color:var(--dim)}canvas{display:block;max-width:100%}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--indigo);outline-offset:2px}
@media(max-width:680px){main{padding:16px 12px 28px}section{padding:14px}h2{font-size:18px}.bar{grid-template-columns:1fr auto;gap:4px 8px;font-size:14px;padding:7px 0}.track{grid-column:1/-1;grid-row:2;height:9px}.bar b{grid-row:1;grid-column:2}.options{gap:6px}button,select{font-size:14px;padding:6px 10px;min-height:42px}.grid{grid-template-columns:1fr 1fr}p{font-size:14px}}
.spread{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:18px 0}.focus{border-left:4px solid var(--teal);padding:10px 15px;background:var(--bay);border-radius:4px;margin:16px 0}.focus strong{font-size:18px}svg{display:block;max-width:100%;width:100%;height:auto;overflow:visible}.result{display:inline-block;padding:3px 10px;border-radius:12px;background:#f6e8df;color:#8a391f;font-size:13px;font-weight:650}.pass{color:var(--teal);background:var(--bay)}.modes{border-bottom:1px solid var(--rule);padding-bottom:12px;margin-bottom:16px}.grid>div{padding:10px;background:#f5f7f4;border-radius:8px}.options{margin:12px 0}.tile{padding:12px;border:1px solid var(--rule);border-radius:9px}.legend{font-size:13px;display:flex;gap:10px;flex-wrap:wrap;color:var(--dim)}.hint{font-size:13px;color:var(--dim);margin:6px 0}input[type=range]{width:100%;max-width:430px}.tabs{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}.tabs a{border:1px solid var(--teal);border-radius:8px;padding:7px 14px;text-decoration:none}.tabs a:hover{background:var(--bay)}.bars{font-size:14px}.mt{margin-top:17px}.grid .big{font-size:clamp(22px,2.9vw,30px)}.swatches{display:grid;grid-template-columns:repeat(4,1fr);gap:5px;margin:10px 0}.swatches>div{border-radius:6px;padding:7px 1px;text-align:center}section{scroll-margin-top:12px}small{display:inline-block}@media(max-width:760px){.spread{grid-template-columns:1fr}.bar{grid-template-columns:1fr auto;gap:4px 8px}.track{grid-column:1/-1;grid-row:2}.bar b{grid-row:1;grid-column:2}}@media(max-width:400px){.grid{gap:6px}.grid .big{font-size:19px}.grid>div{padding:7px}header{gap:2px}.options{gap:5px}button,select{font-size:13px;padding:6px 8px}}
.spread>*{min-width:0}.spread .tables{max-width:100%}.tile svg{min-width:0;max-width:100%}.row>*{min-width:0;max-width:100%}
.plotline{display:flex;align-items:center;gap:12px;padding:8px 0}.splitbar{height:14px;position:relative;background:#eff2ee;flex:1;border-radius:4px;min-width:0}.splitbar:before{content:"";position:absolute;left:50%;width:1px;top:-3px;bottom:-3px;background:#657e7a}.splitbar i{position:absolute;height:14px;border-radius:3px}.plabel{min-width:103px}.plotline b{min-width:78px;text-align:right}.tables{scrollbar-width:thin}.tables thead{background:#f7f9f6}.tables th:first-child,.tables td:first-child{position:sticky;left:0;background:#fff}.metric{font-size:15px;font-weight:bold}.boxnote{padding-top:12px;color:var(--dim);font-size:14px}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin:0 5px 1px 0}.point{cursor:pointer}details{margin-top:15px}summary{cursor:pointer;color:var(--teal)}@media(max-width:540px){.plotline{font-size:13px;gap:5px}.plabel{min-width:72px}.plotline b{min-width:64px}.tables th,.tables td{font-size:13px;padding:7px 8px}.grid .big{overflow-wrap:anywhere}.gap{margin-top:12px}}
</style>
<main>
<header><span class="meta">PHYSON　/　A4　·　2026.12.27</span><span class="desc">全 Transformer　·　独立确认</span></header>
<h1>测一次，继续测，还是直接执行？</h1>
<p>把 C4 的材料估计交给目标规划器。每一步都计入测量代价和材料损耗，最后用独立物理模拟检查执行结果。</p>
<div class="tabs"><a href="#loop">闭环验收</a><a href="#action">逐次执行</a><a href="#precision">精度复核</a><a href="#board">大板规划</a><a href="#matrix">37 种动作</a></div>
<div class="focus"><span class="result pass">A4 × C4 通过</span>　相对完全不测，同分布总成本下降 15.38%，联合留出下降 10.27%。<br><span class="result">A4 大板部分通过</span>　扩展动作库有效，完整模型相对同库强对照未达标。</div>
<section id="loop"><div class="row"><h2>实际成本降低了多少？</h2><span class="meta">联合物理闭环</span></div>
<div class="options modes" id="panel"></div><div class="grid" id="headline"></div>
<p class="tip" id="ci"></p>
<div class="spread">
<div><h3>给定任务后的测量次数</h3><div id="stopBars" class="bars"></div><div class="hint" id="counts"></div></div>
<div><h3>主动减零测量，损失分解</h3><div class="tables" id="account"></div></div></div>
<p class="hint">强对照在校准材料上锁定，每个目标单独预定次数与位置。可避免损失为对照成本减去所有可行路径和动作的事后最小成本，按实例计算再求平均。</p>
<div class="row mt"><label>对照组　<select id="family"></select></label><label>指标　<select id="metric"></select></label></div>
<div class="bars" id="compare"></div>
<div id="strategy" class="tables"></div>
<p class="tip" id="explain"></p>
<label class="mt" for="price">测量正功与磨损的收费倍数　<span id="multiple"></span></label><br><input id="price" type="range" min="0" max="40" value="10" step="1">
<div id="newcost" class="hint"></div><p class="hint">上述滑块只变更已选动作的成本记账，测量路径与物理结果保持原样。正式判定使用 1 倍。</p>
</section>
<section id="action"><div class="row"><h2>从第一条读数到实际加载</h2><span class="meta">来源 0　/　种子 101</span></div>
<div class="options" id="scene"></div><div class="row">
<label>目标　<select id="zone"></select></label><label>反力　<select id="target"></select></label><label>幅度上限　<select id="budget"></select></label></div>
<div class="grid" id="outcome"></div>
<div class="spread"><div class="tile"><h3>板形和探测位置</h3>
<svg id="plate" viewBox="0 0 400 246" aria-label="公开网格、缺口、目标和测量位置"></svg><div id="plan" class="hint"></div>
</div><div class="tile"><h3>已执行探测的实测信号</h3><div id="legend" class="legend"></div><svg viewBox="0 0 387 195" id="signal" aria-label="实测七点反力曲线"></svg>
<p id="measurement" class="hint"></p></div></div>
<div class="tables" id="state"></div>
<p class="hint">估计值和真实值均为探测后状态。刚度除以 4，临界值除以 0.08。真值只供验收。网格以初始位置绘制，不代表加载后的形变。</p>
<div class="row mt"><h3>同一探测路径下，正式指令的排序</h3><label>排序　<select id="sort"></select></label></div>
<div id="sampleNote" class="tip"></div>
<details open><summary>查看预算内候选</summary><div id="orders" class="tables" style="max-height:425px"></div></details>
<p class="hint">风险分数含模型对不确定性的代价估计。实测成本含探测费用与实际断裂。标有“新”的命令引入幅值插值、重心移动、方向和节奏变化。</p>
</section>
<section id="precision"><div class="row"><h2>把物理时间步缩小四倍</h2><label>对照　<select id="fineCtrl"></select></label></div>
<p>固定全部已选决策，单独计算相对同一对照的成本差。只比较原动作的敏感性，不在新精度上重新选动作。</p>
<div class="tables" id="fine"></div><div class="hint">两组各 256 块材料，九个方法，884,736 条已选决策。共复用 52,683 条不同物理路径。细化结果不替代正式裁决。</div></section>
<section id="board"><div class="row"><h2>大板规划与可达性</h2><span class="meta">A4　/　40 × 40</span></div>
<p>连续参数候选在原始冲量上限内改变加载方向、重心、持续时间与力度。先预选两段，再根据第一段已经发生的状态重选第二段。</p>
<div class="options" id="boardSet"></div><div class="row modes"><div id="origin" class="options"></div><label>指标　<select id="quantity"></select></label></div>
<div id="boardCards" class="grid"></div><div id="boardBars" class="bars"></div><div id="boardNote" class="tip"></div>
<div id="boardTable" class="tables"></div><p class="hint">运动达标率为实际选择的表现。动作库可达率是其中至少存在一个动作能达标的任务比例。各项损失与误差越低越好。</p></section>
<section id="matrix"><h2>37 种动作怎样分配两次脉冲？</h2>
<div class="options" id="mapSet"></div>
<div class="row"><label>起点　<select id="start"></select></label><label>早期 → 晚期　<select id="sides"></select></label><label>强度　<select id="mag"></select></label><label>损伤权重　<select id="fee"></select></label></div>
<p class="tip" id="selected"></p>
<div class="spread"><div id="cells" class="tile"></div><div>
<h3>点击可行格，核查这条序列</h3><div id="optionCost" class="grid"></div>
<div id="pulses" class="tables"></div><div class="hint">角度按水平方向为零，脉宽单位为子步。冲量是相对原单脉冲的比例，两次相加不超过 2。</div></div></div>
<p class="hint">固定来源 0 与种子 101。行表示第一段，列表示第二段。格内为实测总损失，颜色越深越低。圆点表示实际选择，星号表示事后最优。横线表示预算或规则不允许。</p>
</section>
<footer>来源为本分支锁定的逐构型计分。重复动作和训练种子不增加独立来源数。<br><a href="ABC-A4-results.md">验收报告</a>　<a href="../results/abc_a4/decision.json">判定数据</a>　<a href="ABC-A4-reproduction.md">复验说明</a></footer>
</main>
<script type="application/json" id="data">@@DATA</script>
<script>
const info=JSON.parse(document.getElementById('data').textContent), D=info.data
const $=id=>document.getElementById(id)
function pct(a,d=2){return (100*a).toFixed(d)+'%'}
function diff(a){return (a>0?'+':'')+pct(a)}
function cards(id,rows){$(id).innerHTML=rows.map(([name,value,style=''])=>'<div><div class="desc">'+name+'</div><div class="big '+style+'">'+value+'</div></div>').join('')}
function bars(id,rows,scale){$(id).innerHTML=rows.map(([name,val,color,text])=>'<div class="bar"><span>'+name+'</span><div class="track"><div class="fill" style="background:var(--'+color+');width:'+Math.max(0,Math.min(100,100*val/scale))+'%"></div></div><b>'+text+'</b></div>').join('')}
function options(id,rows,select,done){$(id).innerHTML='';for(const [key,label] of rows){const b=document.createElement('button');b.type='button';b.textContent=label;b.setAttribute('aria-pressed',key===select);b.onclick=()=>{for(const btn of $(id).children)btn.setAttribute('aria-pressed',btn===b);done(key)};$(id).append(b)}}
function table(id,cols,rows){$(id).innerHTML='<table><thead><tr>'+cols.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}

function choose(id,items,selected,fn){const e=$(id);e.innerHTML='';for(const [k,v] of items){const o=document.createElement('option');o.value=k;o.textContent=v;e.add(o)}e.value=selected;e.onchange=()=>fn(e.value)}
function desc(label,x,cls){return '<strong class="'+cls+'">'+label+'</strong> '+x}
function f(x,n=5){return Number(x).toFixed(n)}
function sign(x,n=5){return (x>0?'+':'')+f(x,n)}
const cohort=[['test','同分布'],['both','联合留出'],['place','板宽'],['notch','缺口'],['novel','板宽与缺口'],['width','退化律'],['noise','读数噪声']]
function textBar(id,series,fmt,highlight,other){let mx=Math.max(...series.map(e=>e[1]),1e-12);bars(id,series.map(([label,x,name])=>[label,x,name===highlight?'teal':name===other?'indigo':'rule',fmt(x)]),mx)}

function signedBars(id,series,scale,good=true){$(id).innerHTML=series.map(([label,value])=>{let w=Math.min(50,50*Math.abs(value)/(scale||1));return '<div class="plotline"><span class="plabel">'+label+'</span><div class="splitbar"><i style="background:var(--'+((value>=0)===good?'teal':'rust')+');width:'+w+'%;left:'+(value>=0?50:50-w)+'%"></i></div><b>'+diff(value)+'</b></div>'}).join('')}
function groupNames(arr){return arr.map((name,i)=>[String(i),name])}
function range(a,n){return '['+f(a.corrected_lo,n)+', '+f(a.corrected_hi,n)+']'}
const zoneNames=['带 1','带 2','带 3','带 4','左半','右半']
function pathName(n){let path=info.paths[n];return n===0?'无探测':path.filter(x=>x>=0).map(x=>zoneNames[x]).join(' → ')}
function gauge(id,reading,order){
 const samples=reading.flat(),hi=Math.max(.01,...samples)*1.1,lo=Math.min(-.005,...samples),X=i=>42+i*54,Y=x=>161-139*(x-lo)/(hi-lo)
 let out=''
 for(let i=0;i<=3;i++){let v=lo+i*(hi-lo)/3;out+='<path stroke="#dce3e0" d="M40 '+Y(v)+' H374"/><text font-size="11" fill="#486469" x="34" y="'+(Y(v)+4)+'" text-anchor="end">'+f(v,2)+'</text>'}
 for(let i=0;i<7;i++)out+='<text x="'+X(i)+'" y="181" font-size="11" text-anchor="middle" fill="#4a676b">'+(i+1)+'</text>'
 reading.forEach((v,j)=>{let c=j?'#46579b':'#03695f';out+='<polyline fill="none" stroke="'+c+'" stroke-width="2.7" points="'+v.map((x,i)=>X(i)+','+Y(x)).join(' ')+'"/>'+v.map((x,i)=>'<circle cx="'+X(i)+'" cy="'+Y(x)+'" r="3.6" fill="'+c+'"><title>'+zoneNames[info.paths[order][j]]+' · '+f(x)+'</title></circle>').join('')})
 $(id).innerHTML=out
}
const J=info.joint,A=info.own,more=info.extra
let environment='test',family='decision',measure='total',scene='test',zone=1,target=1,budget=1,sort='model',fineCtrl='goal'
const sets={
 decision:[['none','不测'],['one','固定一次'],['two','强制两次'],['pre2','提前选两次'],['goal','逐目标预定'],['pre','独立校准提前选'],['paired','同首探提前选'],['roll','主动停止']],
 evidence:[['none','不测'],['mute','同路径屏蔽'],['wrong','同路径换读数'],['roll','主动停止']],
 model:[['legacy','原 C3 · 16 条'],['same16','新模型 · 16 条'],['kernel','固定核 · 32 条'],['point','单值模型'],['mean','只按均值'],['roll','风险选优']],
 static:[['none','不测'],['random','随机两次'],['fixed','固定两次'],['goal2','按目标固定两次'],['goal','按目标固定次数'],['roll','主动停止']]
}
function joint(){
 let d=J.panels[environment],t=d.table,z=t.roll,e=more[environment],base=d.main
 cards('headline',[['相对不测成本',diff(d.none.relative),'down'],['相对强对照成本',diff(base.relative),'down'],['收回可避免损失',pct(base.reclaimed)],['实际成功率',pct(z.success)]])
 $('ci').textContent='主动减强对照 '+sign(base.delta,6)+'，配对 98.75% 区间 '+range(base,6)+'。'+base.lower_seeds+' / 8 个种子改善。'+(['test','both'].includes(environment)?'该面板参与验收。':'这是单独的诊断面板。')
 bars('stopBars',[['直接执行',z.n0,'rule',pct(z.n0)],['测一次后停',z.n1,'teal',pct(z.n1)],['测两次',z.n2,'indigo',pct(z.n2)]],1)
 $('counts').textContent='平均每次任务测 '+f(z.probes,3)+' 次。与同首探预定方案相比，'+pct(z.path_change)+' 的探测路径、'+pct(z.action_change)+' 的正式动作发生改变。'
 table('account',['来源','相对零测量的变化'],[['读数改变动作',sign(e.info_value.delta,6)],['材料状态变化',sign(e.physical.delta,6)],['探测正功与磨损',sign(e.price.delta,6)],['合计',sign(e.overall.delta,6)]])
 const methods=sets[family]
 textBar('compare',methods.map(([k,v])=>[v,t[k][measure],k]),v=>measure==='success'?pct(v):f(v,measure==='probes'?3:6),'roll','goal')
 table('strategy',['方法','实际成本','次数','测量成本','跟踪','断裂','成功率'],methods.map(([k,label])=>{let x=t[k];return [label,f(x.total,6),f(x.probes,3),f(x.price),f(x.track),f(x.frac),pct(x.success)]}))
 $('explain').textContent='主动相对固定一次的成本变化为 '+diff(e.one.relative)+'，相对强制两次为 '+diff(e.two.relative)+'。保持同一探测路径时，风险选优相对单值对照为 '+diff(e.point.relative)+'。强对照锁定为按目标预先选定次数与位置。'
 sensitivity()
}
function sensitivity(){
 let t=J.panels[environment].table,k=+$('price').value/10
 let adjusted=v=>v.total+(k-1.)*v.price
 $('multiple').textContent=k.toFixed(1)+' 倍'
 $('newcost').textContent='调整后，主动 '+f(adjusted(t.roll),6)+'，逐目标预定 '+f(adjusted(t.goal),6)+'，不测 '+f(adjusted(t.none),6)+'。主动相对逐目标预定 '+diff(adjusted(t.roll)/adjusted(t.goal)-1)+'。'
}
function geometry(e,place,path){
 const [a,b,side,width]=e.geo,w=Math.round(width*8),length=Math.round(b*w/2),gap=a*2
 let dx=348/w,dy=20,show='<rect x="26" y="26" width="348" height="161" rx="6" fill="#f4f7f4"/>'
 show+='<rect x="'+(26+place*87)+'" y="26" width="87" height="161" fill="#d9e9e4"/>'
 let sx=i=>26+dx*(i+.5),sy=j=>176-20*j
 function isCut(i,j,k,l){return side*((i+k)/2-(w-1)/2)>(w-1)/2-length && Math.abs((j+l)/2-3.5-gap)<.10}
 for(let i=0;i<w;i++)for(let j=0;j<8;j++)for(let [m,n] of [[0,1],[1,0],[1,1],[1,-1]]){
   if(i+m>=w||j+n>7||j+n<0)continue
   let cut=isCut(i,j,i+m,j+n)
   show+='<line x1="'+sx(i)+'" y1="'+sy(j)+'" x2="'+sx(i+m)+'" y2="'+sy(j+n)+'" stroke="'+(cut?'#bd4424':(m&&n?'#d5dfdf':'#9fb5b4'))+'" '+(cut?'stroke-width="2" stroke-dasharray="3 3"':'')+'/>'
 }
 for(let i=0;i<w;i++)for(let j=0;j<8;j++)show+='<circle cx="'+sx(i)+'" cy="'+sy(j)+'" r="2.7" fill="'+(Math.floor(i*4/w)===place?'#08665b':'#59777a')+'"/>'
 for(let i=0;i<4;i++)show+='<text x="'+(69.5+87*i)+'" y="15" font-size="13" text-anchor="middle" fill="#335456">带 '+(i+1)+'</text>'
 info.paths[path].forEach((z,i)=>{if(z<0)return; let start=z<4?z:z===4?0:2,len=z<4?1:2
    show+='<rect x="'+(26+start*87)+'" y="'+(198+i*21)+'" width="'+(len*87)+'" height="17" rx="3" fill="'+(i===0?'#07665d':'#4863a3')+'"/><text fill="white" font-size="11" text-anchor="middle" x="'+(26+(start+len/2)*87)+'" y="'+(210+i*21)+'">探测 '+(i+1)+'</text>'})
 $('plate').innerHTML=show
}
function example(){
 let e=J.demo[scene],i=6*zone+2*target+budget,route=e.path[i],a=e.action[i],go=info.goals[i],entry=e.scores.roll
 const path=info.paths[route].filter(v=>v>=0),n=path.length
 geometry(e,zone,route)
 $('plan').textContent='红色虚线为初始断键，绿色底为目标。原计划 '+pathName(e.commit[i])+'，实际 '+pathName(route)+'。'
 $('legend').innerHTML=path.map((q,k)=>'<strong style="color:'+(k?'#4863a3':'#08665b')+'">第 '+(k+1)+' 次 · '+zoneNames[q]+'</strong>').join('　')
 if(n)gauge('signal',e.readings[i].slice(0,n),route)
 else $('signal').innerHTML='<text x="193" y="92" text-anchor="middle" fill="#395a59" font-size="18">本次决策未调用传感器</text>'
 $('measurement').textContent=n?'每次 7 个采样点，纵轴为带噪广义反力。':'模型仅根据已知目标和公开几何选择动作。'
 const vals=e.physical[i],pred=e.forecast[i]
 cards('outcome',[['实际测量',n+' 次'],['正式动作','带 '+(info.commands[a][0]+1)+' · '+info.commands[a][1]],['总成本',f(entry.total[i],5)],['任务结果',entry.success[i]?'达到目标':'未达目标',entry.success[i]?'down':'up']])
 table('state',['区域','刚度估计','真实刚度','阈值估计','真实阈值'],[0,1,2,3].map(k=>[zoneNames[k],...[0,1].flatMap(j=>[f(e.estimate[i][k][j],4),f(e.truth[i][k][j],4)])]))
 const rows=info.commands.map(([location,amp],k)=>{
   let [early,late,own]=vals[k][zone],broken=vals[k].reduce((x,q)=>x+q[2],0)
   let physical=.2*Math.abs(early-.26*go[1])/.07+.6*Math.abs(late-go[1])/.24+.2*(broken-.65*own)/6+entry.price[i]
   return {k,location,amp,physical,late,broken,model:e.prices[i][k],forecast:pred[k][zone][1]}
 }).filter(x=>x.k%4<=go[2])
 let minimum=Math.min(...rows.map(v=>v.physical)),chosen=rows.find(x=>x.k===a),best=Math.min(...rows.map(v=>v.model))
 if(Math.abs(chosen.physical-entry.total[i])>1.e-5||Math.abs(chosen.model-best)>1.e-5)throw Error('Wrong recorded decision')
 rows.sort((v,w)=>v[sort]-w[sort])
 $('sampleNote').textContent='实测晚期反力 '+f(chosen.late,4)+'，同一探测后实际最优代价 '+f(minimum,5)+'。所选动作额外损失 '+f(chosen.physical-minimum,5)+'。'
 table('orders',['动作','风险分数','实测成本','预计反力','实测反力','新增断键','结果'],rows.map(v=>['带 '+(v.location+1)+' · '+v.amp+(v.k>=16?' 新':''),f(v.model),f(v.physical),f(v.forecast,4),f(v.late,4),v.broken,(v.k===a?'模型选中 ':'')+(v.physical-minimum<1e-7?'实际最优':'')]))
}
function precision(){
 const fine=info.fine
 table('fine',['积分步数','同分布差值','相对变化','联合留出差值','相对变化'],[160,320,640].map(n=>[n,...['test','both'].flatMap(s=>{let a=fine[s][String(n)].contrasts[fineCtrl];return [sign(a.delta,7),diff(a.relative)]})]))
}
options('panel',cohort,environment,v=>{environment=v;joint()})
choose('family',[['decision','测量策略'],['model','同路径模型'],['evidence','信息隔离'],['static','固定与随机']],family,v=>{family=v;joint()})
choose('metric',[['total','总成本'],['success','成功率'],['regret','全路径后悔值'],['action_regret','同路径动作后悔值'],['probes','平均测量次数'],['price','测量成本'],['track','跟踪损失'],['frac','断裂代价']],measure,v=>{measure=v;joint()})
$('price').oninput=sensitivity
options('scene',cohort.filter(([k])=>k in J.demo),scene,v=>{scene=v;example()})
choose('zone',groupNames(['带 1','带 2','带 3','带 4']),String(zone),v=>{zone=+v;example()})
choose('target',groupNames(['0.14','0.23','0.32']),String(target),v=>{target=+v;example()})
choose('budget',groupNames(['0.058','0.076']),String(budget),v=>{budget=+v;example()})
choose('sort',[['model','风险分数'],['physical','实际成本'],['k','命令编号']],sort,v=>{sort=v;example()})
choose('fineCtrl',[['goal','目标固定'],['none','不测'],['paired','同首探提前选完'],['one','只测一次'],['two','强制测满'],['point','单值读出'],['pre','独立校准提前选完'],['mean','按均值决策']],fineCtrl,v=>{fineCtrl=v;precision()})
joint();example();precision()

let surface='test',origin='all',quantity='total'
const names=[['a3','原 A3'],['four','A4 限定原四条'],['fixed','按目标固定'],['elastic','标称弹性图'],['raw','无标称预测开环'],['open','A4 提前选完'],['silent','A4 屏蔽反馈'],['swap','A4 置换反馈'],['roll','A4 滚动']]
function board(){
 let p=D.panels[surface][origin],t=p.table,a=t.roll
 cards('boardCards',[['总损失相对 A3',diff(p.original.relative),p.original.relative<0?'down':'up'],['同库强对照',diff(p.strong.relative)],['可达率 · 4 条',pct(a.old_available)],['可达率 · 37 条',pct(a.available)]])
 textBar('boardBars',names.map(([k,label])=>[label,t[k][quantity],k]),v=>['hit','achieved'].includes(quantity)?pct(v):f(v,quantity==='collateral'?2:6),'roll','a3')
 $('boardNote').textContent='滚动相对同模型一次选完的损失变化为 '+diff(p.rolling.relative)+'，绝对差值区间 '+range(p.rolling,6)+'。累计冲量相当于 '+f(a.impulse,2)+' 个原始脉冲，预算上限为 2。'
 table('boardTable',['方法','总损失','运动达标','选中最优','断键数','冲量'],names.map(([k,n])=>{let r=t[k];return [n,f(r.total,6),pct(r.achieved),pct(r.hit),f(r.collateral,2),f(r.impulse,3)]}))
}
let label='test',start=0,sides=0,mag=1,fee=1
const codes=['停','左','右','左弱','右弱','左强','右强']
function pickName(i){return info.pairs[i].map(z=>codes[z]).join(' → ')}
function drawMap(){
 const e=D.demo[label],g=sides*6+mag*2+fee,tot=e.total[start][g],a=e.actions.roll[start][g],real=tot.indexOf(Math.min(...tot))
 $('selected').textContent='初始 '+pickName(e.actions.open[start][g])+'，读取首段后 '+pickName(a)+'，实际最优 '+pickName(real)+'。A4 后悔值 '+f(tot[a]-tot[real],5)+'。'
 const w=Math.max(1.e-9,Math.max(...tot)-tot[real]),box=$('cells')
 box.innerHTML='<div class="hint" style="margin-top:0">列为续段，点击数值切换</div>'
 const grid=document.createElement('div')
 grid.style.cssText='display:grid;grid-template-columns:repeat(8,minmax(0,1fr));align-items:center;gap:3px;text-align:center;font-size:clamp(10px,1.6vw,13px)'
 grid.innerHTML='<span>↓ →</span>'+codes.map(x=>'<b>'+x+'</b>').join('')
 const choices=[]
 function inspect(i){
   let cmd=e.ctrl[start][i],v=e.track[start][g][i]
   for(const [j,b] of choices){b.style.outline=i===j?'2px solid #db8339':'none';b.setAttribute('aria-pressed',String(j===i))}
   cards('optionCost',[['已选序列',pickName(i)],['真实成本',f(tot[i])],['运动阈值 0.25',f(v,4),v<=.25?'down':'up'],['附带断键',e.damage[start][g][i]]])
   table('pulses',['时段','位置','冲量','脉宽','方向'],[0,1].map(n=>{let d=cmd.slice(8*n,8*n+8),k=info.pairs[i][n];return [n+1,codes[k],f(d[1],3),k?Math.round(d[3]*16):'—',k?Math.round(180/Math.PI*Math.atan2(d[7],d[6]))+'°':'—']}))
 }
 for(let i=0;i<7;i++){
   let span=document.createElement('b');span.textContent=codes[i];grid.append(span)
   for(let j=0;j<7;j++){
     let id=info.pairs.findIndex(([x,y])=>x===i&&y===j)
     if(id===-1){let blank=document.createElement('span');blank.textContent='—';grid.append(blank);continue}
     let t=(tot[id]-tot[real])/w,b=document.createElement('button')
     b.style.cssText='font-size:clamp(9px,1.5vw,12px);min-height:45px;min-width:0;line-height:1.25;padding:2px 0;border-radius:4px;border:0;background:rgba(7,104,96,'+(.06+.90*(1-t))+');color:'+(t>.44?'#14393b':'white')
     b.title=pickName(id)+' · '+f(tot[id],6)
     b.innerHTML=f(tot[id],2)+'<br>'+(id===a?'●':'')+(id===real?'★':'')
     b.onclick=()=>inspect(id);choices.push([id,b]);grid.append(b)
   }
 }
 box.append(grid);inspect(a)
}
options('boardSet',[['test','同分布'],['place','位置与间隔'],['width','脉宽与节奏'],['low','低载']],surface,v=>{surface=v;board()})
options('origin',[['all','合并起点'],['19','第 19 帧'],['32','第 32 帧']],origin,v=>{origin=v;board()})
choose('quantity',[['total','总损失'],['regret','后悔值'],['achieved','运动达标'],['hit','命中最优'],['track','运动损失'],['collateral','附带断键'],['impulse','相对冲量']],quantity,v=>{quantity=v;board()})
options('mapSet',[['test','同分布'],['place','位置与间隔'],['low','低载']],label,v=>{label=v;drawMap()})
choose('start',groupNames(['第 19 帧','第 32 帧']),String(start),v=>{start=+v;drawMap()})
choose('sides',groupNames(['左 → 左','左 → 右','右 → 左','右 → 右']),String(sides),v=>{sides=+v;drawMap()})
choose('mag',groupNames(['0.015','0.040','0.080']),String(mag),v=>{mag=+v;drawMap()})
choose('fee',groupNames(['0.05','0.30']),String(fee),v=>{fee=+v;drawMap()})
board();drawMap()

</script>
</html>
'''

def build():
    info={"data":json.loads((DATA/"decision.json").read_text(encoding="utf8"))}
    def read(p):return json.loads(p.read_text(encoding="utf8"))
    cfg=read(DATA.parent/"abc_ac4/records/lock.json")["settings"]
    info.update(own=read(DATA/"records/lock.json")["settings"],joint=read(DATA.parent/"abc_ac4/decision.json"),
        extra=read(DATA.parent/"abc_ac4_delivery/effects.json")["panels"],goals=cfg["goals"],paths=cfg["paths"],
        commands=cfg["commands"],pairs=read(DATA/"records/lock.json")["settings"]["actions"],
        fine=read(DATA.parent/"abc_ac4_precision/sensitivity.json")["panels"])
    raw=json.dumps(info,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    return TEMPLATE.replace("@@DATA",raw)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    html=build()
    if a.check:
        assert HTML.read_text(encoding="utf-8")==html
    else:
        with HTML.open("x",encoding="utf-8",newline="\n") as f:f.write(html)
    print("PAGE",HTML.name,len(html.encode("utf8")))
