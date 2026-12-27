"""Rebuild the offline results page from the locked per-case analysis."""
import argparse,json,csv
from pathlib import Path
import gzip, numpy as np, base64
ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/"results/abc_a5"
HTML=ROOT/"docs/ABC-A5-review.html"
TEMPLATE=r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>三维物理状态复用与目标规划 · Physon</title>
<style>
:root{color-scheme:light;--paper:#f4f4ef;--ink:#162e32;--dim:#496267;--rule:#cdd8d3;--teal:#096c64;--rust:#aa4025;--tile:white;--bay:#dceae5;--indigo:#4a60a3}
*{box-sizing:border-box}body{margin:0;font:15px/1.65 "Segoe UI","Microsoft YaHei",system-ui,sans-serif;background:var(--paper);color:var(--ink);font-variant-numeric:tabular-nums}main{max-width:1110px;margin:auto;padding:30px 36px 48px}header{border-bottom:1px solid var(--rule);display:flex;gap:12px;flex-wrap:wrap;justify-content:space-between;padding:0 0 16px}small,.meta,.desc{color:var(--dim);font-size:13px}.meta{letter-spacing:.08em;font-weight:600}h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,4vw,42px);line-height:1.3;letter-spacing:-.03em;margin:22px 0 10px}h2{font-size:20px;line-height:1.5;margin-bottom:9px}h3{font-size:15px}p{max-width:78ch;line-height:1.8}section{margin-top:21px;padding:24px;background:var(--tile);border:1px solid var(--rule);border-radius:14px}.row,.options{display:flex;flex-wrap:wrap;gap:8px;align-items:center}.row{justify-content:space-between;gap:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(195px,100%),1fr));gap:14px;margin-top:19px}.grid>div{min-width:0}.big{font-size:clamp(23px,3.5vw,32px);font-weight:650;letter-spacing:-.025em;line-height:1.4}.muted{color:var(--dim)}.up{color:var(--rust)}.down{color:var(--teal)}button,select{font:inherit;min-height:38px;color:var(--ink);background:var(--tile);border:1px solid var(--rule);padding:6px 14px;border-radius:8px;cursor:pointer}select{max-width:100%}button:hover{background:var(--bay)}button[aria-pressed=true]{background:var(--teal);border-color:var(--teal);color:#fff}input{accent-color:var(--teal)}.bars{margin:17px 0 8px}.bar{display:grid;grid-template-columns:158px 1fr 108px;align-items:center;gap:13px;padding:6px 0}.bar b{font-weight:600;text-align:right}.track{width:100%;background:var(--paper);height:13px;border-radius:4px}.fill{height:100%;background:var(--teal);border-radius:4px}.tag{color:var(--teal);font-size:13px;font-weight:650}a{color:var(--teal);text-underline-offset:3px}.tip{background:var(--bay);font-size:14px;padding:12px 16px;border-radius:8px;margin:15px 0 0}.tables{overflow:auto;margin-top:15px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid var(--rule)}th:first-child,td:first-child{text-align:left}th{font-weight:600;color:var(--dim)}footer{margin-top:24px;color:var(--dim);font-size:13px;line-height:1.85}label{color:var(--dim)}canvas{display:block;max-width:100%}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--indigo);outline-offset:2px}
@media(max-width:680px){main{padding:16px 12px 28px}section{padding:14px}h2{font-size:18px}.bar{grid-template-columns:1fr auto;gap:4px 8px;font-size:14px;padding:7px 0}.track{grid-column:1/-1;grid-row:2;height:9px}.bar b{grid-row:1;grid-column:2}.options{gap:6px}button,select{font-size:14px;padding:6px 10px;min-height:42px}.grid{grid-template-columns:1fr 1fr}p{font-size:14px}}
.spread{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:18px 0}.focus{border-left:4px solid var(--teal);padding:10px 15px;background:var(--bay);border-radius:4px;margin:16px 0}.focus strong{font-size:18px}svg{display:block;max-width:100%;width:100%;height:auto;overflow:visible}.result{display:inline-block;padding:3px 10px;border-radius:12px;background:#f6e8df;color:#8a391f;font-size:13px;font-weight:650}.pass{color:var(--teal);background:var(--bay)}.modes{border-bottom:1px solid var(--rule);padding-bottom:12px;margin-bottom:16px}.grid>div{padding:10px;background:#f5f7f4;border-radius:8px}.options{margin:12px 0}.tile{padding:12px;border:1px solid var(--rule);border-radius:9px}.legend{font-size:13px;display:flex;gap:10px;flex-wrap:wrap;color:var(--dim)}.hint{font-size:13px;color:var(--dim);margin:6px 0}input[type=range]{width:100%;max-width:430px}.tabs{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}.tabs a{border:1px solid var(--teal);border-radius:8px;padding:7px 14px;text-decoration:none}.tabs a:hover{background:var(--bay)}.bars{font-size:14px}.mt{margin-top:17px}.grid .big{font-size:clamp(22px,2.9vw,30px)}.swatches{display:grid;grid-template-columns:repeat(4,1fr);gap:5px;margin:10px 0}.swatches>div{border-radius:6px;padding:7px 1px;text-align:center}section{scroll-margin-top:12px}small{display:inline-block}@media(max-width:760px){.spread{grid-template-columns:1fr}.bar{grid-template-columns:1fr auto;gap:4px 8px}.track{grid-column:1/-1;grid-row:2}.bar b{grid-row:1;grid-column:2}}@media(max-width:400px){.grid{gap:6px}.grid .big{font-size:19px}.grid>div{padding:7px}header{gap:2px}.options{gap:5px}button,select{font-size:13px;padding:6px 8px}}
.spread>*{min-width:0}.spread .tables{max-width:100%}.tile svg{min-width:0;max-width:100%}.row>*{min-width:0;max-width:100%}
.plotline{display:flex;align-items:center;gap:12px;padding:8px 0}.splitbar{height:14px;position:relative;background:#eff2ee;flex:1;border-radius:4px;min-width:0}.splitbar:before{content:"";position:absolute;left:50%;width:1px;top:-3px;bottom:-3px;background:#657e7a}.splitbar i{position:absolute;height:14px;border-radius:3px}.plabel{min-width:103px}.plotline b{min-width:78px;text-align:right}.tables{scrollbar-width:thin}.tables thead{background:#f7f9f6}.tables th:first-child,.tables td:first-child{position:sticky;left:0;background:#fff}.metric{font-size:15px;font-weight:bold}.boxnote{padding-top:12px;color:var(--dim);font-size:14px}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin:0 5px 1px 0}.point{cursor:pointer}details{margin-top:15px}summary{cursor:pointer;color:var(--teal)}@media(max-width:540px){.plotline{font-size:13px;gap:5px}.plabel{min-width:72px}.plotline b{min-width:64px}.tables th,.tables td{font-size:13px;padding:7px 8px}.grid .big{overflow-wrap:anywhere}.gap{margin-top:12px}}
.readout{font-size:16px;font-weight:600;letter-spacing:-.015em}.marker{background:#ebf0ed;border-radius:5px;padding:4px 8px;display:inline-block;font-size:12px}.subnote{border:1px solid var(--rule);border-radius:10px;padding:12px;font-size:14px}details{min-width:0;overflow-wrap:anywhere}.tables td strong{color:var(--teal)}.spl{display:flex;gap:12px;flex-wrap:wrap;align-items:center}.mini{font-size:14px;color:var(--dim);line-height:1.6}canvas{width:100%;font-family:system-ui;display:block}.grid>.tile{background:#fff}input[type=range]{max-width:100%;display:block;margin:14px auto}span.value{display:inline-block;min-width:4ch;color:var(--teal);font-weight:600}
</style>
<main>
<header><span class="meta">PHYSON　/　A5　·　2026.12.27 UTC</span><span class="desc">全 Transformer　·　独立确认</span></header>
<h1>同一份三维状态，能支持哪些行动？</h1>
<p>给出相同的后续载荷，主线内部估计让末位置误差降低约三分之一。允许规划器看完首段再调动作，联合留出中的目标偏差却上升了。</p>
<div class="tabs"><a href="#viewer">三维分叉</a><a href="#review">独立验收</a><a href="#group">反馈与决策</a><a href="#example">逐目标选优</a><a href="#extra">未见程序与网格</a><a href="ABC-AC5-results.md">联合报告 ↗</a></div>
<section id="viewer"><div class="row"><h2>从同一物理状态分出九条轨迹</h2><span class="meta">独立复核　·　家族 0　·　种子 101</span></div>
<p class="mini">真实参考与两个强度假设使用相同的加载命令。试件先持续加载到第 44 步，再分叉。轻拖任一图可同时旋转视角。白色短线为仍存活的连接，红线标记最近四步的新断裂。</p>
<div class="row mt"><label>第 44 步　<select id="program"></select></label><label>第 80 步　<select id="follow"></select></label><label>对照　<select id="hypothesis"></select></label></div>
<div class="spread">
<div style="background:#102a33;border-radius:10px;color:white;overflow:hidden"><div style="padding:12px 15px 0" class="row"><b>独立参考执行</b><span id="realEvents"></span></div><canvas id="actual" width="820" height="585" style="touch-action:none;cursor:grab" aria-label="独立参考求解器的三维物元轨迹"></canvas></div>
<div style="background:#102a33;border-radius:10px;color:white;overflow:hidden"><div style="padding:12px 15px 0" class="row"><b id="predictTitle">预测轨迹</b><span id="predEvents"></span></div><canvas id="forecast" width="820" height="585" style="touch-action:none;cursor:grab" aria-label="动力学预测从共享状态分叉的三维轨迹"></canvas></div>
</div>
<div class="row"><span class="legend"><span><i class="dot" style="background:#32bcaa"></i>外壳</span><span><i class="dot" style="background:#e5a354"></i>内部</span><span><i class="dot" style="background:#899eef"></i>撞击体</span></span><span class="readout" id="clock"></span></div>
<input aria-label="物理步数" type="range" id="frame" min="0" max="40" value="32">
<div class="options"><button id="play" type="button">播放</button><button id="toRoot" type="button">共同状态 44</button><button id="toObserve" type="button">再观测 80</button><button id="toEnd" type="button">终点 160</button><button id="rotate" type="button">更换视角</button><button id="coreView" type="button" aria-pressed="false">透视内部</button></div>
<div class="grid" id="demoValues"></div><div class="tip" id="demoTip"></div>
<p class="hint">这是实算轨迹的离线回放。每四个物理子步留一帧，单轴展示坐标误差不超过 0.00025。终点代价和断键计数均取未量化结果。全体包含撞击体，成本仅计靶体断键。示例属于完全独立的新组合测试，不能代表全部家族。</p></section>
<section id="review">
<div class="row"><h2>两项验收，分别判定</h2><span class="meta">每项独立来源　·　8 个种子</span></div>
<div id="study" class="options modes" aria-label="试验"></div>
<p id="principle" class="mini"></p>
<div class="row mt"><h3>动作相同时，能否复用内部场？</h3><b class="result pass" id="worldGate"></b></div>
<div class="tables" id="worldScore"></div>
<p class="hint">斜撞与剪切共六种程序，未参与梯度拟合，开发与校准时使用过。每项都要至少六个种子改善且误差差值区间完全低于零。</p>
<div class="row mt"><h3>目标相同时，能否选得更好？</h3><b class="result" id="planGate"></b></div>
<div class="tables" id="planScore"></div>
<p class="hint">收回比例 = 节省的总成本 ÷ 对照与同库下界的距离。每项还需收回至少 5%。两个面板共四项必须全部满足，报告双侧 98.75% 区间。表内正号表示候选数值增加。</p>
</section>
<section id="group">
<div class="row"><h2>从状态预测到实际代价</h2><b class="tag" id="groupTitle"></b></div>
<div id="panel" class="options modes" aria-label="面板"></div>
<div class="grid" id="headline"></div>
<p id="panelNote" class="tip"></p>
<div class="row mt"><label>物理程序　<select id="motion" aria-label="检验动作"></select></label><label>指标　<select id="field" aria-label="物理指标"></select></label></div>
<div id="errors" class="bars"></div>
<p id="errorNote" class="mini"></p>
<div class="row mt"><h3>控制策略</h3><label>观察量　<select id="price" aria-label="成本观察量"></select></label></div>
<div id="valueBars" class="bars"></div>
<p id="costCaption" class="mini"></p>
<details><summary>逐项展开成本、成功率和库内选优</summary><div id="prices" class="tables"></div></details>
<div class="row mt"><h3>第 80 步，读到反馈后换了什么？</h3><span class="marker">同一首段配对</span></div>
<div class="grid" id="moves"></div>
<div class="spread"><div class="tile"><h3>原续段 → 采用的续段</h3><div id="transitions" class="tables"></div><p class="hint">对角线为没有改选的次数。行是提前决定，列是看到反馈后实际执行。次数包含同一试件多个目标和种子。</p></div><div class="tile"><h3>重选减去提前选完的任务成本</h3><div id="modes" class="bars"></div><p class="hint">同一任务的绝对代价差，左侧表示改善，右侧表示增加。分量与总差使用相同单位。</p></div></div>
<div id="verdict" class="tip"></div>
<p class="hint">动作库由六类首段各搭配三种续段组成。真实执行来自独立公式参考。目标、内核、动作与种子只作配对，家族为独立来源。上方的试验与面板切换同时作用于这一节。</p>
</section>
<section id="example">
<div class="row"><h2>逐目标复盘一组同外观试件</h2><span class="meta">联合试验　·　家族 0　·　种子 101</span></div>
<p class="mini">选定任务后查看 18 条反事实程序的实际成本。两个内部试件共享公开条件，分别观测。下界只供事后核对，选动作时不提供这些成本。</p>
<div class="row mt"><label>示例组　<select id="exPanel"></select></label><label>内核　<select id="exVariant"></select></label></div>
<div class="row mt"><label>目标　<select id="exTask"></select></label><label>幅度　<select id="exSize"></select></label><label>断裂权重　<select id="exWeight"></select></label></div>
<div class="grid" id="best"></div>
<div class="tables" id="choices"></div>
<div class="legend mt"><span><i class="dot" style="background:#0b7667"></i>联合滚动的动作</span><span><i class="dot" style="background:#545fb1"></i>同库最低成本</span><span>◆ 两者重合</span></div>
<div id="recommend" class="tip"></div>
</section>
<section id="extra">
<div class="row"><h2>另取新试件，检验动作和网格</h2><b class="marker">独立诊断</b></div>
<p>新增三种复合指令，选型期间未使用。先逐条执行选定的动作，再展开九种反事实。指定目标的时序成本与全部目标的离线汇总分别统计。</p>
<div class="grid" id="cold"></div><div class="tables" id="coldFull"></div>
<p class="boxnote">另 64 对同物理边长的 6³ 与 7³ 试件，调整格距和步长，在相同物理时刻将细网格结果插值到粗网格。两种网格都没有新断裂。</p>
<div class="tables" id="mesh"></div>
<p class="tip">本轮使用受控合成三维试件。位置检验通过，存活连接还会判错。网格对照保留了表面离散和记忆跨度的差异，尚不能证明连续极限或真实物体上的有效性。</p>
</section>
<footer>来源为本分支锁定的逐构型计分。重复动作和训练种子不增加独立来源数。<br><a href="ABC-A5-results.md">验收报告</a>　<a href="../results/abc_a5/decision.json">判定数据</a>　<a href="ABC-A5-reproduction.md">复验说明</a></footer>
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
const cohort=[['test','同分布'],['both','联合留出'],['width','加长'],['notch','切槽'],['noise','内部场与成像'],['low','低载'],['blank','空包']]
function textBar(id,series,fmt,highlight,other){let mx=Math.max(...series.map(e=>e[1]),1e-12);bars(id,series.map(([label,x,name])=>[label,x,name===highlight?'teal':name===other?'indigo':'rule',fmt(x)]),mx)}

function signedBars(id,series,scale,good=true){$(id).innerHTML=series.map(([label,value])=>{let w=Math.min(50,50*Math.abs(value)/(scale||1));return '<div class="plotline"><span class="plabel">'+label+'</span><div class="splitbar"><i style="background:var(--'+((value>=0)===good?'teal':'rust')+');width:'+w+'%;left:'+(value>=0?50:50-w)+'%"></i></div><b>'+diff(value)+'</b></div>'}).join('')}
function groupNames(arr){return arr.map((name,i)=>[String(i),name])}
function range(a,n){return '['+f(a.corrected_lo,n)+', '+f(a.corrected_hi,n)+']'}

let branch=2,follow=0,hypothesis=0,turn=-.53,tilt=-.15,inside=false,playing=false,timer
const raw=info.sample,paths=[raw.real,...raw.worlds],size=raw.n
function decodeWorld(s){
 const bytes=Uint8Array.from(atob(s.positions),c=>c.charCodeAt(0))
 return {...s,positions:new Int16Array(bytes.buffer)}
}
const trajectories=paths.map(list=>list.map(decodeWorld))
const programs=['正撞加扭转','反向弯曲加剪切','斜撞加拉伸']
const secondNames=['自然延续','反向制动','追加脉冲']
const command=(id)=>programs[Math.floor(id/3)]+' ＋ '+secondNames[id%3]
function picture(id,object,frame){
 const canvas=$(id),ctx=canvas.getContext("2d"),width=canvas.width,height=canvas.height
 const radiance=ctx.createRadialGradient(350,270,22,400,270,460)
 radiance.addColorStop(0,'#1c4249');radiance.addColorStop(1,'#102a33')
 ctx.fillStyle=radiance;ctx.fillRect(0,0,width,height)
 const sin=Math.sin(turn),cos=Math.cos(turn),a=Math.sin(tilt),c=Math.cos(tilt)
 function project(x,y,z){
   let depth=sin*x+cos*z,vert=c*y-a*depth,Z=a*y+c*depth,k=63/(1+.022*Z)
   return {x:width/2+(cos*x-sin*z)*k,y:height/2+10-vert*k,z:Z,k:k}
 }
 ctx.lineWidth=1.2;ctx.strokeStyle='#92c0c422'
 for(let g=-6;g<=6;g++)for(let side of [0,1]){
   let p=project(...(side?[g,-3.75,-6]:[-6,-3.75,g])),r=project(...(side?[g,-3.75,6]:[6,-3.75,g]))
   ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(r.x,r.y);ctx.stroke()
 }
 const pts=[]
 for(let i=0;i<size;i++){
   let j=(frame*size+i)*3,x=object.positions[j]/2000-1.1,y=object.positions[j+1]/2000,z=object.positions[j+2]/2000
   const core=i<raw.target&&raw.core.includes(i)
   pts.push({...project(x,y,z),core,i})
 }
 let n=0,targetCount=0,live=0,cut=0,red=[]
 for(let i=0;i<raw.edges.length;i++){
   let onset=object.onset[i]
   if(onset===0)continue
   let [s,t]=raw.edges[i],p=pts[s],r=pts[t]
   const t0=frame*4
   if(onset<=t0){n++;if(s<raw.target)targetCount++;if(onset>t0-4){cut++;red.push([p,r])};continue}
   live++
   ctx.strokeStyle=inside&&!p.core&&!r.core?'#b4e2e411':p.core||r.core?'#efcca45b':'#b6ecee46'
   ctx.lineWidth=inside&&(p.core||r.core)?2.15:1.25
   ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(r.x,r.y);ctx.stroke()
 }
 for(let p of [...pts].sort((a,b)=>b.z-a.z)){
   let rad=(p.core?8.3:6.9)*p.k/60
   ctx.globalAlpha=inside&&!p.core ? .18 : 1.
   let color=ctx.createRadialGradient(p.x-rad*.33,p.y-rad*.32,1,p.x,p.y,rad)
   color.addColorStop(0,p.core?'#fff3be':p.i>=raw.target?'#eaeeff':'#cefff9')
   color.addColorStop(.5,p.core?'#efa74e':p.i>=raw.target?'#99a8fc':'#47c9b6')
   color.addColorStop(1,p.core?'#90512a':p.i>=raw.target?'#425baf':'#107163')
   ctx.fillStyle=color;ctx.beginPath();ctx.arc(p.x,p.y,rad,0,2*Math.PI);ctx.fill()
 }
 ctx.globalAlpha=1.;ctx.strokeStyle='#fc7668';ctx.lineWidth=4
 for(let [p,r] of red){ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(r.x,r.y);ctx.stroke()}
 ctx.font='20px system-ui';ctx.fillStyle='#d6eceb'
 ctx.fillText('活键 '+live+'   ·   本帧新断 '+cut,23,height-19)
 return {n,targetCount}
}
function paint(){
 let i=Number($('frame').value),chosen=3*branch+follow,tr=trajectories[0][chosen],pr=trajectories[hypothesis+1][chosen]
 const n=picture('actual',tr,i),m=picture('forecast',pr,i)
 $('predictTitle').textContent=(hypothesis?'强端':'弱端')+'假设 · FT10'
 $('realEvents').textContent='全体断裂 '+n.n+' · 靶体 '+n.targetCount
 $('predEvents').textContent='全体断裂 '+m.n+' · 靶体 '+m.targetCount
 $('clock').textContent='第 '+(4*i)+' / 160 步'
 let err=0
 for(let k=0;k<raw.target;k++){
   const j=(i*size+k)*3
   err+=Math.hypot(...[0,1,2].map(u=>(pr.positions[j+u]-tr.positions[j+u])/2000))
 }
 cards('demoValues',[['当前阶段',i<11?'预加载':i<20?'首动作':i<24?'续段':'末段演化'],['第 44 步弱端后验',pct(raw.weak)],['靶体位置差（展示值）',f(err/raw.target,4)],['动能差（预测减参考）',sign(pr.energy[i]-tr.energy[i],3)]])
 $('demoTip').textContent='固定示例的实际选择为 '+command(raw.choice)+'。当前浏览 '+command(chosen)+'，其终点物理成本 '+f(raw.cost[raw.goal][chosen],5)+'，该任务的九选一最优值 '+f(Math.min(...raw.cost[raw.goal]),5)+'。'
}
function stop(){clearInterval(timer);playing=false;$('play').textContent='播放'}
function jump(i){stop();$('frame').value=i;paint()}
$('play').onclick=()=>{if(playing){stop();return}if(+$('frame').value>=40)$('frame').value=0;playing=true;$('play').textContent='暂停';timer=setInterval(()=>{let i=+$('frame').value;$('frame').value=Math.min(i+1,40);paint();if(i>=39)stop()},118)}
$('frame').oninput=()=>{stop();paint()}
$('toRoot').onclick=()=>jump(11);$('toObserve').onclick=()=>jump(20);$('toEnd').onclick=()=>jump(40)
$('coreView').onclick=()=>{inside=!inside;$('coreView').setAttribute('aria-pressed',inside);paint()}
$('rotate').onclick=()=>{turn+=Math.PI/2;paint()}
for(let id of ['actual','forecast']){
 let anchor=null
 $(id).onpointerdown=e=>{anchor=[e.clientX,e.clientY];$(id).setPointerCapture(e.pointerId)}
 $(id).onpointermove=e=>{if(!anchor)return;turn+=(e.clientX-anchor[0])/130;tilt=Math.max(-1.22,Math.min(1.22,tilt+(e.clientY-anchor[1])/150));anchor=[e.clientX,e.clientY];paint()}
 $(id).onlostpointercapture=()=>{anchor=null}
 $(id).style.touchAction='none'
}
choose('program',groupNames(programs),String(branch),v=>{branch=+v;paint()})
choose('follow',groupNames(secondNames),String(follow),v=>{follow=+v;paint()})
choose('hypothesis',groupNames(['弱端假设','强端假设']),String(hypothesis),v=>{hypothesis=+v;paint()})
paint()

const J=info.joint, X=info.effects, studies={a:D,j:J}, short={a:'A5 单状态',j:'A5 × C5 双假设'}
const ids={a:'roll',j:'joint'}, ctrl={a:['direct','open'],j:['roll','explicit']}
const armNames={joint:'联合滚动',roll:'A5 单状态滚动',open:'A5 提前选完',direct:'主线直接选优',explicit:'同证据显式加权',joint_open:'联合提前选完',joint_muted:'联合屏蔽反馈',joint_wrong:'联合错配反馈',muted:'A5 屏蔽反馈',wrong:'A5 错配反馈',prior_mix:'弱强等权',flip:'错配后验',fixed:'逐目标固定',reset:'丢弃预载',prior:'固定先验滚动',swap:'同外观交换',weak:'只用弱端',strong:'只用强端',classify:'弱强二选一'}
const caseNames=Object.fromEntries(cohort),names={point:'主线估计',prior:'固定先验',swap:'同外观交换',reset:'丢弃预载',weak:'弱端假设',strong:'强端假设'}
const metrics={x:'末帧位置误差',v:'末帧速度误差',live:'存活位错误率',impulse:'冲量误差',kinetic:'动能误差',shape:'形变特征误差'}
const prices={total:'总成本',track:'目标偏差',damage:'断裂成本',side:'其余模态成本',fraction:'新增断裂率',regret:'距同库最优',success:'任务成功率',hit:'选中最低成本比例'}
const actionRows=[['strike','正撞'],['bend','弯曲'],['twist','扭转'],['cycle','正反加载'],['oblique','斜撞'],['shear','剪切']]
const actionLabel=id=>actionRows[Math.floor(id/3)][1]+' ＋ '+secondNames[id%3]
const taskNames=['轴向运输','弯曲速度','扭转位移','轴向压缩','端面剪切']
const notes={test:'256 个同分布家族，靶体为 6 × 5 × 5。',both:'256 个联合留出家族，靶体为 8 × 6 × 5，同时改变内部场、成像与速度。',width:'128 个家族，单独将长度改到 8 个格点。',notch:'128 个家族，反演后按公开信息移除外壳局部，内部与边编号沿用。',noise:'128 个家族，内部场、成像与预载速度出现偏移。',low:'64 个低载家族，弱强证据有限。',blank:'64 个空观测家族，C5 按两端等权回退。'}
let study='j',panel='test',field='x',motion='unseen',price='total'
const show=(v,mode)=>['success','fraction','hit','live'].includes(mode)?pct(v):f(v,6)
function judge(){
 let src=studies[study],world=[],plan=[]
 let tag=(yes)=>'<span class="result '+(yes?'pass':'')+'">'+(yes?'通过':'未过')+'</span>'
 for(let split of ['test','both']){
   let p=src.panels[split],t=p.table
   for(let k of ['prior','swap']){
     let v=p.physics.tests['unseen_'+k]
     world.push([caseNames[split],names[k],f(p.physics.unseen.point.x),f(p.physics.unseen[k].x),diff(v.relative),range(v,6),v.lower_seeds+'/8',tag(src.transfer[split+'_'+k])])
   }
   for(let k of ctrl[study]){
     let v=p.contrasts[k]
     plan.push([caseNames[split],armNames[k],f(t[ids[study]].total,6),f(t[k].total,6),diff(v.relative),pct(v.share),range(v,6),v.lower_seeds+'/8',tag(src.checks[split+'_'+k])])
   }
 }
 function count(obj){return Object.values(obj).filter(Boolean).length+' / '+Object.keys(obj).length}
 $('principle').textContent=study==='j'?'A5 用同一份主线估计分别模拟弱端和强端，按 C5 给出的概率加权。联合阶段沿用两个分支各 8 份权重。':'A5 只用一份主线估计。该试验与联合试验采用独立的家族，两项研究都在自身面板内做配对。'
 $('worldGate').textContent=count(src.transfer)+'　'+(src.transfer_pass?'通过':'未通过')
 $('planGate').textContent=count(src.checks)+'　'+(src.accepted?'通过':'未通过')
 table('worldScore',['面板','对照','估计误差','对照误差','相对变化','误差差值区间','改善种子','判定'],world)
 table('planScore',['面板','对照','实际成本','对照成本','相对变化','收回比例','成本差值区间','改善种子','判定'],plan)
}
function full(){
 const p=studies[study].panels[panel],b=p.table,k=ids[study],a=b[k],base=ctrl[study][0],j=study==='j'
 const z=X[study].panels[panel][j?'mixed_update':'single_update'],u=j?'joint_open':'open',op=b[u]
 $('groupTitle').textContent=short[study]+'　·　'+caseNames[panel]
 const pc=p.contrasts[base].relative,pv=p.physics.tests.unseen_prior.relative
 cards('headline',[['位置误差对先验 · 斜撞与剪切',diff(pv),pv<0?'down':'up'],['总成本对'+armNames[base],diff(pc),pc<0?'down':'up'],['实际任务成功率',pct(a.success)],['动作库可达率',pct(a.feasible)]])
 $('panelNote').textContent=notes[panel]+(panel==='test'||panel==='both'?' 该面板参与正式验收。':' 这一组用于诊断。')+' 每份内核 20 个目标。成功需目标偏差不超过 0.24 且累计新增断裂比例不超过 5%。'
 let phys=motion==='unseen'?p.physics.unseen:motion==='all'?p.physics.table:p.physics.by_action[motion]
 let pairs=Object.keys(names).filter(l=>l in phys).map(l=>[names[l],phys[l][field],l])
 textBar('errors',pairs,v=>show(v,field),'point','prior')
 const m=phys.point[field],n=phys.prior[field]
 $('errorNote').textContent=metrics[field]+'越低越好。主线估计比先验'+(n>0?'相对变化 '+diff(m/n-1):'的绝对变化为 '+sign(m-n,6))+'。'+(field==='live'?'统计包括初始缺键和后续断裂。':'各状态均施加相同的动作。')
 let active=j?['joint','roll','explicit','prior_mix','joint_open','joint_muted','joint_wrong','flip','direct']:['roll','direct','open','muted','wrong','fixed','prior','swap']
 const names2=active.map(l=>[armNames[l],b[l][price],l])
 if(price==='total')names2.push(['同库逐例下界',a.best,'floor'])
 textBar('valueBars',names2,v=>show(v,price),k,base)
 $('costCaption').textContent=prices[price]+(['success','hit'].includes(price)?'越高越好。':'越低越好。')+' 只允许 12 条拟合程序的成本下界为 '+f(a.old_best)+'，扩至 18 条后为 '+f(a.best)+'。'
 table('prices',['策略','总成本','目标偏差','断裂成本','其他成本','成功率','命中最低成本'],Object.keys(armNames).filter(l=>l in b).map(l=>[armNames[l],...['total','track','damage','side','success','hit'].map(me=>show(b[l][me],me))]))
 const tight=z.matrix[2][0]+z.matrix[2][1]+z.matrix[0][1]
 let rel=a.total/op.total-1
 cards('moves',[['改变续段',pct(z.share_changed)],['改选中减小输入',z.changed?pct(tight/z.changed):'无改选'],['总成本对提前选完',diff(rel),rel<0?'down':'up'],['变好 / 变差的家族',z.family_better+' / '+z.family_worse]])
 table('transitions',['从 / 到','延续','制动','追加'],z.matrix.map((v,i)=>[['延续','制动','追加'][i],...v.map((t,j)=>i===j?'<strong>'+t+'</strong>':t)]))
 const labels=['运输','弯曲','扭转','压缩','剪切']
 let values=['axial','bending','twisting','compression','shear'].map((key,i)=>[labels[i],z.by_goal[key].mean])
 const limit=Math.max(...values.map(r=>Math.abs(r[1])),.000001)
 signedBars('modes',values,limit,false)
 for(let [i,el] of Array.from($('modes').querySelectorAll('b')).entries())el.textContent=sign(values[i][1],5)
 const r=z.breakdown
 $('verdict').textContent='同一首段下改选 '+z.changed.toLocaleString('zh-CN')+' 次。重选后目标偏差 '+sign(r.track,6)+'，断裂成本 '+sign(r.damage,6)+'，其余模态 '+sign(r.side,6)+'。合计 '+sign(r.total,6)+'。'+(z.total.level?'事后配对 95% 区间 '+range(z.total,6)+'。':'')
}
choose('motion',[['unseen','斜撞和剪切'],['all','全部程序'],...actionRows],motion,v=>{motion=v;full()})
choose('field',Object.entries(metrics),field,v=>{field=v;full()})
choose('price',Object.entries(prices),price,v=>{price=v;full()})
options('study',[['j',short.j],['a',short.a]],study,v=>{study=v;judge();full()})
options('panel',cohort,panel,v=>{panel=v;full()})
judge();full()

let ex='test',variant=0,task=0,amplitude=0,weight=0
function caseDetail(){
 let row=J.demo[ex],g=4*task+2*amplitude+weight,C=row.truth_cost[variant][g]
 const selected=id=>row.order[id][variant][g]
 let chosen=selected('joint'),best=Math.min(...C),win=C.indexOf(best)
 cards('best',[['弱端概率',pct(row.probability[variant])],['联合选中成本',f(C[chosen],5)],['最低成本',f(best,5),'down'],['仍可避免',f(C[chosen]-best,5)]])
 function box(i){
   let goal=C[i]===best,current=i===chosen
   return '<span style="display:inline-block;padding:3px 6px;text-align:center;border-radius:5px;color:'+(goal||current?'white':'inherit')+';background:'+(current?'#0b7667':goal?'#545fb1':'#f3f5f3')+'">'+(goal&&current?'◆ ':'')+f(C[i],5)+'</span>'
 }
 table('choices',['首动作',...secondNames],actionRows.map((e,i)=>[e[1],box(i*3),box(i*3+1),box(i*3+2)]))
 $('recommend').textContent='A5 单状态选择 '+actionLabel(selected('roll'))+'，联合方案提前决定 '+actionLabel(selected('joint_open'))+'，收到第 80 步的读数后'+(chosen===selected('joint_open')?'维持原决定。':'改为 '+actionLabel(chosen)+'。')+' 同库最优为 '+actionLabel(win)+'。'
}
choose('exPanel',cohort.filter(e=>e[0] in J.demo),ex,v=>{ex=v;caseDetail()})
choose('exVariant',groupNames(['第一份','第二份']),'0',v=>{variant=+v;caseDetail()})
choose('exTask',groupNames(taskNames),'0',v=>{task=+v;caseDetail()})
choose('exSize',groupNames(['0.55','1.15']),'0',v=>{amplitude=+v;caseDetail()})
choose('exWeight',groupNames(['0.10','0.40']),'0',v=>{weight=+v;caseDetail()})
caseDetail()
const ck=info.checks,novel=ck.panels.novel,stat=novel.means,res=ck.panels.mesh.means
cards('cold',[['串行与枚举一致',ck.serial.toLocaleString('zh-CN')+' 次','down'],['最大响应差',ck.max_gap.toExponential(2)],['位置误差相对先验',diff(novel.contrasts.point_x_prior_x.relative),'down'],['按反馈改选的比例',pct(stat.read_change)]])
table('coldFull',['独立诊断','模型','对照','相对变化','均值差 95% 区间'],[['末位置对先验','point_x','prior_x'],['末位置对交换','point_x','swap_x'],['指定目标对提前选完','total','start'],['全目标对直接选优','allcost','point_cost']].map(([name,a,b])=>{let c=novel.contrasts[a+'_'+b];return [name,f(stat[a],6),f(stat[b],6),diff(c.relative),range(c,6)]}))
table('mesh',['网格检查','末位置或位移差','末速度差'],[['粗网格对参考',f(res.x6,6),f(res.v6,6)],['细网格对参考',f(res.x7,6),f(res.v7,6)],['参考自身跨网格',f(res.true_step_x,6),f(res.true_step_v,6)],['模型自身跨网格',f(res.pred_step_x,6),f(res.pred_step_v,6)]])

</script>
</html>
'''

def build():
    info={"data":json.loads((DATA/"decision.json").read_text(encoding="utf8"))}
    def read(path):
        return json.loads((DATA.parent/path).read_text(encoding="utf8"))
    info["joint"]=read("abc_ac5/decision.json")
    info["checks"]=read("abc_ac5_checks/summary.json")
    info["effects"]=read("abc_ac5_delivery/feedback.json")
    with gzip.open(DATA.parent/"abc_ac5_checks/supp05/records/j-probeqa/novel_101.json.gz","rt",encoding="utf8") as f:
        raw=json.load(f)["result"]["checks"][0]["demo"]
    def trace(v):
        x=np.asarray(v["x"])
        assert x.shape==(41,186,3) and np.abs(x).max()<16
        t=np.rint(x*2000).astype("<i2")
        assert np.abs(x-t.astype(np.float64)/2000).max()<.00025000001
        assert len(v["onset"])==len(raw["edges"]) and len(v["energy"])==len(x)
        return dict(positions=base64.b64encode(t.tobytes()).decode("ascii"),onset=v["onset"],energy=v["energy"])
    observed=raw.pop("observed")
    chosen=raw["real"][raw["choice"]]
    assert observed["onset"]==chosen["onset"] and np.allclose(observed["x"],chosen["x"],atol=2.e-6,rtol=0.)
    raw["n"]=186
    assert raw["target"]==150 and max(max(e) for e in raw["edges"])<186
    raw["core"]=[x*25+y*5+z for x in range(1,5) for y in range(1,4) for z in range(1,4)]
    raw["real"]=[trace(t) for t in raw["real"]]
    raw["worlds"]=[[trace(t) for t in seq] for seq in raw["worlds"]]
    info["sample"]=raw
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
