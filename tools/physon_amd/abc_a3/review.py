"""Rebuild the offline results page from the locked per-case analysis."""
import argparse,json,csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/"results/abc_a3"
HTML=ROOT/"docs/ABC-A3-review.html"
TEMPLATE=r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>目标规划与探测闭环 · Physon</title>
<style>
:root{color-scheme:light;--paper:#f4f4ef;--ink:#162e32;--dim:#496267;--rule:#cdd8d3;--teal:#096c64;--rust:#aa4025;--tile:white;--bay:#dceae5;--indigo:#4a60a3}
*{box-sizing:border-box}body{margin:0;font:15px/1.65 "Segoe UI","Microsoft YaHei",system-ui,sans-serif;background:var(--paper);color:var(--ink);font-variant-numeric:tabular-nums}main{max-width:1110px;margin:auto;padding:30px 36px 48px}header{border-bottom:1px solid var(--rule);display:flex;gap:12px;flex-wrap:wrap;justify-content:space-between;padding:0 0 16px}small,.meta,.desc{color:var(--dim);font-size:13px}.meta{letter-spacing:.08em;font-weight:600}h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,4vw,42px);line-height:1.3;letter-spacing:-.03em;margin:22px 0 10px}h2{font-size:20px;line-height:1.5;margin-bottom:9px}h3{font-size:15px}p{max-width:78ch;line-height:1.8}section{margin-top:21px;padding:24px;background:var(--tile);border:1px solid var(--rule);border-radius:14px}.row,.options{display:flex;flex-wrap:wrap;gap:8px;align-items:center}.row{justify-content:space-between;gap:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(195px,100%),1fr));gap:14px;margin-top:19px}.grid>div{min-width:0}.big{font-size:clamp(23px,3.5vw,32px);font-weight:650;letter-spacing:-.025em;line-height:1.4}.muted{color:var(--dim)}.up{color:var(--rust)}.down{color:var(--teal)}button,select{font:inherit;min-height:38px;color:var(--ink);background:var(--tile);border:1px solid var(--rule);padding:6px 14px;border-radius:8px;cursor:pointer}select{max-width:100%}button:hover{background:var(--bay)}button[aria-pressed=true]{background:var(--teal);border-color:var(--teal);color:#fff}input{accent-color:var(--teal)}.bars{margin:17px 0 8px}.bar{display:grid;grid-template-columns:158px 1fr 108px;align-items:center;gap:13px;padding:6px 0}.bar b{font-weight:600;text-align:right}.track{width:100%;background:var(--paper);height:13px;border-radius:4px}.fill{height:100%;background:var(--teal);border-radius:4px}.tag{color:var(--teal);font-size:13px;font-weight:650}a{color:var(--teal);text-underline-offset:3px}.tip{background:var(--bay);font-size:14px;padding:12px 16px;border-radius:8px;margin:15px 0 0}.tables{overflow:auto;margin-top:15px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid var(--rule)}th:first-child,td:first-child{text-align:left}th{font-weight:600;color:var(--dim)}footer{margin-top:24px;color:var(--dim);font-size:13px;line-height:1.85}label{color:var(--dim)}canvas{display:block;max-width:100%}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--indigo);outline-offset:2px}
@media(max-width:680px){main{padding:16px 12px 28px}section{padding:14px}h2{font-size:18px}.bar{grid-template-columns:1fr auto;gap:4px 8px;font-size:14px;padding:7px 0}.track{grid-column:1/-1;grid-row:2;height:9px}.bar b{grid-row:1;grid-column:2}.options{gap:6px}button,select{font-size:14px;padding:6px 10px;min-height:42px}.grid{grid-template-columns:1fr 1fr}p{font-size:14px}}
.spread{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:18px 0}.focus{border-left:4px solid var(--teal);padding:10px 15px;background:var(--bay);border-radius:4px;margin:16px 0}.focus strong{font-size:18px}svg{display:block;max-width:100%;width:100%;height:auto;overflow:visible}.result{display:inline-block;padding:3px 10px;border-radius:12px;background:#f6e8df;color:#8a391f;font-size:13px;font-weight:650}.pass{color:var(--teal);background:var(--bay)}.modes{border-bottom:1px solid var(--rule);padding-bottom:12px;margin-bottom:16px}.grid>div{padding:10px;background:#f5f7f4;border-radius:8px}.options{margin:12px 0}.tile{padding:12px;border:1px solid var(--rule);border-radius:9px}.legend{font-size:13px;display:flex;gap:10px;flex-wrap:wrap;color:var(--dim)}.hint{font-size:13px;color:var(--dim);margin:6px 0}input[type=range]{width:100%;max-width:430px}.tabs{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}.tabs a{border:1px solid var(--teal);border-radius:8px;padding:7px 14px;text-decoration:none}.tabs a:hover{background:var(--bay)}.bars{font-size:14px}.mt{margin-top:17px}.grid .big{font-size:clamp(22px,2.9vw,30px)}.swatches{display:grid;grid-template-columns:repeat(4,1fr);gap:5px;margin:10px 0}.swatches>div{border-radius:6px;padding:7px 1px;text-align:center}section{scroll-margin-top:12px}small{display:inline-block}@media(max-width:760px){.spread{grid-template-columns:1fr}.bar{grid-template-columns:1fr auto;gap:4px 8px}.track{grid-column:1/-1;grid-row:2}.bar b{grid-row:1;grid-column:2}}@media(max-width:400px){.grid{gap:6px}.grid .big{font-size:19px}.grid>div{padding:7px}header{gap:2px}.options{gap:5px}button,select{font-size:13px;padding:6px 8px}}
.spread>*{min-width:0}.spread .tables{max-width:100%}.tile svg{min-width:0;max-width:100%}.row>*{min-width:0;max-width:100%}
</style>
<main>
<header><span class="meta">PHYSON　/　A3　·　2026.12.27</span><span class="desc">全 Transformer　·　独立确认</span></header>
<h1>读到第一条反力之后</h1>
<p>在同一块试件上先后探测两次，保留不可逆变化，再按指定目标选正式动作。所有表格按独立物理执行结果计分。</p>
<div class="tabs"><a href="#loop">闭环验收</a><a href="#specimen">逐次执行</a><a href="#board">大板规划</a><a href="ABC-AC3-results.md">联合报告 ↗</a></div>
<div class="focus"><span class="result pass">A3 大板通过</span>　四选一后悔值下降 43.52%，总损失下降 1.46%。<br><span class="result">A3 × C3 未过</span>　同分布有探测收益，临场换位置没有显示稳定的额外收益。</div>
<section id="loop"><div class="row"><h2>相同预算，第二个位置怎么定？</h2><span class="meta">A3 × C3</span></div>
<div class="options modes" id="jointPanel"></div><div id="jointCards" class="grid"></div>
<div class="row mt"><label>显示指标　<select id="jm"></select></label><span class="desc">青色为主动方案，蓝色为锁定的强对照</span></div>
<div id="jointBars" class="bars"></div><div id="ci" class="tip"></div><div id="jointTable" class="tables"></div>
<p class="hint">不测、单探测、双探测均计入实际代价。随机按 30 对的精确期望计。成功率、命中率越高越好，成本和误差越低越好。</p>
</section>
<section><h2>第二次位置改变，正式动作跟着变了吗？</h2>
<div class="spread"><div class="tile"><div class="tag">从提前选完到读反馈再选</div>
<div class="bars" id="conversion"></div><p id="conditional" class="hint"></p></div><div><div class="tag">与完全不测的总成本差</div>
<div id="costTable" class="tables"></div></div></div>
<p class="tip" id="costReason"></p>
<label for="price" class="mt">探索性计算　探测正功与磨损的收费倍数　<b id="factor"></b></label><br><input id="price" type="range" min="0" max="32" value="16">
<p id="sensitivity"></p><p class="hint">保持所有物理结果、探测位置和正式动作不变，只重算显式探测成本。原判定始终使用 1 倍。</p></section>
<section id="specimen"><div class="row"><h2>还原一次先探测、再执行的决策</h2><div id="demoPanel" class="options"></div></div>
<p>每个面板固定取第 0 块材料、种子 101。下方调整目标即可查看同一块材料经过不同探测路径和正式动作的真实结果。</p>
<div class="row mt"><label>目标区域　<select id="zone"></select></label><label>期望反力　<select id="force"></select></label><label>加载上限　<select id="limit"></select></label></div>
<div class="spread"><div class="tile">
<div class="tag">01　测量与卸载</div><div id="position" class="swatches"></div>
<div id="probeChoice" class="hint"></div><div class="legend" id="gaugeKey"></div>
<svg id="gauge" viewBox="0 0 387 195" aria-label="两次探测的反力记录"></svg><p class="hint">横轴为有序采样点，纵轴为真实带噪读数。</p></div>
<div class="tile"><div class="tag">02　根据读数更新估计</div>
<div id="material" class="tables"></div><p class="hint">刚度按 4、临界值按 0.08 归一化。真实值只供复核。</p>
<div class="tag mt">03　执行正式动作</div><div class="tip" id="terminal"></div></div></div>
<div class="row"><h3>同一路径后，比较预算内全部正式动作</h3><label>排序　<select id="ordering"></select></label></div>
<div id="choices" class="tables"></div>
<p class="hint">按预测响应选动作。选完后再读取真实后果，并给两列都加上这条路径的实测探测成本。该项对所有候选相同。已排除超预算的动作。</p>
</section>
<section><div class="row"><h2>为什么相同读数可能需要不同动作？</h2><span class="meta">64 对物理试件</span></div>
<p>让每对试件仅在隐藏强度上不同。全部探测信息相同，模型给出相同动作。真实最优动作却会随隐藏状态变化。</p>
<div id="twins" class="grid"></div><p class="tip">仅在这些等概率配对和已选路径中，共用同一个正式动作存在不可避免的额外代价。该下界并非一般材料系统的普遍限制。</p></section>
<section id="board"><div class="row"><h2>40 × 40 大板的四选一规划</h2><span class="result pass">A3 主验收通过</span></div>
<p>使用冻结的 A2 全 Transformer 推演，目标排序器在左左、左右、右左、右右四种等冲量序列中选择。大板规划独立计分，联合任务沿用决策流程，在另一种网格和控制上验证。</p>
<div class="options" id="plate"></div><div class="row modes"><div id="prefix" class="options"></div><label>指标　<select id="am"></select></label></div>
<div class="grid" id="boardCards"></div><div class="bars" id="boardBars"></div>
<div id="boardNote" class="tip"></div><div class="tables" id="boardTable"></div>
<p class="hint">后悔值是所选动作的实际代价减去本例可执行的最小代价。运动达标要求单独的运动误差不超过 0.25。选到最优不保证达到目标。</p></section>
<section><h2>大板单例，改变目标和损伤权重</h2>
<p>同分布第 0 块材料，种子 101。每个候选与对应无脉冲轨迹比较。排序器输出仅用于相对排序。</p>
<div class="row mt"><label>起点　<select id="originA"></select></label><label>早期 → 晚期　<select id="lr"></select></label><label>晚期强度　<select id="mag"></select></label><label>附带损伤　<select id="fee"></select></label></div>
<div class="tables" id="realA"></div><p class="tip" id="explainA"></p>
</section>
<footer>来源为本分支锁定的逐构型计分。重复动作和训练种子不增加独立来源数。<br><a href="ABC-A3-results.md">验收报告</a>　<a href="../results/abc_a3/decision.json">判定数据</a>　<a href="ABC-A3-reproduction.md">复验说明</a></footer>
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
const cohort=[['test','同分布'],['both','结构与规律'],['place','新结构'],['width','新规律'],['low','读数加噪']]
function textBar(id,series,fmt,highlight,other){let mx=Math.max(...series.map(e=>e[1]),1e-12);bars(id,series.map(([label,x,name])=>[label,x,name===highlight?'teal':name===other?'indigo':'rule',fmt(x)]),mx)}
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
const J=info.joint, effects=info.effects
const jMethods=[['none','无探测'],['one','一次探测'],['random','随机两次'],['fixed','通用固定对'],['per_goal','每目标固定对'],['pre','提前选完'],['material','仅以材料选点'],['active','目标与反馈选点'],['silent','同路径遮蔽'],['wrong','同路径换读数']]
let panel='test',jm='total',demo='test',zone=0,force=1,limit=1,ordering='command'
function joint(){
 const data=J.panels[panel],t=data.table,main=data.main,e=effects[panel],a=t.active
 const type=jm==='success'||jm==='hit'
 cards('jointCards',[['相对零探测',diff(data.none.change),data.none.change<0?'down':'up'],['相对每目标固定',diff(main.change),main.change<0?'down':'up'],['相对提前选完',diff(data.feedback.change)],['主动成功率',pct(a.success)]])
 textBar('jointBars',jMethods.map(([k,v])=>[v,t[k][jm],k]),x=>type?pct(x):f(x,6),'active','per_goal')
 $('ci').textContent='总成本减每目标固定对为 '+sign(main.delta,6)+'，配对 98.75% 区间 ['+f(main.corrected_lo,6)+', '+f(main.corrected_hi,6)+']。 '+main.lower_seeds+' / 8 个种子改善。'+(['test','both'].includes(panel)?'列入主验收。':'只作诊断。')
 table('jointTable',['策略','总成本','跟踪','断裂损失','探测代价','成功率','动作后悔值'],jMethods.map(([k,n])=>[n,f(t[k].total,6),f(t[k].track),f(t[k].frac),f(t[k].probe),pct(t[k].success),f(t[k].action_regret)]))
 bars('conversion',[['第二次位置不同',a.switch,'indigo',pct(a.switch)],['最终动作不同',a.vs_pre_action,'teal',pct(a.vs_pre_action)]],.4)
 $('conditional').textContent='在改变了第二位置的任务中，'+pct(e.conversion)+' 的正式动作也发生了变化。相同首探、相同权重、相同探测预算。'
 table('costTable',['变化来源','对总成本的影响'],[['显式探测成本',sign(e.measurement.delta,6)],['同动作下的材料变化',sign(e.physical.delta,6)],['读数改变动作',sign(e.reading.delta,6)],['合计',sign(data.none.delta,6)]])
 $('costReason').textContent='屏蔽读数组保留相同的测量历史和试件变化，按零探测估计选正式动作。恢复读数使其总代价变化 '+sign(e.reading.delta,6)+'。'+(e.reading.lo!==undefined?'描述性 95% 区间 ['+f(e.reading.lo,6)+', '+f(e.reading.hi,6)+']。':'')
 sensitivity()
}
function sensitivity(){
 let x=Number($('price').value)/16,a=J.panels[panel].table
 let cost=a.active.total+(x-1)*a.active.probe
 $('factor').textContent=f(x,2)+' 倍'
 $('sensitivity').textContent='主动方案 '+f(cost,6)+'，完全不测 '+f(a.none.total,6)+'，相对变化 '+diff(cost/a.none.total-1)+'。'
}
function specimen(){
 let x=J.examples[demo],i=(zone*3+force)*2+limit,goal=info.goals[i],a=x.outcome.active,chosen=a.action[i],p=x.pair[i],pre=x.pre[i],pair=info.paths[p],actual=x.reference[i],pred=x.forecast[i]
 const amp=[.026,.041,.058,.076],title=q=>zoneNames[Math.floor(q/4)]+' · '+f(amp[q%4],3)
 $('position').innerHTML=[0,1,2,3].map(j=>'<div style="background:'+(zone===j?'#146961':'#e8eeed')+';color:'+(zone===j?'white':'#244b4b')+'">'+zoneNames[j]+(zone===j?' ✓':'')+'</div>').join('')
 $('probeChoice').textContent='提前选完为 '+pathName(pre)+'，实测为 '+pathName(p)+'。'+(p===pre?'第二位置未变。':'第二位置已改变。')
 $('gaugeKey').innerHTML='<strong class="down">第一次 · '+zoneNames[pair[0]]+'</strong><strong style="color:var(--indigo)">第二次 · '+zoneNames[pair[1]]+'</strong>'
 gauge('gauge',x.reading[i],p)
 table('material',['区域','刚度估计','真实刚度','阈值估计','真实阈值'],[0,1,2,3].map(j=>[zoneNames[j],...[0,1].flatMap(v=>[f(x.estimate[i][j][v],3),f(x.material[i][j][v],3)])]))
 $('terminal').textContent=title(chosen)+'。目标后期反力 '+f(goal[1],2)+'，实际 '+f(a.late[i],4)+'。总成本 '+f(a.total[i],5)+'，'+(a.success[i]?'任务成功。':'未满足全部成功条件。')
 function loss(row){
   let [early,late,local]=row[zone],other=row.reduce((s,q)=>s+q[2],0)-local
   return .2*Math.abs(early-.26*goal[1])/.07+.6*Math.abs(late-goal[1])/.24+.2*(other+.35*local)/6+a.probe[i]
 }
 let list=Array.from({length:16},(_,j)=>({j,forecast:loss(pred[j]),real:loss(actual[j])})).filter(v=>v.j%4<=goal[2])
 let best=Math.min(...list.map(v=>v.real)),most=Math.min(...list.map(v=>v.forecast))
 if(ordering!=='command')list.sort((l,r)=>l[ordering]-r[ordering])
 let result=list.find(v=>v.j===chosen)
 if(Math.abs(result.real-a.total[i])>1e-5||Math.abs(result.forecast-most)>1e-5)throw Error('inconsistent recorded action')
 table('choices',['正式加载','预测代价','实际代价','实际晚期反力','新增断键','判定'],list.map(v=>[title(v.j),f(v.forecast),f(v.real),f(actual[v.j][zone][1]),actual[v.j].reduce((s,q)=>s+q[2],0),(v.j===chosen?'模型选中 ':'')+(Math.abs(v.real-best)<1e-7?'实际最优':'')]))
}
function twins(){
 let t=J.diagnostic.twins,mean=key=>t.paths.reduce((s,q)=>s+q[key],0)/t.paths.length
 cards('twins',[['每对模型决策相同',t.identical_action?'100%':'否'],['真实最优动作不同',pct(mean('choice_change'))],['同动作平均损失差',f(mean('hidden_effect'))],['共同动作损失下界',f(mean('oracle_gap'))]])
}
options('jointPanel',cohort,panel,v=>{panel=v;joint()})
choose('jm',[['total','实际总成本'],['success','任务成功率'],['track','跟踪损失'],['frac','断裂代价'],['probe','探测代价'],['regret','全路径后悔值'],['action_regret','同路径动作后悔值'],['hit','同路径动作命中率']],jm,v=>{jm=v;joint()})
$('price').oninput=sensitivity
options('demoPanel',cohort.slice(0,2),demo,v=>{demo=v;specimen()})
const numbered=arr=>arr.map((v,i)=>[String(i),v])
choose('zone',numbered(zoneNames.slice(0,4)),String(zone),v=>{zone=+v;specimen()})
choose('force',numbered(['0.14','0.23','0.32']),String(force),v=>{force=+v;specimen()})
choose('limit',numbered(['0.058','0.076']),String(limit),v=>{limit=+v;specimen()})
choose('ordering',[['command','动作位置'],['real','真实代价'],['forecast','预测代价']],ordering,v=>{ordering=v;specimen()})
joint();specimen();twins()

let plate='test',at='all',am='regret',start=0,lr=0,mag=0,fee=0
const names=[['random','均匀随机'],['fixed','固定序列'],['elastic','弹性图'],['ft2','FT2'],['blind','无预测排序'],['a2','A2 直接选优'],['rank','A3 学习排序']]
function board(){
 let y=D.panels[plate][at],t=y.table,a=t.rank,b=t.ft2,c=y.main
 cards('boardCards',[['后悔值变化',diff(c.change),c.change<0?'down':'up'],['总损失变化',diff(a.total/b.total-1)],['最优序列命中',pct(a.hit)],['动作库不可达',pct(a.unreachable)]])
 const ratio=am==='hit'||am==='achieved'
 textBar('boardBars',names.map(([k,n])=>[n,t[k][am],k]),v=>ratio?pct(v):f(v,am==='collateral'?2:6),'rank','ft2')
 $('boardNote').textContent='后悔值差 '+sign(c.delta,6)+'，配对 95% 区间 ['+f(c.lo,6)+', '+f(c.hi,6)+']。'+c.lower_seeds+' / 8 个种子改善。'+(plate==='low'?'低载下本动作库没有任何达标方案。':'')
 table('boardTable',['方法','后悔值','总损失','最优命中','运动达标','附带断键'],names.map(([k,n])=>[n,f(t[k].regret,6),f(t[k].total,6),pct(t[k].hit),pct(t[k].achieved),f(t[k].collateral,2)]))
}
function showA(){
 let x=D.sample,i=(lr*3+mag)*2+fee,[e,l,z,p]=x.goals[i],labels=['左左','左右','右左','右右'],r=x.actual[start],pred=x.forecasts.rank[start][i]
 function outcome(v){
   let track=0
   for(let j=0;j<2;j++)track+=.25*(Math.abs(v[j]-(j===e?.013:.001))/.014+Math.abs(v[j+2]-(j===l?z:.01))/.04)
   return {loss:track+v[4+l]*p/64,track}
 }
 let trueY=r.map(outcome),real=trueY.map(v=>v.loss)
 function argmin(q){return q.indexOf(Math.min(...q))}
 let a=argmin(pred),b=argmin(real)
 table('realA',['动作','排序分','实际代价','运动误差','附带断键','判定'],labels.map((v,k)=>[v,f(pred[k],4),f(real[k],4),f(trueY[k].track,4),r[k][4+l],(k===a?'模型选中 ':'')+(k===b?'实际最优':'')]))
 $('explainA').textContent='A3 选择'+labels[a]+'，实际最优为'+labels[b]+'。本任务后悔值 '+f(real[a]-real[b],6)+'。'+(trueY[a].track<=.25?'运动达标。':'运动未达标。')
}
options('plate',[['test','同分布'],['place','位置与间隔'],['width','脉宽与节奏'],['low','低载']],plate,v=>{plate=v;board()})
options('prefix',[['all','合并起点'],['19','第 19 帧'],['32','第 32 帧']],at,v=>{at=v;board()})
choose('am',[['regret','后悔值'],['total','实际总损失'],['track','运动误差'],['collateral','附带断键'],['hit','最优命中率'],['achieved','运动达标率']],am,v=>{am=v;board()})
choose('originA',numbered(['第 19 帧','第 32 帧']),'0',v=>{start=+v;showA()})
choose('lr',numbered(['左 → 左','左 → 右','右 → 左','右 → 右']),'0',v=>{lr=+v;showA()})
choose('mag',numbered(['0.015','0.040','0.080']),'0',v=>{mag=+v;showA()})
choose('fee',numbered(['0.05','0.30']),'0',v=>{fee=+v;showA()})
board();showA()
</script>
</html>
'''

def build():
    info={"data":json.loads((DATA/"decision.json").read_text(encoding="utf8"))}
    other=DATA.parent/"abc_ac3"
    cfg=json.loads((other/"records/lock.json").read_text(encoding="utf8"))["settings"]
    info.update(joint=json.loads((other/"decision.json").read_text(encoding="utf8")),paths=cfg["paths"],goals=cfg["goals"])
    info["effects"]=json.loads((DATA.parent/"abc_ac3_delivery"/"effects.json").read_text(encoding="utf8"))["panels"]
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
