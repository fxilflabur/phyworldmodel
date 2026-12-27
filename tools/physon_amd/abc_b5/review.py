"""Rebuild the offline results page from the locked per-case analysis."""
import argparse,json,csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/"results/abc_b5"
HTML=ROOT/"docs/ABC-B5-review.html"
TEMPLATE=r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>在线修正漏断与真实支撑 · Physon</title>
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
<header><span class="meta">PHYSON　/　B5　·　2026.12.27 UTC</span><span class="desc">全 Transformer　·　独立确认</span></header>
<h1>少传了错误的力，运动更准了吗？</h1>
<p>同一块板在相同的起点自主推进 32 帧。B5 时间 Transformer 只能读到当前及过去的模型状态。所有真实事件与物性留在计分端。</p>
<div class="focus"><span class="result">B5 未通过</span>　相对 B3，漏断减少 0.78%，错误传力减少 0.98%，末帧速度误差上升 0.16%。保留原模型。</div>
<section><div class="row"><h2>七种可执行方案</h2><div class="options" id="set"></div></div>
<div class="row modes"><div class="options" id="origin"></div><label>查看　<select id="metric"></select></label></div>
<div class="grid" id="head"></div><div class="bars" id="bars"></div><div class="tip" id="verdict"></div>
<div id="table" class="tables"></div><p class="hint">漏断和误断按来源、起点和种子折算为平均条数。支撑损失率按真实承载力的时间积分计算。低载没有新增断裂，F1 不可定义。</p>
</section>
<section><h2>把运动和传力的变化放在一起看</h2>
<p>每个点是一块材料，按两个起点与 8 个种子平均。横轴是错误传力变化，纵轴是速度误差变化。左下象限表示两项同时改善。</p>
<div class="spread"><div class="tile"><svg viewBox="0 0 420 310" id="trade" aria-label="误传力和末速变化"></svg></div>
<div class="tile"><div class="grid" id="counts"></div><label>材料编号　<span id="idx"></span><input id="case" type="range" min="0" max="255" value="0"></label>
<div class="tip" id="caseText"></div></div></div>
<p class="hint">原始绝对变化按轴缩放到面板内的最大幅度。圆圈为当前选择。绿色表示两项都好，橙色表示错误传力降低但末速变差。</p>
</section>
<section><h2>校准时为什么没有选择更低阈值？</h2>
<p>下表用另外 64 块校准材料，展示每种策略如何在多报和漏报之间取舍。确认阶段只用事前冻结的值。</p>
<div class="options" id="mode"></div><div id="cal" class="tables"></div><div class="tip" id="rule"></div>
</section>
<footer>来源为本分支锁定的逐构型计分。重复动作和训练种子不增加独立来源数。<br><a href="ABC-B5-results.md">验收报告</a>　<a href="../results/abc_b5/decision.json">判定数据</a>　<a href="ABC-B5-reproduction.md">复验说明</a></footer>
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

let set='test',origin='all',metric='ghost',mode='guard'
const schemes=[['b3','B3 基线'],['ft2','FT2'],['explicit','显式筛选'],['miss','只学漏断'],['guard','B5 保护版'],['soft','只软衰减'],['hybrid','软硬结合']]
const display=(n,x)=>n==null?'无事件':f(n,x)
function desc5(a){return a===null?'无事件':diff(a)}
function refresh(){
 const data=D.panels[set][origin],arm=data.effects.guard,t=data.table,n=({test:256,place:128,low:64})[set],rep=origin==='all'?2:1
 cards('head',[['漏断',desc5(arm.fn.relative),'down'],['错误传力',desc5(arm.ghost.relative),'down'],['末速误差',desc5(arm.vel.relative),arm.vel.relative>0?'up':''],['真实支撑损失率',pct(t.guard.loss_rate,3)]])
 let format=q=>metric==='loss_rate'?pct(q,4):f(q,metric==='ke'?7:metric==='vel'?6:4)
 const points=schemes.map(([k,nm])=>[nm,t[k][metric],k])
 if(metric==='f1'&&set==='low')$('bars').textContent='低载组没有真实或预测的断裂，所有方案的 F1 均无定义。'
 else textBar('bars',points,format,'guard','b3')
 $('verdict').textContent='当前面板平均每次额外提交 '+f(t.guard.commits,2)+' 条断键。相对 B3 的全窗内冲量误差变化 '+diff(arm.internal_impulse.relative)+'。'+(origin==='all'&&set!=='low'?'错误传力差的 97.5% 区间 '+range(arm.ghost,4)+'。':'')
 table('table',['方案','漏断','误断','末速误差','动能误差 ×10⁴','断键 F1','近区余弦'],schemes.map(([k,label])=>{const v=t[k];return [label,f(v.fn/(n*rep*8),1),f(v.fp/(n*rep*8),1),f(v.vel,7),f(v.ke*1e4,4),display(v.f1,5),display(v.near_cos,4)]}))
 scatter()
}
function scatter(){
 const q=info.e[set],t=q.series,z=q.tradeoff,s=$('case')
 s.max=t.length-1;let ix=Math.min(+s.value,t.length-1);$('idx').textContent=ix
 const points=t.map(a=>[a[3]-a[2],a[1]-a[0]])
 let mx=Math.max(...points.map(a=>Math.abs(a[0])),1.e-12),my=Math.max(...points.map(a=>Math.abs(a[1])),1.e-12)
 const X=x=>210+x/mx*184,Y=y=>149-y/my*113
 let svg='<rect x="20" y="149" width="190" height="121" fill="#e4f4eb"/><path d="M20 149H404 M210 23V270" stroke="#809b94" stroke-dasharray="4 3"/>'
 for(const [i,[x,y]] of points.entries()){svg+='<circle cx="'+X(x)+'" cy="'+Y(y)+'" r="3.1" fill="'+(x<0&&y<0?'#08665d':x<0?'#b85335':'#505f99')+'" opacity=".7"><title>材料 '+i+'</title></circle>'}
 svg+='<circle cx="'+X(points[ix][0])+'" cy="'+Y(points[ix][1])+'" r="7" stroke="#0b3433" stroke-width="2.4" fill="none"/><g font-size="13" fill="#455f5e"><text x="16" y="14">末速更差 ↑</text><text x="16" y="295">← 误传力更少</text><text x="299" y="295">误传力更多 →</text><text x="214" y="166">0</text></g>'
 $('trade').innerHTML=svg
 cards('counts',[['试件数',t.length],['错误传力下降',z.ghost_gain,'down'],['末速误差下降',z.speed_gain,'down'],['误传力少，速度差',z.ghost_better_speed_worse,'up']])
 const r=t[ix];$('caseText').textContent='错误传力从 '+f(r[2],4)+' 到 '+f(r[3],4)+'。末速误差从 '+f(r[0],7)+' 到 '+f(r[1],7)+'。'
}
function calibration(){
 const sets={guard:[.34,.46,.58,.73],miss:[.42,.58,.72,.85],explicit:[1.22,1.42,1.62,1.82]}
 const t=info.cfg.calibration,b=t.b3
 table('cal',['阈值','漏断变化','误断变化','末速误差变化','平均额外提交','锁定'],sets[mode].map((x,i)=>{let a=t[mode+i];return [f(x,2),diff(a.fn/b.fn-1),diff(a.fp/b.fp-1),diff(a.vel/b.vel-1),f(a.commits,2),x===info.cfg.thresholds[mode]?'已选':'']}))
 $('rule').textContent='按校准综合损失锁定阈值 '+f(info.cfg.thresholds[mode],2)+'。更低的阈值会增加提交次数，误切活键的代价也可能更高。'
}
options('set',[['test','同分布'],['place','强异质性'],['low','低载']],set,v=>{set=v;refresh()})
options('origin',[['all','两个起点'],['19','第 19 帧'],['32','第 32 帧']],origin,v=>{origin=v;refresh()})
options('mode',[['guard','B5 保护版'],['miss','只学漏断'],['explicit','显式筛选']],mode,v=>{mode=v;calibration()})
choose('metric',[['ghost','错误传力'],['vel','末速误差'],['loss_rate','支撑损失率'],['internal_impulse','累计内冲量误差'],['f1','断键 F1'],['commits','额外提交数'],['ke','动能误差']],metric,v=>{metric=v;refresh()})
$('case').oninput=scatter;refresh();calibration()
</script>
</html>
'''

def build():
    info={"data":json.loads((DATA/"decision.json").read_text(encoding="utf8"))}
    info["e"]=json.loads((DATA.with_name(DATA.name+"_delivery")/"effects.json").read_text(encoding="utf8"))["panels"]
    info["cfg"]=json.loads((DATA/"records/lock.json").read_text(encoding="utf8"))["settings"]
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
