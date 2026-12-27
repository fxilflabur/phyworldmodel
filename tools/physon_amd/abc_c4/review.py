"""Rebuild the offline results page from the locked per-case analysis."""
import argparse,json,csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/"results/abc_c4"
HTML=ROOT/"docs/ABC-C4-review.html"
TEMPLATE=r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>反力迁移与隐藏强度 · Physon</title>
<style>
:root{color-scheme:light;--paper:#f4f4ef;--ink:#162e32;--dim:#496267;--rule:#cdd8d3;--teal:#096c64;--rust:#aa4025;--tile:white;--bay:#dceae5;--indigo:#4a60a3}
*{box-sizing:border-box}body{margin:0;font:15px/1.65 "Segoe UI","Microsoft YaHei",system-ui,sans-serif;background:var(--paper);color:var(--ink);font-variant-numeric:tabular-nums}main{max-width:1110px;margin:auto;padding:30px 36px 48px}header{border-bottom:1px solid var(--rule);display:flex;gap:12px;flex-wrap:wrap;justify-content:space-between;padding:0 0 16px}small,.meta,.desc{color:var(--dim);font-size:13px}.meta{letter-spacing:.08em;font-weight:600}h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,4vw,42px);line-height:1.3;letter-spacing:-.03em;margin:22px 0 10px}h2{font-size:20px;line-height:1.5;margin-bottom:9px}h3{font-size:15px}p{max-width:78ch;line-height:1.8}section{margin-top:21px;padding:24px;background:var(--tile);border:1px solid var(--rule);border-radius:14px}.row,.options{display:flex;flex-wrap:wrap;gap:8px;align-items:center}.row{justify-content:space-between;gap:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(195px,100%),1fr));gap:14px;margin-top:19px}.grid>div{min-width:0}.big{font-size:clamp(23px,3.5vw,32px);font-weight:650;letter-spacing:-.025em;line-height:1.4}.muted{color:var(--dim)}.up{color:var(--rust)}.down{color:var(--teal)}button,select{font:inherit;min-height:38px;color:var(--ink);background:var(--tile);border:1px solid var(--rule);padding:6px 14px;border-radius:8px;cursor:pointer}select{max-width:100%}button:hover{background:var(--bay)}button[aria-pressed=true]{background:var(--teal);border-color:var(--teal);color:#fff}input{accent-color:var(--teal)}.bars{margin:17px 0 8px}.bar{display:grid;grid-template-columns:158px 1fr 108px;align-items:center;gap:13px;padding:6px 0}.bar b{font-weight:600;text-align:right}.track{width:100%;background:var(--paper);height:13px;border-radius:4px}.fill{height:100%;background:var(--teal);border-radius:4px}.tag{color:var(--teal);font-size:13px;font-weight:650}a{color:var(--teal);text-underline-offset:3px}.tip{background:var(--bay);font-size:14px;padding:12px 16px;border-radius:8px;margin:15px 0 0}.tables{overflow:auto;margin-top:15px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid var(--rule)}th:first-child,td:first-child{text-align:left}th{font-weight:600;color:var(--dim)}footer{margin-top:24px;color:var(--dim);font-size:13px;line-height:1.85}label{color:var(--dim)}canvas{display:block;max-width:100%}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--indigo);outline-offset:2px}
@media(max-width:680px){main{padding:16px 12px 28px}section{padding:14px}h2{font-size:18px}.bar{grid-template-columns:1fr auto;gap:4px 8px;font-size:14px;padding:7px 0}.track{grid-column:1/-1;grid-row:2;height:9px}.bar b{grid-row:1;grid-column:2}.options{gap:6px}button,select{font-size:14px;padding:6px 10px;min-height:42px}.grid{grid-template-columns:1fr 1fr}p{font-size:14px}}
.spread{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:18px 0}.focus{border-left:4px solid var(--teal);padding:10px 15px;background:var(--bay);border-radius:4px;margin:16px 0}.focus strong{font-size:18px}svg{display:block;max-width:100%;width:100%;height:auto;overflow:visible}.result{display:inline-block;padding:3px 10px;border-radius:12px;background:#f6e8df;color:#8a391f;font-size:13px;font-weight:650}.pass{color:var(--teal);background:var(--bay)}.modes{border-bottom:1px solid var(--rule);padding-bottom:12px;margin-bottom:16px}.grid>div{padding:10px;background:#f5f7f4;border-radius:8px}.options{margin:12px 0}.tile{padding:12px;border:1px solid var(--rule);border-radius:9px}.legend{font-size:13px;display:flex;gap:10px;flex-wrap:wrap;color:var(--dim)}.hint{font-size:13px;color:var(--dim);margin:6px 0}input[type=range]{width:100%;max-width:430px}.tabs{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}.tabs a{border:1px solid var(--teal);border-radius:8px;padding:7px 14px;text-decoration:none}.tabs a:hover{background:var(--bay)}.bars{font-size:14px}.mt{margin-top:17px}.grid .big{font-size:clamp(22px,2.9vw,30px)}.swatches{display:grid;grid-template-columns:repeat(4,1fr);gap:5px;margin:10px 0}.swatches>div{border-radius:6px;padding:7px 1px;text-align:center}section{scroll-margin-top:12px}small{display:inline-block}@media(max-width:760px){.spread{grid-template-columns:1fr}.bar{grid-template-columns:1fr auto;gap:4px 8px}.track{grid-column:1/-1;grid-row:2}.bar b{grid-row:1;grid-column:2}}@media(max-width:400px){.grid{gap:6px}.grid .big{font-size:19px}.grid>div{padding:7px}header{gap:2px}.options{gap:5px}button,select{font-size:13px;padding:6px 8px}}
.spread>*{min-width:0}.spread .tables{max-width:100%}.tile svg{min-width:0;max-width:100%}.row>*{min-width:0;max-width:100%}
.plotline{display:flex;align-items:center;gap:12px;padding:8px 0}.splitbar{height:14px;position:relative;background:#eff2ee;flex:1;border-radius:4px;min-width:0}.splitbar:before{content:"";position:absolute;left:50%;width:1px;top:-3px;bottom:-3px;background:#657e7a}.splitbar i{position:absolute;height:14px;border-radius:3px}.plabel{min-width:103px}.plotline b{min-width:78px;text-align:right}.tables{scrollbar-width:thin}.tables thead{background:#f7f9f6}.tables th:first-child,.tables td:first-child{position:sticky;left:0;background:#fff}.metric{font-size:15px;font-weight:bold}.boxnote{padding-top:12px;color:var(--dim);font-size:14px}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin:0 5px 1px 0}.point{cursor:pointer}details{margin-top:15px}summary{cursor:pointer;color:var(--teal)}@media(max-width:540px){.plotline{font-size:13px;gap:5px}.plabel{min-width:72px}.plotline b{min-width:64px}.tables th,.tables td{font-size:13px;padding:7px 8px}.grid .big{overflow-wrap:anywhere}.gap{margin-top:12px}}
</style>
<main>
<header><span class="meta">PHYSON　/　C4　·　2026.12.27</span><span class="desc">全 Transformer　·　独立确认</span></header>
<h1>反力更准，物性也更确定了吗？</h1>
<p>在相同的两次探测后，比较 1,024 个材料假设的预测、单值读出、固定核和上一轮 C3。所有候选都只读选定传感器。</p>
<div class="focus"><span class="result">C4 总体验收未过</span>　联合留出时，反力误差比上一轮低 71.26%。使用相同几何参考的单值对照已达到相近精度。</div>
<section><div class="row"><h2>几何变化的影响</h2><div id="panel" class="options"></div></div>
<p id="what" class="hint"></p><div class="grid" id="cards"></div>
<div class="row mt"><label>比较指标　<select id="score"></select></label><label>可见测量　<select id="obs"></select></label></div>
<div class="bars" id="bars"></div><div id="message" class="tip"></div>
<div id="body" class="tables"></div>
<p class="hint">C3 没有新增 16 条动作的读出。额外动作只在有对应能力的方法中比较。所有主验收使用原 16 条指令和固定双探测，不测时的误差由同一世界模型屏蔽读数后测量。</p>
</section>
<section><div class="row"><h2>名义覆盖率 90%，实际是多少？</h2><label>物性　<select id="parameter"></select></label></div>
<p>预测区间需要同时考察覆盖和宽度。下图显示相对于 90% 的覆盖偏差，右侧为实际覆盖率。使用固定的第 1 带和第 3 带探测。</p>
<div id="calibration" class="bars"></div><div class="tables" id="cover"></div>
<div id="limits" class="tip"></div></section>
<section><h2>看两次读数如何更新同一处的判断</h2>
<div class="row"><div class="options" id="example"></div><label>区域　<select id="region"></select></label></div><p class="hint">每组固定查看来源 0、种子 101。下面为累积概率，横轴是归一化物性值，纵轴是落在该值以下的概率。分布曲线使用 50 个固定阈值。</p>
<div class="spread"><div class="tile"><div class="tag">刚度 ÷ 4</div><svg viewBox="0 0 400 226" id="stiff" aria-label="刚度后验分布"></svg></div>
<div class="tile"><div class="tag">临界值 ÷ 0.08</div><svg viewBox="0 0 400 226" id="crit" aria-label="临界值后验分布"></svg></div></div>
<div class="legend"><span><i class="dot" style="background:#8b9f9c"></i>零探测</span><span><i class="dot" style="background:#4862ac"></i>一次</span><span><i class="dot" style="background:#087268"></i>两次</span><span><i class="dot" style="background:#b04124"></i>真实值</span></div>
<div id="observed" class="tables"></div><p class="hint">真实物性只用于计分。两次带噪反力测量都在同一试件上完成，卸载保留损耗。</p>
</section>
<footer>来源为本分支锁定的逐构型计分。重复动作和训练种子不增加独立来源数。<br><a href="ABC-C4-results.md">验收报告</a>　<a href="../results/abc_c4/decision.json">判定数据</a>　<a href="ABC-C4-reproduction.md">复验说明</a></footer>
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

const methods=[['c3','原 C3'],['kernel','固定核'],['point','单值对照'],['posterior','多假设 C4']]
let panel='both',metric='reaction',suffix='',param='threshold',example='test',region=0
const scope={test:'8×8，熟悉的缺口和材料规律。',both:'12×8，板宽、缺口位置与长度、材料退化律同时改变。',notch:'8×8，只改变缺口参数。',place:'12×8，按原格距加宽板，保留原缺口分布。',novel:'12×8，同时改变板宽和缺口，材料规律保持已知。',width:'8×8，只改变材料退化律。',noise:'8×8，测量噪声标准差由 0.0027 增加到 0.011。'}
function label(t){return t===null?'—':f(t,6)}
function draw(){
 const p=D.panels[panel],t=p.table,a=t.posterior,x=t.point,c=t.c3,k=metric+suffix
 $('what').textContent=scope[panel]+'　'+(['test','both'].includes(panel)?'主面板 256 个来源。':'诊断 128 个来源。')
 cards('cards',[['固定双测反力比 C3',diff(p.reaction_c3.relative),'down'],['反力比单值',diff(p.reaction.relative),p.reaction.relative>0?'up':'down'],['概率分数比单值',diff(p.rps.relative)],['临界值区间覆盖',pct(a.threshold_hit)]])
 textBar('bars',methods.map(([key,name])=>[name,t[key][k],key]).filter(q=>q[1]!==null),v=>f(v,6),'posterior','point')
 let r=p.rps,z=p.reaction
 $('message').textContent='固定双测下，C4 减单值的 98.75% 区间。概率分数 '+range(r,6)+'，反力误差 '+range(z,6)+'。'+(metric==='shifted'?' 上图仅显示新增的 16 条动作。':'')
 table('body',['方法','材料误差','RPS','原动作反力','额外动作反力','断键数误差'],methods.map(([q,n])=>[n,...['error','rps','reaction','shifted','breaks'].map(x=>label(t[q][x+suffix]))]))
 coverage()
}
function coverage(){
 let a=D.panels[panel].table
 let v=cohort.map(([q,n])=>[n,D.panels[q].table.posterior[param+'_hit']])
 $('calibration').innerHTML=v.map(([n,x])=>{let w=Math.min(50,Math.abs(x-.9)*400);return '<div class="plotline"><span class="plabel">'+n+'</span><div class="splitbar"><i style="left:'+(x>.9?50:50-w)+'%;width:'+w+'%;background:var(--'+(x<.9?'rust':'teal')+')"></i></div><b>'+pct(x)+'</b></div>'}).join('')
 table('cover',['当前面板','实际覆盖率','偏离 90%','平均宽度'],methods.map(([q,n])=>{let x=a[q][param+'_hit'];return [n,pct(x),sign((x-.9)*100,2)+' 个百分点',f(a[q][param+'_band'],4)]}))
 $('limits').textContent='同读数异强度专门测试中，64 对试件的临界值平均绝对误差下界为 '+f(D.twins.bound,5)+'。90% 区间平均宽度 '+f(D.twins.interval,4)+'，同时覆盖高低两端的比例为 '+pct(D.twins.covers_both)+'。'
}
function graph(id,j){
 const e=D.examples[example],X=x=>38+(x-.5)*340,Y=y=>189-y*162
 let h='<rect x="38" y="27" width="340" height="162" fill="#f4f7f5"/>'
 for(let x of [.5,.75,1,1.25,1.5])h+='<text x="'+X(x)+'" y="211" text-anchor="middle" font-size="12" fill="#475f61">'+x+'</text>'
 for(let y of [0,.25,.5,.75,1])h+='<path d="M38 '+Y(y)+' H378" stroke="#d7e1de"/><text x="33" y="'+(Y(y)+4)+'" text-anchor="end" font-size="11" fill="#475f61">'+Math.round(y*100)+'%</text>'
 for(let [k,c] of [['prior','#8b9f9c'],['first','#4862ac'],['cdf','#087268']]){
   const row=e[k][region][j]
   h+='<polyline fill="none" stroke="'+c+'" stroke-width="'+(k==='cdf'?3:2)+'" points="'+row.map((p,i)=>X(.51+i*.02)+','+Y(p)).join(' ')+'"/>'
 }
 h+='<path d="M'+X(e.actual[region][j])+' 21 V191" stroke="#b04124" stroke-width="2" stroke-dasharray="4,3"/>'
 $(id).innerHTML=h
}
function redraw(){
 graph('stiff',0);graph('crit',1)
 const e=D.examples[example]
 table('observed',['第 '+(region+1)+' 带','真实值','后验均值','90% 区间'],['刚度','临界值'].map((k,i)=>[k,f(e.actual[region][i],4),f(e.mean[region][i],4),'['+e.interval[region][i].map(q=>f(q,2)).join(', ')+']']))
}
options('panel',cohort,panel,v=>{panel=v;draw()})
options('example',cohort.slice(0,2),example,v=>{example=v;redraw()})
choose('score',[['reaction','晚期反力误差'],['rps','概率分数 RPS'],['error','材料误差'],['threshold','临界值误差'],['k','刚度误差'],['breaks','断键数误差'],['shifted','新指令反力误差']],metric,v=>{metric=v;draw()})
choose('obs',[['','固定两次'],['_none','零次'],['_one','第 1 带一次'],['_all','全部两次均值']],suffix,v=>{suffix=v;draw()})
choose('region',groupNames(['第 1 带','第 2 带','第 3 带','第 4 带']),'0',v=>{region=+v;redraw()})
choose('parameter',[['threshold','临界值'],['k','刚度']],param,v=>{param=v;coverage()});draw();redraw()
</script>
</html>
'''

def build():
    info={"data":json.loads((DATA/"decision.json").read_text(encoding="utf8"))}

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
