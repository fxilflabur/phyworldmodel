"""Rebuild the offline results page from the locked per-case analysis."""
import argparse,json,csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/"results/abc_c5"
HTML=ROOT/"docs/ABC-C5-review.html"
TEMPLATE=r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>隐藏强度的后验与证据 · Physon</title>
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
<header><span class="meta">PHYSON　/　C5　·　2026.12.27 UTC</span><span class="desc">全 Transformer　·　独立确认</span></header>
<h1>施加一次真实载荷后，能看出内部强度吗？</h1>
<p>主线先用三次低幅、可复位探测估计三维结构。C5 同时保留弱、强两种可能，在第 44 子步根据已到达的三视角图像更新权重。</p>
<div class="focus"><span class="result">C5 未通过</span>　相对等权，常规组概率误差下降 37.45%，联合留出仅下降 1.02%。没有图像时保持两端各半。</div>
<section><h2>在哪种条件下有辨识力？</h2><div class="options modes" id="panel"></div>
<p id="condition" class="hint"></p>
<div class="grid" id="cards"></div><div class="row mt"><h3>同一份传感证据</h3><label>指标　<select id="metric"></select></label></div>
<div id="bar" class="bars"></div>
<p class="tip" id="ci"></p>
<div class="tables" id="comparison"></div>
<p class="hint">概率评分、负对数损失与支撑误差越小越好。模型最大概率至少 0.9 且判错时，计入高置信误判。准确率中的完全等权按一半计算。</p></section>
<section><h2>说有八成把握，实际有几成？</h2>
<div class="spread"><div class="tile"><svg id="calibration" viewBox="0 0 392 314" aria-label="弱端概率可靠性图"></svg><p class="hint">每个圆点对应一个概率箱，面积随观测数增加。对角线表示预测与实际相等。</p></div>
<div><p>按两个预测物理状态之间的活键差异分组。如果两份状态没有出现分歧，新测量可能也提供不了足够证据。</p><div id="evidence" class="tables"></div><p class="tip" id="over"></p></div></div></section>
<section><h2>同外观、不同隐藏强度</h2><div id="pairs" class="options"></div>
<p id="match"></p><div class="grid" id="outcome"></div>
<label for="case">配对家族编号　<span id="caseNo" class="value"></span></label><input id="case" type="range" min="0" max="11" value="0">
<div id="posterior" class="bars"></div><div id="example" class="tip"></div><p class="hint">示例为各组前 12 个家族、种子 101。显示的是模型预测弱端的概率，真实类别仅用于验证。配对诊断和主面板独立。</p></section>
<footer>来源为本分支锁定的逐构型计分。重复动作和训练种子不增加独立来源数。<br><a href="ABC-C5-results.md">验收报告</a>　<a href="../results/abc_c5/decision.json">判定数据</a>　<a href="ABC-C5-reproduction.md">复验说明</a></footer>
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

const labels=[['constant','固定等权'],['explicit','显式证据投影'],['permuted','置换读数'],['hard','硬选一个假设'],['posterior','C5 后验']]
const sets=[...cohort,['twins','低载配对'],['paired','有损配对']]
let code='test',metric='brier',sample='paired'
const meanings={test:'常规几何与内部场，256 个家族',both:'几何、内部场、成像条件和速度一起变化，256 个家族',width:'只加长，128 个家族',notch:'反演之后切槽，128 个家族',noise:'内部场与成像条件变化，128 个家族',low:'极低载，64 个家族',blank:'没有新的可测信号，64 个家族',twins:'同一隐含结构、极低载，64 对',paired:'同一隐含结构、有损预载，128 对'}
function render(){
 const p=D.panels[code],a=p.table.posterior,base=p.tests.brier_constant,explicit=p.tests.brier_explicit
 $('condition').textContent=meanings[code]+'。'+(['test','both'].includes(code)?'参加主验收。':'单独诊断。')
 cards('cards',[['Brier 相对等权',diff(base.relative),base.relative<0?'down':''],['Brier 相对显式',diff(explicit.relative)],['判别准确率',pct(a.accuracy)],['校准偏差 ECE',f(a.ece,4)]])
 textBar('bar',labels.map(([k,n])=>[n,p.table[k][metric],k]),x=>['sharp','accuracy','coverage','confident_wrong'].includes(metric)?pct(x):f(x,6),'posterior','explicit')
 $('ci').textContent=(base.level?'相对等权，Brier 差值的 98.75% 区间为 '+range(base,5)+'。'+base.lower_seeds+' / 8 种子改善。':'相对等权的 Brier 差值 '+sign(base.delta,6)+'。')+' 这一面板实际平均新增 '+f(a.broken,2)+' 条断键。'
 table('comparison',['方法','概率评分','负对数损失','支撑误差','准确率','90% 覆盖','高置信误判'],labels.map(([k,n])=>{let v=p.table[k];return [n,f(v.brier,5),f(v.nll,5),f(v.support,6),pct(v.accuracy),pct(v.coverage),pct(v.confident_wrong)]}))
 const X=x=>50+278*x,Y=x=>264-226*x
 let h='<rect x="50" y="38" width="278" height="226" fill="#f2f6f4"/><path d="M50 264L328 38" stroke="#839e9b" stroke-width="2" stroke-dasharray="6 4"/>'
 for(let t of [0,.25,.5,.75,1])h+='<text x="40" y="'+(Y(t)+4)+'" text-anchor="end" font-size="11">'+pct(t,0)+'</text><text x="'+X(t)+'" y="283" text-anchor="middle" font-size="11">'+pct(t,0)+'</text>'
 let sizes=Math.max(...p.bins.map(v=>v.count))
 for(let b of p.bins)h+='<path d="M'+X(b.forecast)+' '+Y(b.actual)+' V'+Y(b.forecast)+'" stroke="#b14b2f"/><circle cx="'+X(b.forecast)+'" cy="'+Y(b.actual)+'" r="'+(3+10*Math.sqrt(b.count/sizes))+'" stroke="#fff" fill="#08675e" opacity=".88"><title>预估 '+pct(b.forecast)+' · 实际 '+pct(b.actual)+' · '+b.count+' 条</title></circle>'
 $('calibration').innerHTML=h+'<g fill="#23484b" font-size="13"><text x="50" y="16">实际弱端比例</text><text x="142" y="307">预测弱端概率</text></g>'
 const z=info.e[code].contrast
 table('evidence',['活键差异','读数统计行','Brier','准确率'],[['same','无差异'],['small','小于 0.5%'],['large','至少 0.5%']].filter(([k])=>z[k]).map(([k,n])=>[n,z[k].count,f(z[k].brier,4),pct(z[k].accuracy)]))
 $('over').textContent='当前组平均置信度 '+pct(a.confidence)+'，高置信决定占 '+pct(a.sharp)+'。表中统计行包含同一家族的内核与种子，主检验按完整家族抽样。'
}
function together(){
 let example=D.demo[sample],a=info.e[sample].separation,index=+$('case').value
 $('caseNo').textContent=index
 $('match').textContent=sample==='paired'?'有损加载可以使本来相同的读数出现差别。':'两个实现只有隐藏强度不同。极低载下没有新断键，观察相同，后验也相同。'
 cards('outcome',[['正确排序',pct(a.higher),'down'],['两者概率相同',pct(a.identical)],['相反排序',pct(a.lower),'up']])
 const weak=2*index+(example.reference[2*index]===1?0:1),strong=weak%2?weak-1:weak+1
 bars('posterior',[['真实弱端',example.probability[weak],'teal',pct(example.probability[weak])],['真实强端',example.probability[strong],'indigo',pct(example.probability[strong])]],1)
 $('example').textContent='初始载荷幅度 '+f(example.amplitude[weak],3)+'。弱端概率差值 '+sign(example.probability[weak]-example.probability[strong],5)+'。'
}
options('panel',sets,code,v=>{code=v;render()})
choose('metric',[['brier','Brier 概率分数'],['nll','负对数损失'],['support','结构支撑误差'],['accuracy','准确率'],['coverage','90% 集合覆盖'],['sharp','高置信占比'],['confident_wrong','高置信误判率']],metric,v=>{metric=v;render()})
options('pairs',[['twins','同证据低载'],['paired','有损加载']],sample,v=>{sample=v;together()})
$('case').oninput=together;render();together()
</script>
</html>
'''

def build():
    info={"data":json.loads((DATA/"decision.json").read_text(encoding="utf8"))}
    info["e"]=json.loads((DATA.with_name(DATA.name+"_delivery")/"effects.json").read_text(encoding="utf8"))["panels"]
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
