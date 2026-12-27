"""Rebuild the offline results page from the locked per-case analysis."""
import argparse,json,csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/"results/abc_b4"
HTML=ROOT/"docs/ABC-B4-review.html"
TEMPLATE=r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>断裂错误与刚度的交互 · Physon</title>
<style>
:root{color-scheme:light;--paper:#f4f4ef;--ink:#162e32;--dim:#496267;--rule:#cdd8d3;--teal:#096c64;--rust:#aa4025;--tile:white;--bay:#dceae5;--indigo:#4a60a3}
*{box-sizing:border-box}body{margin:0;font:15px/1.65 "Segoe UI","Microsoft YaHei",system-ui,sans-serif;background:var(--paper);color:var(--ink);font-variant-numeric:tabular-nums}main{max-width:1110px;margin:auto;padding:30px 36px 48px}header{border-bottom:1px solid var(--rule);display:flex;gap:12px;flex-wrap:wrap;justify-content:space-between;padding:0 0 16px}small,.meta,.desc{color:var(--dim);font-size:13px}.meta{letter-spacing:.08em;font-weight:600}h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,4vw,42px);line-height:1.3;letter-spacing:-.03em;margin:22px 0 10px}h2{font-size:20px;line-height:1.5;margin-bottom:9px}h3{font-size:15px}p{max-width:78ch;line-height:1.8}section{margin-top:21px;padding:24px;background:var(--tile);border:1px solid var(--rule);border-radius:14px}.row,.options{display:flex;flex-wrap:wrap;gap:8px;align-items:center}.row{justify-content:space-between;gap:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(195px,100%),1fr));gap:14px;margin-top:19px}.grid>div{min-width:0}.big{font-size:clamp(23px,3.5vw,32px);font-weight:650;letter-spacing:-.025em;line-height:1.4}.muted{color:var(--dim)}.up{color:var(--rust)}.down{color:var(--teal)}button,select{font:inherit;min-height:38px;color:var(--ink);background:var(--tile);border:1px solid var(--rule);padding:6px 14px;border-radius:8px;cursor:pointer}select{max-width:100%}button:hover{background:var(--bay)}button[aria-pressed=true]{background:var(--teal);border-color:var(--teal);color:#fff}input{accent-color:var(--teal)}.bars{margin:17px 0 8px}.bar{display:grid;grid-template-columns:158px 1fr 108px;align-items:center;gap:13px;padding:6px 0}.bar b{font-weight:600;text-align:right}.track{width:100%;background:var(--paper);height:13px;border-radius:4px}.fill{height:100%;background:var(--teal);border-radius:4px}.tag{color:var(--teal);font-size:13px;font-weight:650}a{color:var(--teal);text-underline-offset:3px}.tip{background:var(--bay);font-size:14px;padding:12px 16px;border-radius:8px;margin:15px 0 0}.tables{overflow:auto;margin-top:15px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid var(--rule)}th:first-child,td:first-child{text-align:left}th{font-weight:600;color:var(--dim)}footer{margin-top:24px;color:var(--dim);font-size:13px;line-height:1.85}label{color:var(--dim)}canvas{display:block;max-width:100%}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--indigo);outline-offset:2px}
@media(max-width:680px){main{padding:16px 12px 28px}section{padding:14px}h2{font-size:18px}.bar{grid-template-columns:1fr auto;gap:4px 8px;font-size:14px;padding:7px 0}.track{grid-column:1/-1;grid-row:2;height:9px}.bar b{grid-row:1;grid-column:2}.options{gap:6px}button,select{font-size:14px;padding:6px 10px;min-height:42px}.grid{grid-template-columns:1fr 1fr}p{font-size:14px}}
.spread{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:18px 0}.focus{border-left:4px solid var(--teal);padding:10px 15px;background:var(--bay);border-radius:4px;margin:16px 0}.focus strong{font-size:18px}svg{display:block;max-width:100%;width:100%;height:auto;overflow:visible}.result{display:inline-block;padding:3px 10px;border-radius:12px;background:#f6e8df;color:#8a391f;font-size:13px;font-weight:650}.pass{color:var(--teal);background:var(--bay)}.modes{border-bottom:1px solid var(--rule);padding-bottom:12px;margin-bottom:16px}.grid>div{padding:10px;background:#f5f7f4;border-radius:8px}.options{margin:12px 0}.tile{padding:12px;border:1px solid var(--rule);border-radius:9px}.legend{font-size:13px;display:flex;gap:10px;flex-wrap:wrap;color:var(--dim)}.hint{font-size:13px;color:var(--dim);margin:6px 0}input[type=range]{width:100%;max-width:430px}.tabs{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}.tabs a{border:1px solid var(--teal);border-radius:8px;padding:7px 14px;text-decoration:none}.tabs a:hover{background:var(--bay)}.bars{font-size:14px}.mt{margin-top:17px}.grid .big{font-size:clamp(22px,2.9vw,30px)}.swatches{display:grid;grid-template-columns:repeat(4,1fr);gap:5px;margin:10px 0}.swatches>div{border-radius:6px;padding:7px 1px;text-align:center}section{scroll-margin-top:12px}small{display:inline-block}@media(max-width:760px){.spread{grid-template-columns:1fr}.bar{grid-template-columns:1fr auto;gap:4px 8px}.track{grid-column:1/-1;grid-row:2}.bar b{grid-row:1;grid-column:2}}@media(max-width:400px){.grid{gap:6px}.grid .big{font-size:19px}.grid>div{padding:7px}header{gap:2px}.options{gap:5px}button,select{font-size:13px;padding:6px 8px}}
.spread>*{min-width:0}.spread .tables{max-width:100%}.tile svg{min-width:0;max-width:100%}.row>*{min-width:0;max-width:100%}
.plotline{display:flex;align-items:center;gap:12px;padding:8px 0}.splitbar{height:14px;position:relative;background:#eff2ee;flex:1;border-radius:4px;min-width:0}.splitbar:before{content:"";position:absolute;left:50%;width:1px;top:-3px;bottom:-3px;background:#657e7a}.splitbar i{position:absolute;height:14px;border-radius:3px}.plabel{min-width:103px}.plotline b{min-width:78px;text-align:right}.tables{scrollbar-width:thin}.tables thead{background:#f7f9f6}.tables th:first-child,.tables td:first-child{position:sticky;left:0;background:#fff}.metric{font-size:15px;font-weight:bold}.boxnote{padding-top:12px;color:var(--dim);font-size:14px}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin:0 5px 1px 0}.point{cursor:pointer}details{margin-top:15px}summary{cursor:pointer;color:var(--teal)}@media(max-width:540px){.plotline{font-size:13px;gap:5px}.plabel{min-width:72px}.plotline b{min-width:64px}.tables th,.tables td{font-size:13px;padding:7px 8px}.grid .big{overflow-wrap:anywhere}.gap{margin-top:12px}}
</style>
<main>
<header><span class="meta">PHYSON　/　B4　·　2026.12.27</span><span class="desc">全 Transformer　·　独立确认</span></header>
<h1>为什么用真实刚度，速度反而更差？</h1>
<p>固定 B3 的自主预测，在同一材料上逐项纠正断裂时刻、漏断、误断和刚度。每个开关对应一条真实执行过的反事实推演。</p>
<div class="focus"><span class="result pass">误差归因通过</span>　四项干预都有可复现影响。这里使用真实答案做诊断，部署网络仍保持冻结。</div>
<section><div class="row"><h2>选择要纠正的因素</h2><div class="options" id="set"></div></div>
<div class="options modes" id="from"></div>
<div class="options" id="switch"></div>
<div class="options"><button id="clear">全部关闭</button><button id="events">纠正全部事件</button><button id="all">全部纠正</button></div>
<div class="grid" id="contrast"></div><p class="tip" id="explain"></p>
<div class="tables" id="compare"></div><p class="hint">变化相对冻结的 B3。速度和动能显示绝对误差，下降较好。没有新增断裂的低载面板没有可定义的 F1。</p>
</section>
<section><div class="row"><h2>每一项平均能消除多少误差？</h2><label>量度　<select id="metric"></select></label></div>
<p>以基线误差为分母，在全部 24 种纠正顺序下平均每一步的边际下降量。横条向右为改善，向左为恶化。</p>
<div id="contribute" class="bars"></div>
<div id="effects" class="tables"></div>
<div class="tip" id="where"></div></section>
<section><div class="row"><h2>逐步加入纠正</h2><label>先后次序　<select id="order"></select></label></div>
<p>任选一种加入顺序，查看刚度的作用怎样随事件表改变。改变顺序不改变最后一行的结果。</p>
<div id="sequence" class="tables"></div><div class="tip" id="synergy"></div></section>
<section><h2>逐块材料复查刚度的作用</h2><p class="hint">此处始终合并两个起点和八个种子。每种材料下均显示同一条记录的末速误差。</p>
<label for="subject">材料编号　<span id="num"></span></label><br><input type="range" id="subject" min="0" max="255" value="0">
<div id="bars" class="bars"></div><div class="tip" id="last"></div></section>
<footer>来源为本分支锁定的逐构型计分。重复动作和训练种子不增加独立来源数。<br><a href="ABC-B4-results.md">验收报告</a>　<a href="../results/abc_b4/decision.json">判定数据</a>　<a href="ABC-B4-reproduction.md">复验说明</a></footer>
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

const factors=[['T','匹配时刻'],['N','补漏断'],['P','去误断'],['K','真刚度']]
const names=['冻结 B3','仅真刚度','正确事件','事件与刚度','只补漏断','只去误断']
let panel='test',origin='all',mask=8,metric='vel',order='3012'
const key=x=>'d'+String(x).padStart(2,'0')
function display(x,n=5){return x==null?'—':f(x,n)}
function title(m){return m===0?'冻结 B3':factors.filter((q,i)=>m&(1<<i)).map(e=>e[0]).join(' + ')}
function switches(){
 $('switch').innerHTML=''
 factors.forEach(([k,label],i)=>{const b=document.createElement('button');b.textContent=k+'　'+label;b.setAttribute('aria-pressed',Boolean(mask&(1<<i)));b.onclick=()=>{mask^=1<<i;refresh()};$('switch').append(b)})
}
function refresh(){
 switches()
 const d=D.panels[panel][origin],t=d.table,base=t.d00,now=t[key(mask)],e=d.effects[metric],a=now.vel/base.vel-1,b=now.ke/base.ke-1
 cards('contrast',[['末速误差',diff(a),a>0?'up':'down'],['动能误差',diff(b),b>0?'up':'down'],['断键 F1',display(now.f1,4)],['匹配时差 · 子步',display(now.timing_mae,2)]])
 $('explain').textContent='当前 '+key(mask)+'　'+title(mask)+'。只换刚度时，末速误差变化 '+diff(t.d08.vel/base.vel-1)+'。在真实事件表下，再换刚度的变化为 '+diff(t.d15.vel/t.d07.vel-1)+'。'
 table('compare',['组别','末速误差','末位置误差','动能误差 ×10⁴','近区内冲量','近区方向余弦'],[['原 FT2',t.ft2],['冻结 B3',base],['当前 '+key(mask),now],['全部纠正',t.d15]].map(([label,z])=>[label,display(z.vel,7),display(z.pos,6),display(z.ke*1e4,4),display(z.near_internal),display(z.near16_cos,4)]))
 const points=factors.map(([k,label])=>[label,e.contributors[k].fraction])
 signedBars('contribute',points,Math.max(.05,...points.map(q=>Math.abs(q[1]))))
 table('effects',['因素','单独纠正','平均贡献','最后加入','降低误差种子'],factors.map(([letter,name])=>{let q=e.contributors[letter];return [name,diff(q.alone/base[metric]),diff(q.fraction),diff(q.last/base[metric]),q.higher_seeds===undefined?'—':q.higher_seeds+' / 8']}))
 $('where').textContent='全部纠正合计消除 '+pct(e.total.fraction)+' 的基线误差。仅对同分布合并起点的末速误差作主判定。首断 16 帧后近区有效的材料与起点组合有 '+now.near16_count+' 个。'
 let m=0,previous=base[metric],steps=[['原始',key(0),f(previous,7),'—','—']]
 for(let c of order){let i=+c;m+=1<<i;let next=t[key(m)][metric];steps.push([factors[i][1],key(m),f(next,7),sign(previous-next,7),diff((previous-next)/base[metric])]);previous=next}
 table('sequence',['新增因素','分组','当前误差','边际下降量','占原误差'],steps)
 $('synergy').textContent='在真刚度下，纠正事件的收益比在模型刚度下多 '+sign(e.interaction.delta,7)+'，相当于未纠正误差的 '+pct(e.interaction.fraction)+'。'
 sample()
}
function sample(){
 let e=info.derived[panel],i=Math.min(e.casewise.length-1,+$('subject').value);$('subject').max=e.casewise.length-1;$('subject').value=i;$('num').textContent=i
 let z=e.casewise[i]
 textBar('bars',names.map((m,j)=>[m,z[j],j]),v=>f(v,7),3,1)
 $('last').textContent='共 '+e.casewise.length+' 块材料，直接换真刚度使 '+e.K_harms+' 块的末速误差更高。先修复全部事件表后，'+e.K_helps_after_events+' 块的末速误差因真刚度而下降。'
}
function perms(arr){return arr.length?arr.flatMap(i=>perms(arr.filter(v=>v!==i)).map(v=>i+v)):['']}
options('set',[['test','同分布'],['place','强异质性'],['low','低载']],panel,v=>{panel=v;refresh()})
options('from',[['all','合并起点'],['19','第 19 帧'],['32','第 32 帧']],origin,v=>{origin=v;refresh()})
choose('metric',[['vel','末速误差'],['ke','动能误差'],['internal_impulse','内冲量误差'],['pos','位置误差'],['force','内力误差']],metric,v=>{metric=v;refresh()})
choose('order',perms(['0','1','2','3']).map(v=>[v,[...v].map(x=>factors[+x][0]).join(' → ')]),order,v=>{order=v;refresh()})
$('clear').onclick=()=>{mask=0;refresh()};$('events').onclick=()=>{mask=7;refresh()};$('all').onclick=()=>{mask=15;refresh()}
$('subject').oninput=sample;refresh()
</script>
</html>
'''

def build():
    info={"data":json.loads((DATA/"decision.json").read_text(encoding="utf8"))}
    info["derived"]=json.loads((DATA.with_name(DATA.name+"_delivery")/"effects.json").read_text(encoding="utf8"))["panels"]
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
