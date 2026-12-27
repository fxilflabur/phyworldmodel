"""Rebuild the offline results page from the locked per-case analysis."""
import argparse,json,csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/"results/abc_b3"
HTML=ROOT/"docs/ABC-B3-review.html"
TEMPLATE=r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>双头如何改变运动与断裂 · Physon</title>
<style>
:root{color-scheme:light;--paper:#f4f4ef;--ink:#162e32;--dim:#496267;--rule:#cdd8d3;--teal:#096c64;--rust:#aa4025;--tile:white;--bay:#dceae5;--indigo:#4a60a3}
*{box-sizing:border-box}body{margin:0;font:15px/1.65 "Segoe UI","Microsoft YaHei",system-ui,sans-serif;background:var(--paper);color:var(--ink);font-variant-numeric:tabular-nums}main{max-width:1110px;margin:auto;padding:30px 36px 48px}header{border-bottom:1px solid var(--rule);display:flex;gap:12px;flex-wrap:wrap;justify-content:space-between;padding:0 0 16px}small,.meta,.desc{color:var(--dim);font-size:13px}.meta{letter-spacing:.08em;font-weight:600}h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,4vw,42px);line-height:1.3;letter-spacing:-.03em;margin:22px 0 10px}h2{font-size:20px;line-height:1.5;margin-bottom:9px}h3{font-size:15px}p{max-width:78ch;line-height:1.8}section{margin-top:21px;padding:24px;background:var(--tile);border:1px solid var(--rule);border-radius:14px}.row,.options{display:flex;flex-wrap:wrap;gap:8px;align-items:center}.row{justify-content:space-between;gap:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(195px,100%),1fr));gap:14px;margin-top:19px}.grid>div{min-width:0}.big{font-size:clamp(23px,3.5vw,32px);font-weight:650;letter-spacing:-.025em;line-height:1.4}.muted{color:var(--dim)}.up{color:var(--rust)}.down{color:var(--teal)}button,select{font:inherit;min-height:38px;color:var(--ink);background:var(--tile);border:1px solid var(--rule);padding:6px 14px;border-radius:8px;cursor:pointer}select{max-width:100%}button:hover{background:var(--bay)}button[aria-pressed=true]{background:var(--teal);border-color:var(--teal);color:#fff}input{accent-color:var(--teal)}.bars{margin:17px 0 8px}.bar{display:grid;grid-template-columns:158px 1fr 108px;align-items:center;gap:13px;padding:6px 0}.bar b{font-weight:600;text-align:right}.track{width:100%;background:var(--paper);height:13px;border-radius:4px}.fill{height:100%;background:var(--teal);border-radius:4px}.tag{color:var(--teal);font-size:13px;font-weight:650}a{color:var(--teal);text-underline-offset:3px}.tip{background:var(--bay);font-size:14px;padding:12px 16px;border-radius:8px;margin:15px 0 0}.tables{overflow:auto;margin-top:15px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid var(--rule)}th:first-child,td:first-child{text-align:left}th{font-weight:600;color:var(--dim)}footer{margin-top:24px;color:var(--dim);font-size:13px;line-height:1.85}label{color:var(--dim)}canvas{display:block;max-width:100%}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--indigo);outline-offset:2px}
@media(max-width:680px){main{padding:16px 12px 28px}section{padding:14px}h2{font-size:18px}.bar{grid-template-columns:1fr auto;gap:4px 8px;font-size:14px;padding:7px 0}.track{grid-column:1/-1;grid-row:2;height:9px}.bar b{grid-row:1;grid-column:2}.options{gap:6px}button,select{font-size:14px;padding:6px 10px;min-height:42px}.grid{grid-template-columns:1fr 1fr}p{font-size:14px}}
.spread{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:18px 0}.focus{border-left:4px solid var(--teal);padding:10px 15px;background:var(--bay);border-radius:4px;margin:16px 0}.focus strong{font-size:18px}svg{display:block;max-width:100%;width:100%;height:auto;overflow:visible}.result{display:inline-block;padding:3px 10px;border-radius:12px;background:#f6e8df;color:#8a391f;font-size:13px;font-weight:650}.pass{color:var(--teal);background:var(--bay)}.modes{border-bottom:1px solid var(--rule);padding-bottom:12px;margin-bottom:16px}.grid>div{padding:10px;background:#f5f7f4;border-radius:8px}.options{margin:12px 0}.tile{padding:12px;border:1px solid var(--rule);border-radius:9px}.legend{font-size:13px;display:flex;gap:10px;flex-wrap:wrap;color:var(--dim)}.hint{font-size:13px;color:var(--dim);margin:6px 0}input[type=range]{width:100%;max-width:430px}.tabs{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}.tabs a{border:1px solid var(--teal);border-radius:8px;padding:7px 14px;text-decoration:none}.tabs a:hover{background:var(--bay)}.bars{font-size:14px}.mt{margin-top:17px}.grid .big{font-size:clamp(22px,2.9vw,30px)}.swatches{display:grid;grid-template-columns:repeat(4,1fr);gap:5px;margin:10px 0}.swatches>div{border-radius:6px;padding:7px 1px;text-align:center}section{scroll-margin-top:12px}small{display:inline-block}@media(max-width:760px){.spread{grid-template-columns:1fr}.bar{grid-template-columns:1fr auto;gap:4px 8px}.track{grid-column:1/-1;grid-row:2}.bar b{grid-row:1;grid-column:2}}@media(max-width:400px){.grid{gap:6px}.grid .big{font-size:19px}.grid>div{padding:7px}header{gap:2px}.options{gap:5px}button,select{font-size:13px;padding:6px 8px}}
</style>
<main>
<header><span class="meta">PHYSON　/　B3　·　2026.12.27</span><span class="desc">全 Transformer　·　独立确认</span></header>
<h1>传力和断裂分开学，改善在哪里？</h1>
<p>两个键 Transformer 读同一份物元状态，各自学习传力和断裂。用独立物理参考检查自由推演 32 帧后的结果。</p>
<div class="focus"><span class="result">B3 未通过</span>　末速误差下降 2.38%，未达 5% 门槛。动能误差增加 4.85%。</div>
<section>
<div class="row"><h2>六种读出，同一批材料</h2><div id="panel" class="options"></div></div>
<div class="row modes"><div class="options" id="origin"></div><label>指标　<select id="metric"></select></label></div>
<div id="cards" class="grid"></div>
<div id="bars" class="bars"></div>
<div id="notes" class="tip"></div>
<p class="hint">青色表示 B3，蓝色表示 FT2。条长反映绝对数值。事件类指标越高越好，误差越低越好。</p>
<div class="tables" id="overview"></div>
</section>
<section><h2>速度改善的材料，动能也改善了吗？</h2>
<p>每一点代表一块材料，先合并两个起点和八个种子。横轴为相对 FT2 的末速误差变化，纵轴为动能误差变化。左下象限两项同时改善。</p>
<div class="spread"><div class="tile"><svg id="scatter" viewBox="0 0 400 302" aria-label="速度和动能误差变化的逐例分布"></svg></div>
<div><div id="square" class="grid"></div><p class="mt">横轴与纵轴使用带符号的对数压缩，避免少量大误差遮住其他点。计数用原值。下面可按来源复核两项变化。</p><label for="case">材料编号　<span id="caseName"></span></label><br><input id="case" type="range" min="0" max="255" value="0"><div class="tip" id="point"></div></div></div>
</section>
<section><h2>把时间对齐到第一次真实断裂</h2>
<p>仅计入起点后出现新断裂且有足够后续帧的来源。余弦排除接近静止的速度向量。上方的材料面板同步作用于本区。</p>
<div class="row"><div id="eventAt" class="options"></div><label>事件后　<select id="lag"></select></label></div>
<div id="local" class="tables"></div><div id="valid" class="tip"></div></section>
<footer>来源为本分支锁定的逐构型计分。重复动作和训练种子不增加独立来源数。<br><a href="ABC-B3-results.md">验收报告</a>　<a href="../results/abc_b3/decision.json">判定数据</a>　<a href="ABC-B3-reproduction.md">复验说明</a></footer>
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

const methods=[['ft2','FT2 原始'],['b2','B2 联合'],['tied','共享读出'],['k','只换刚度'],['e','只换事件'],['split','B3 双头']]
let panel='test',origin='all',metric='vel',at='19',lag='16'
function redraw(){
 const x=D.panels[panel][origin], t=x.table,c=x.contrasts.ft2,q=t.split
 cards('cards',[['末速误差变化',diff(c.vel),'down'],['动能误差变化',diff(c.ke),c.ke>0?'up':'down'],['断键 F1 变化',sign(c.event,4)],['末速改善种子',c.lower_seeds+' / 8']])
 let event=['f1','recall','precision'].includes(metric)
 textBar('bars',methods.map(([k,label])=>[label,t[k][metric],k]),x=>f(x,event?4:metric==='ke'?7:6),'split','ft2')
 $('notes').textContent='B3 减 FT2，末速误差差值 '+sign(c.delta,6)+'，配对 95% 区间 ['+f(c.lo,6)+', '+f(c.hi,6)+']。'+c.lower_cases+' / '+(panel==='test'?256:128)+' 个来源改善。'
 table('overview',['模型','末速误差','末位置误差','动能误差 ×10⁴','精确率','召回率','F1'],methods.map(([k,n])=>{let a=t[k];return [n,f(a.vel,6),f(a.pos,6),f(a.ke*1e4,3),f(a.precision,4),f(a.recall,4),f(a.f1,4)]}))
 const z=D.panels[panel][at].table
 table('local',['模型','近区速度误差','远区速度误差','近区冲量误差','近区方向余弦'],methods.map(([k,n])=>{let a=z[k].regions[lag];return [n,f(a.near.v,6),f(a.far.v,6),f(a.near.imp,6),f(a.near.cos,4)]}))
 $('valid').textContent='第 '+at+' 帧起推，首断后 '+lag+' 帧。有效来源 '+z.ft2.regions[lag].near.count+'。低载单独核对，误断 '+D.panels.low.split.fp+' 条。'
 scatter()
}
function scatter(){
 let a=info.cloud[panel],i=Math.min(a.length-1,Number($('case').value));$('case').max=a.length-1;$('case').value=i
 const h=x=>Math.sign(x)*Math.log1p(Math.abs(x)*50),mx=Math.max(...a.map(q=>Math.abs(h(q[0])))),my=Math.max(...a.map(q=>Math.abs(h(q[1]))))
 const X=x=>203+h(x)/mx*168,Y=y=>140-h(y)/my*108
 let q=[0,0,0,0],dots='<rect x="22" y="140" width="181" height="118" fill="#e7f4ec"/><path d="M22 140H385M203 20V258" stroke="#789b97" stroke-dasharray="4 3"/>'
 for(let [j,[x,y]] of a.entries()){let ix=(x>=0?2:0)+(y>=0?1:0);q[ix]++; dots+='<circle cx="'+X(x)+'" cy="'+Y(y)+'" r="3" opacity=".67" fill="'+(ix===0?'#086c63':ix===1?'#b55432':'#455998')+'"><title>编号 '+j+' · '+diff(x)+' / '+diff(y)+'</title></circle>'}
 dots+='<circle cx="'+X(a[i][0])+'" cy="'+Y(a[i][1])+'" r="7" stroke="#101c22" stroke-width="2.5" fill="none"/><g fill="#35525b" font-size="13"><text x="24" y="16">动能误差增加 ↑</text><text x="30" y="280">← 末速更准</text><text x="284" y="280">末速更差 →</text><text x="209" y="154">0</text></g>'
 $('scatter').innerHTML=dots
 $('caseName').textContent=i
 $('point').textContent='该材料的末速误差 '+diff(a[i][0])+'，动能误差 '+diff(a[i][1])+'。'
 cards('square',[['两项改善',q[0],'down'],['速度好，动能差',q[1],'up'],['速度差，动能好',q[2]],['两项未改善',q[3]]])
}
options('panel',[['test','同分布'],['place','强异质性']],panel,v=>{panel=v;redraw()})
options('origin',[['all','合并起点'],['19','第 19 帧'],['32','第 32 帧']],origin,v=>{origin=v;redraw()})
options('eventAt',[['19','第 19 帧起推'],['32','第 32 帧起推']],at,v=>{at=v;redraw()})
choose('metric',[['vel','末速误差'],['pos','末位置误差'],['ke','动能误差'],['f1','断键 F1'],['precision','断键精确率'],['recall','断键召回率'],['force','内力误差'],['internal_impulse','内冲量误差']],metric,v=>{metric=v;redraw()})
choose('lag',[1,2,4,8,16].map(x=>[String(x),x+' 帧']),lag,v=>{lag=v;redraw()})
$('case').oninput=scatter;redraw()
</script>
</html>
'''

def build():
    info={"data":json.loads((DATA/"decision.json").read_text(encoding="utf8"))}
    from analysis_shared import records,grid
    rows=list(records(DATA/"records","b-confirm"))
    info["cloud"]={}
    for panel,n in (("test",256),("place",128)):
        def vec(method,metric):
            return grid([r for r in rows if r["arm"]==method and r["split"]==panel],metric,n,2).mean(1)
        vals=[vec("split",m)/vec("ft2",m)-1. for m in ("vel","ke")]
        info["cloud"][panel]=[[round(float(x),9) for x in row] for row in zip(*vals)]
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
