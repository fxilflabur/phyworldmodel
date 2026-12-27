"""Rebuild the offline results page from the locked per-case analysis."""
import argparse,json,csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/"results/abc_c3"
HTML=ROOT/"docs/ABC-C3-review.html"
TEMPLATE=r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>两次测量怎样改变判断 · Physon</title>
<style>
:root{color-scheme:light;--paper:#f4f4ef;--ink:#162e32;--dim:#496267;--rule:#cdd8d3;--teal:#096c64;--rust:#aa4025;--tile:white;--bay:#dceae5;--indigo:#4a60a3}
*{box-sizing:border-box}body{margin:0;font:15px/1.65 "Segoe UI","Microsoft YaHei",system-ui,sans-serif;background:var(--paper);color:var(--ink);font-variant-numeric:tabular-nums}main{max-width:1110px;margin:auto;padding:30px 36px 48px}header{border-bottom:1px solid var(--rule);display:flex;gap:12px;flex-wrap:wrap;justify-content:space-between;padding:0 0 16px}small,.meta,.desc{color:var(--dim);font-size:13px}.meta{letter-spacing:.08em;font-weight:600}h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,4vw,42px);line-height:1.3;letter-spacing:-.03em;margin:22px 0 10px}h2{font-size:20px;line-height:1.5;margin-bottom:9px}h3{font-size:15px}p{max-width:78ch;line-height:1.8}section{margin-top:21px;padding:24px;background:var(--tile);border:1px solid var(--rule);border-radius:14px}.row,.options{display:flex;flex-wrap:wrap;gap:8px;align-items:center}.row{justify-content:space-between;gap:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(195px,100%),1fr));gap:14px;margin-top:19px}.grid>div{min-width:0}.big{font-size:clamp(23px,3.5vw,32px);font-weight:650;letter-spacing:-.025em;line-height:1.4}.muted{color:var(--dim)}.up{color:var(--rust)}.down{color:var(--teal)}button,select{font:inherit;min-height:38px;color:var(--ink);background:var(--tile);border:1px solid var(--rule);padding:6px 14px;border-radius:8px;cursor:pointer}select{max-width:100%}button:hover{background:var(--bay)}button[aria-pressed=true]{background:var(--teal);border-color:var(--teal);color:#fff}input{accent-color:var(--teal)}.bars{margin:17px 0 8px}.bar{display:grid;grid-template-columns:158px 1fr 108px;align-items:center;gap:13px;padding:6px 0}.bar b{font-weight:600;text-align:right}.track{width:100%;background:var(--paper);height:13px;border-radius:4px}.fill{height:100%;background:var(--teal);border-radius:4px}.tag{color:var(--teal);font-size:13px;font-weight:650}a{color:var(--teal);text-underline-offset:3px}.tip{background:var(--bay);font-size:14px;padding:12px 16px;border-radius:8px;margin:15px 0 0}.tables{overflow:auto;margin-top:15px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid var(--rule)}th:first-child,td:first-child{text-align:left}th{font-weight:600;color:var(--dim)}footer{margin-top:24px;color:var(--dim);font-size:13px;line-height:1.85}label{color:var(--dim)}canvas{display:block;max-width:100%}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--indigo);outline-offset:2px}
@media(max-width:680px){main{padding:16px 12px 28px}section{padding:14px}h2{font-size:18px}.bar{grid-template-columns:1fr auto;gap:4px 8px;font-size:14px;padding:7px 0}.track{grid-column:1/-1;grid-row:2;height:9px}.bar b{grid-row:1;grid-column:2}.options{gap:6px}button,select{font-size:14px;padding:6px 10px;min-height:42px}.grid{grid-template-columns:1fr 1fr}p{font-size:14px}}
.spread{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:18px 0}.focus{border-left:4px solid var(--teal);padding:10px 15px;background:var(--bay);border-radius:4px;margin:16px 0}.focus strong{font-size:18px}svg{display:block;max-width:100%;width:100%;height:auto;overflow:visible}.result{display:inline-block;padding:3px 10px;border-radius:12px;background:#f6e8df;color:#8a391f;font-size:13px;font-weight:650}.pass{color:var(--teal);background:var(--bay)}.modes{border-bottom:1px solid var(--rule);padding-bottom:12px;margin-bottom:16px}.grid>div{padding:10px;background:#f5f7f4;border-radius:8px}.options{margin:12px 0}.tile{padding:12px;border:1px solid var(--rule);border-radius:9px}.legend{font-size:13px;display:flex;gap:10px;flex-wrap:wrap;color:var(--dim)}.hint{font-size:13px;color:var(--dim);margin:6px 0}input[type=range]{width:100%;max-width:430px}.tabs{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}.tabs a{border:1px solid var(--teal);border-radius:8px;padding:7px 14px;text-decoration:none}.tabs a:hover{background:var(--bay)}.bars{font-size:14px}.mt{margin-top:17px}.grid .big{font-size:clamp(22px,2.9vw,30px)}.swatches{display:grid;grid-template-columns:repeat(4,1fr);gap:5px;margin:10px 0}.swatches>div{border-radius:6px;padding:7px 1px;text-align:center}section{scroll-margin-top:12px}small{display:inline-block}@media(max-width:760px){.spread{grid-template-columns:1fr}.bar{grid-template-columns:1fr auto;gap:4px 8px}.track{grid-column:1/-1;grid-row:2}.bar b{grid-row:1;grid-column:2}}@media(max-width:400px){.grid{gap:6px}.grid .big{font-size:19px}.grid>div{padding:7px}header{gap:2px}.options{gap:5px}button,select{font-size:13px;padding:6px 8px}}
.spread>*{min-width:0}.spread .tables{max-width:100%}.tile svg{min-width:0;max-width:100%}.row>*{min-width:0;max-width:100%}
</style>
<main>
<header><span class="meta">PHYSON　/　C3　·　2026.12.27</span><span class="desc">全 Transformer　·　独立确认</span></header>
<h1>测量确实有效，临场选点呢？</h1>
<p>第一次只看几何，第二次可读第一条反力。通过全部 30 种两次探测顺序，判断哪部分收益来自读数，哪部分来自调整策略。</p>
<div class="focus"><span class="result">C3 未通过</span>　材料误差比不测时低约一半，和校准固定对相比，两组都未达到预设的 5% 改善。</div>
<section><div class="row"><h2>测到信息与选择信息</h2><label>对照指标　<select id="metric"></select></label></div>
<div class="options modes" id="panel"></div><div class="grid" id="cards"></div>
<div class="bars" id="bars"></div><div class="tip" id="difference"></div>
<p class="hint">材料误差取四个区域有效刚度与临界值的归一化绝对误差均值。功和磨损显示实际付出的代价。小值更好。</p>
<div class="tables" id="details"></div>
</section>
<section><h2>实际使用了哪些探测位置？</h2>
<div class="row"><div class="options" id="policy"></div><span class="desc">行表示第一次，列表示第二次</span></div>
<div class="spread"><div class="tile" id="matrix"></div><div>
<p>四个局部位置按板的横向从左到右编号。左半、右半为两带混合加载。深色表示这对位置选择更频繁，对角线禁止重复探测。</p>
<div class="grid" id="usage"></div><div class="tip" id="why"></div>
</div></div></section>
<section><h2>一块材料的两条测量记录</h2><div id="sample" class="options"></div><p class="hint">固定查看来源 0、种子 101。例子在两个主面板独立取样。每次夹持均经过加载与卸载。</p>
<div class="spread"><div class="tile"><div class="legend" id="tags"></div><svg id="signal" viewBox="0 0 387 195" aria-label="两条真实探测响应"></svg><div class="hint">横轴为七次采样，纵轴为按板宽归一的带噪广义反力。</div></div>
<div><p id="choice" class="tip"></p><div class="tables" id="region"></div><p class="hint">表中参数均按预设刻度归一化。真实参数只在评分时读取。</p></div></div></section>
<footer>来源为本分支锁定的逐构型计分。重复动作和训练种子不增加独立来源数。<br><a href="ABC-C3-results.md">验收报告</a>　<a href="../results/abc_c3/decision.json">判定数据</a>　<a href="ABC-C3-reproduction.md">复验说明</a></footer>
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
const methods=[['none','不测'],['one','一次'],['random','随机两次'],['fixed','校准固定对'],['pre','提前选完'],['active','反馈后再选'],['silent','同路径遮蔽'],['wrong','同路径置换']]
let panel='test',metric='error',policy='active',sample='test'
function draw(){
 const d=D.panels[panel],t=d.table,m=d.main
 cards('cards',[['相对不测',diff(d.none.change),'down'],['相对固定对',diff(m.change),m.change<0?'down':'up'],['相对提前选择',diff(d.feedback.change)],['位置改变比例',pct(t.active.switch)]])
 textBar('bars',methods.map(([k,v])=>[v,t[k][metric],k]),x=>f(x,6),'active','fixed')
 $('difference').textContent='材料误差减去固定对后为 '+sign(m.delta,6)+'，97.5% 区间 ['+f(m.corrected_lo,6)+', '+f(m.corrected_hi,6)+']。'+m.lower_seeds+' / 8 个种子改善。'+(['both','test'].includes(panel)?'此面板用于正式判定。':'此面板仅用于压力测试。')
 table('details',['策略','刚度误差','临界值误差','后期反力误差','探测正功','平均磨损'],methods.map(([k,v])=>[v,...['k','critical','reaction','work','wear'].map(q=>f(t[k][q]))]))
 let freq=t[policy].frequency,top=Math.max(...freq),html='<div style="display:grid;grid-template-columns:repeat(7,1fr);gap:3px;font-size:clamp(10px,1.1vw,13px);text-align:center;align-items:center"><span>1 / 2</span>'+zoneNames.map(s=>'<b>'+s+'</b>').join('')
 for(let i=0;i<6;i++){html+='<b>'+zoneNames[i]+'</b>';for(let j=0;j<6;j++){
  if(i===j){html+='<span>—</span>';continue}
  let v=freq[7+i*5+j-(j>i?1:0)],c=v/top
  html+='<div style="background:rgba(7,104,96,'+(.05+.95*c)+');color:'+(c>.57?'white':'#183f3f')+';padding:11px 0;border-radius:5px" title="'+pct(v,3)+'">'+(v===0?'0':v<.01?'&lt;1':(v*100).toFixed(0))+'</div>'
 }}
 $('matrix').innerHTML=html+'</div><div class="hint">每格为选择占比，单位为 %。悬停查看精确值。</div>'
 cards('usage',[['使用过的组合',freq.filter(v=>v>0).length+' / 30'],['最高占比',pct(top)]])
 $('why').textContent='第一位置相同。主动策略在 '+pct(t.active.switch)+' 的试件与种子组合中更改了第二位置。最常用组合为 '+pathName(freq.indexOf(top))+'。'
}
function example(){
 let e=D.examples[sample],p=e.pair[0],q=info.paths[p]
 $('tags').innerHTML='<strong class="down">第一次 · '+zoneNames[q[0]]+'</strong><strong style="color:var(--indigo)">第二次 · '+zoneNames[q[1]]+'</strong>'
 gauge('signal',e.reading[0],p)
 $('choice').textContent='提前选完为 '+pathName(e.pre[0])+'。实际选择为 '+pathName(p)+'。'
 table('region',['区域','估计刚度','真实刚度','估计阈值','真实阈值'],[0,1,2,3].map(i=>[zoneNames[i],... [0,1].flatMap(j=>[f(e.estimate[0][i][j],3),f(e.material[0][i][j],3)])]))
}
options('panel',cohort,panel,v=>{panel=v;draw()});options('policy',[['active','反馈后再选'],['pre','提前选完'],['fixed','固定对']],policy,v=>{policy=v;draw()})
choose('metric',[['error','材料误差'],['k','刚度误差'],['critical','临界值误差'],['reaction','反力误差'],['failure','断键数量误差'],['work','正功'],['wear','磨损']],metric,v=>{metric=v;draw()})
options('sample',cohort.slice(0,2),sample,v=>{sample=v;example()});draw();example()
</script>
</html>
'''

def build():
    info={"data":json.loads((DATA/"decision.json").read_text(encoding="utf8"))}
    info["paths"]=json.loads((DATA/"records/lock.json").read_text(encoding="utf8"))["settings"]["paths"]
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
